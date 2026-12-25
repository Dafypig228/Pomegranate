"""
Text extraction for step 2. No AI here: just reading what is already text.

Returns a list of (page, text) pieces per file. page = PDF page number /
slide number, or 0 for plain files. PDF pages whose text layer is missing or
broken are reported separately so OCR (step 3) can pick them up.
"""

import json
import re
import zipfile
from xml.etree import ElementTree as ET

MAX_TEXT_BYTES = 20 * 1024 * 1024        # bigger text files (logs, dumps) are skipped
ENCODINGS = ("utf-8-sig", "cp1251", "latin-1")
TAG_RE = re.compile(r"<[^>]+>", re.S)     # drops tags but keeps <script> code: search must see what the code does

# ---------------------------------------------------------------- PDF text quality
PUA = re.compile(r"[-�]")
CID = re.compile(r"\(cid:\d+\)")
MOJIBAKE = re.compile(r"[À-ÿ]")
LETTER = re.compile(r"[^\W\d_]")


def text_quality(text):
    t = "".join(text.split())
    if len(t) < 20:
        return "none"
    if (len(PUA.findall(t)) + 5 * len(CID.findall(t))) / len(t) > 0.05:
        return "broken"
    letters = len(LETTER.findall(t))
    if letters and len(MOJIBAKE.findall(t)) / letters > 0.3:
        return "broken"
    return "good"


def read_text_file(path, size):
    if size > MAX_TEXT_BYTES:
        return None
    raw = open(path, "rb").read()
    # byte-order marks first: UTF-16 text (PowerShell output, Windows exports) is not valid cp1251 garbage
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        try:
            return raw.decode("utf-16")
        except UnicodeDecodeError:
            pass
    if raw[:3] == b"\xef\xbb\xbf":
        return raw[3:].decode("utf-8", errors="replace")
    if len(raw) >= 4 and raw[1:40:2].count(0) > 15:            # UTF-16-LE without a mark: every 2nd byte is 0
        try:
            return raw.decode("utf-16-le")
        except UnicodeDecodeError:
            pass
    for enc in ENCODINGS:
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return None


STEP_NAME_RE = re.compile(r"PRODUCT\s*\(\s*'([^']*)'\s*,\s*'([^']*)'|PRODUCT_DEFINITION\s*\(\s*'([^']*)'"
                          r"|FILE_NAME\s*\(\s*'([^']*)'|FILE_DESCRIPTION\s*\(\s*\(\s*'([^']*)'", re.I)
MINIFIED_LINE = 500          # average line length above this = minified / generated file


def step_names(t):
    """STEP/IGES files are 99% coordinates; keep only part and file names."""
    names = []
    for m in STEP_NAME_RE.finditer(t):
        for g in m.groups():
            if g and g.strip() and g not in names:
                names.append(g.strip())
    return "\n".join(names)


def is_minified(t):
    lines = t.count("\n") + 1
    return len(t) > 20000 and len(t) / lines > MINIFIED_LINE


def plain(path, size, ext):
    t = read_text_file(path, size)
    if t is None:
        return []
    if ext in (".step", ".stp", ".iges", ".igs"):
        return [(0, step_names(t))]
    if ext in (".js", ".css", ".json", ".html", ".htm", ".svg", ".xml") and is_minified(t):
        return []
    if ext in (".html", ".htm", ".svg", ".xml"):
        t = TAG_RE.sub(" ", t)
    if ext == ".ipynb":
        try:
            nb = json.loads(t)
            parts = []
            for cell in nb.get("cells", []):
                parts.append("".join(cell.get("source", [])))
                for out in cell.get("outputs", []):
                    parts.append("".join(out.get("text", [])))
            t = "\n\n".join(parts)
        except (ValueError, AttributeError):
            pass
    return [(0, t)]


def pdf(path, fitz):
    """Returns (pieces, page_info). page_info: list of (page, quality, n_images)."""
    pieces, info = [], []
    with fitz.open(path) as doc:
        for page in doc:
            t = page.get_text()
            q = text_quality(t)
            n_img = sum(1 for i in page.get_images(full=True) if i[2] >= 100 and i[3] >= 100)
            info.append((page.number + 1, q, n_img))
            if q == "good":
                pieces.append((page.number + 1, t))
    return pieces, info


def _xml_text(data, tag_suffix):
    root = ET.fromstring(data)
    out, buf = [], []
    for el in root.iter():
        if el.tag.endswith(tag_suffix) and el.text:
            buf.append(el.text)
        elif el.tag.endswith("}p") and buf:      # paragraph end
            out.append("".join(buf))
            buf = []
    if buf:
        out.append("".join(buf))
    return "\n".join(out)


def office(path, ext):
    """docx / pptx / xlsx are zip files of XML; read the text without extra libraries."""
    pieces = []
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if ext == ".docx":
            pieces.append((0, _xml_text(z.read("word/document.xml"), "}t")))
        elif ext == ".pptx":
            slides = sorted((n for n in names if re.match(r"ppt/slides/slide\d+\.xml$", n)),
                            key=lambda n: int(re.findall(r"\d+", n)[-1]))
            for i, n in enumerate(slides, 1):
                pieces.append((i, _xml_text(z.read(n), "}t")))
        elif ext == ".xlsx" and "xl/sharedStrings.xml" in names:
            pieces.append((0, _xml_text(z.read("xl/sharedStrings.xml"), "}t")))
    return pieces


TEXT_EXTS = {".txt", ".md", ".csv", ".json", ".jsonl", ".xml", ".yaml", ".yml", ".log", ".ini",
             ".toml", ".html", ".htm", ".css", ".svg", ".py", ".js", ".ts", ".tsx", ".jsx", ".java",
             ".kt", ".c", ".cpp", ".h", ".hpp", ".cs", ".go", ".rs", ".lua", ".gd", ".glsl", ".hlsl",
             ".shader", ".ino", ".ipynb", ".sh", ".bat", ".ps1", ".sql", ".step", ".stp", ".iges", ".igs",
             ".unity", ".prefab", ".mat", ".usda", ".gltf", ".tscn", ".rtf"}
OFFICE_EXTS = {".docx", ".pptx", ".xlsx"}


def chunks(text, size=1500, overlap=200):
    """Split long text into overlapping pieces, preferring paragraph breaks."""
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            cut = text.rfind("\n", start + size // 2, end)
            if cut > 0:
                end = cut
        out.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in out if c]
