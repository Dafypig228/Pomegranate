"""
Pomegranate - step 1: read-only scan report (v2).

Walks the given drives and sorts every folder into one of four levels:
  full   - content will be indexed later (text, OCR, images, video...)
  names  - only file names/paths get indexed (no content)
  apps   - only the folder itself is recorded (app / game installs)
  skip   - ignored completely (system, caches)

Writes:
  reports/scan_report.md   - human-readable summary
  reports/scan_data.json   - same data as JSON

It only reads metadata, plus opens local PDFs to check their pages
(needs `pip install pymupdf`). It never moves, renames or deletes anything,
and never opens online-only (OneDrive / iCloud) files.

Usage (from D:\\Pomegranate):
    python scan_report.py                 # scans C:\\ and D:\\
    python scan_report.py C:\\ D:\\         # custom roots
"""

import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

# ================================================================ settings
# Edit these lists to change what goes where. Names are case-insensitive.

ROOTS = sys.argv[1:] or ["C:\\", "D:\\"]
OUT_DIR = Path(__file__).resolve().parent / "reports"

# skip: ignored completely
SKIP_NAMES = {
    "windows", "windows.old", "$recycle.bin", "system volume information",
    "recovery", "perflogs", "windowsapps", "wpsystem", "wudownloadcache",
    "boot", "msocache", "$windows.~bt", "$windows.~ws", "$winreagent",
    "config.msi", "programdata", "appdata", "onedrivetemp",
    "node_modules", ".git", ".svn", ".hg", "__pycache__", ".venv", "venv",
    "site-packages", ".gradle", ".m2", ".cargo", ".rustup", ".nuget", ".npm",
    ".yarn", ".pnpm-store", ".cache", ".mypy_cache", ".pytest_cache",
    ".next", ".nuxt", ".turbo", ".parcel-cache", ".vs", ".idea",
    ".conda", "anaconda3", "miniconda3",
}

# apps: app / game installs. Recorded as one entry each (name, size, files),
# nothing inside gets listed. Each direct subfolder becomes its own entry,
# e.g. "Program Files\Blender Foundation".
APPS_NAMES = {
    "program files", "program files (x86)", "gog games", "xboxgames",
    "steamapps", "epic games",
}
APPS_PATHS = {
    r"D:\DR", r"D:\DS2", r"C:\Python313", r"C:\gcc-15.2.0-old",
    r"C:\Users\Public\REV Hardware Client", r"C:\Users\Public\MiniTool GA Uploader",
    r"C:\vcpkg", r"C:\mingw64",
}

# names: only file names get indexed. Tool / editor data folders.
NAMES_NAMES = {
    ".vscode", ".cursor", ".antigravity", ".antigravity-ide", ".docker",
    ".local", ".serena", "go", ".dotnet", ".templateengine", ".redhat",
    ".skiko", ".lmstudio", ".ollama", ".arduinoide", ".continuum",
    ".copilot", ".cristalix", "blenderkit_data", ".claude-worktrees",
}
# names-only by full path (downloaded library code, not your projects)
NAMES_PATHS = {
    r"C:\Users\adila\OneDrive\Документы\Arduino\libraries",
}

# chat sources: names-only for now, flagged for step 7 (Claude/Gemini chats).
CHAT_NAMES = {".claude", ".gemini"}
CHAT_PATHS = {
    r"C:\9bf3f01b9b0bc1e60cb5cc1d", r"C:\3093967ee5d8ba2cde",
    r"C:\cec36498bcb65ffd4762b289953322",
}

# Inside a Unity / Unreal project these generated folders are skipped
# (a normal folder called "Library" or "Temp" elsewhere is kept).
SKIP_IN_ENGINE_PROJECT = {"library", "temp", "logs", "obj", "intermediate",
                          "deriveddatacache", "binaries", "saved"}

# File extensions that are names-only wherever they are.
NAMES_ONLY_EXTS = {
    ".exe", ".msi", ".dll", ".sys", ".jar", ".apk", ".iso", ".appx", ".msix",
    ".msu", ".cab", ".pdb", ".a", ".lib", ".o", ".so", ".dex", ".pak",
    ".asar", ".appxbundle", ".ilk", ".sym", ".pyi", ".map", ".mca", ".blend1",
}

SKIP_FILE_NAMES = {"pagefile.sys", "hiberfil.sys", "swapfile.sys", "dumpstack.log.tmp"}

# WhatsApp saves files as "abc.js.без названия" -> treat as "abc.js".
JUNK_SUFFIXES = [".без названия"]

PROJECT_MARKERS_FILES = {
    "package.json", "cargo.toml", "pyproject.toml", "requirements.txt",
    "go.mod", "pom.xml", "build.gradle", "cmakelists.txt", "project.godot",
}
PROJECT_MARKERS_DIRS = {".git", "projectsettings"}
PROJECT_MARKER_EXTS = {".sln", ".uproject", ".blend", ".ino"}

CATEGORIES = {
    "image":   {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".ico", ".svg", ".exr", ".hdr", ".tga", ".dds"},
    "heic":    {".heic", ".heif"},
    "raw":     {".cr2", ".cr3", ".nef", ".arw", ".dng", ".orf", ".rw2", ".raf"},
    "video":   {".mp4", ".mkv", ".mov", ".avi", ".webm", ".wmv", ".flv", ".m4v", ".ts", ".3gp", ".vob"},
    "audio":   {".mp3", ".wav", ".ogg", ".m4a", ".flac", ".aac", ".opus", ".wma"},
    "pdf":     {".pdf"},
    "office":  {".docx", ".doc", ".pptx", ".ppt", ".xlsx", ".xls", ".odt", ".odp", ".ods", ".rtf"},
    "text":    {".txt", ".md", ".csv", ".json", ".jsonl", ".xml", ".yaml", ".yml", ".log", ".ini", ".toml", ".html", ".htm", ".css"},
    "code":    {".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".kt", ".c", ".cpp", ".h", ".hpp", ".cs", ".go", ".rs",
                ".lua", ".gd", ".glsl", ".hlsl", ".shader", ".ino", ".ipynb", ".sh", ".bat", ".ps1", ".sql"},
    "3d":      {".blend", ".fbx", ".obj", ".gltf", ".glb", ".stl", ".usd", ".usda", ".unity", ".prefab", ".mat", ".3mf"},
    "cad":     {".step", ".stp", ".iges", ".igs", ".f3d", ".f3z", ".sldprt", ".sldasm"},
    "archive": {".zip", ".rar", ".7z", ".tar", ".gz", ".xz", ".bz2"},
}
EXT_TO_CAT = {ext: cat for cat, exts in CATEGORIES.items() for ext in exts}

FILE_ATTRIBUTE_OFFLINE = 0x1000
FILE_ATTRIBUTE_RECALL_ON_OPEN = 0x40000
FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS = 0x400000

MIN_IMAGE_SIDE = 100   # images smaller than this on a PDF page are icons/bullets

# ================================================================ state

def stats():
    return [0, 0]  # count, bytes

level_stats = defaultdict(stats)                       # level -> [files, bytes]
cat_stats = defaultdict(stats)                         # full-level category
ext_stats = defaultdict(stats)                         # full-level extension
folder_bytes = defaultdict(int)                        # full-level folders, 3 deep
apps = defaultdict(lambda: [0, 0])                     # app entry -> [files, bytes]
chat_sources = defaultdict(lambda: [0, 0])
names_folders = defaultdict(lambda: [0, 0])
cloud_only = defaultdict(lambda: [0, 0])               # top folder -> [files, bytes]
project_roots = []
skipped_dirs = []
errors = []
fixed_suffix = [0]
files_seen = [0]

pdf = {"files": 0, "pages": 0, "failed": 0, "cloud_skipped": 0,
       "good_text": 0, "broken_text": 0, "no_text": 0, "with_images": 0,
       "need_ocr": 0, "need_tiles": 0, "seconds": 0.0, "damaged_files": 0}
broken_examples = []
damaged_examples = []

try:
    import pymupdf as fitz
except ImportError:
    try:
        import fitz
    except ImportError:
        fitz = None
if fitz is not None:
    # Damaged PDFs make MuPDF print errors for every page. Silence the printing,
    # collect the messages instead and list those files in the report.
    fitz.TOOLS.mupdf_display_errors(False)
    fitz.TOOLS.mupdf_display_warnings(False)


def norm(p):
    return os.path.normcase(os.path.normpath(p))

APPS_PATHS_N = {norm(p) for p in APPS_PATHS}
CHAT_PATHS_N = {norm(p) for p in CHAT_PATHS}
NAMES_PATHS_N = {norm(p) for p in NAMES_PATHS}


def is_cloud_only(st):
    a = getattr(st, "st_file_attributes", 0)
    return bool(a & (FILE_ATTRIBUTE_OFFLINE | FILE_ATTRIBUTE_RECALL_ON_OPEN | FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS))


def top_folder(path, root, depth=3):
    rel = os.path.relpath(path, root)
    parts = [] if rel == "." else rel.split(os.sep)
    return os.path.join(root, *parts[:depth])


def is_user_home(path):
    parent = os.path.basename(os.path.dirname(os.path.normpath(path))).lower()
    return parent == "users"


def detect_project(d, entries):
    names = {e.name.lower() for e in entries}
    for m in PROJECT_MARKERS_FILES:
        if m in names:
            return m
    for m in PROJECT_MARKERS_DIRS:
        if m in names and not (m == ".git" and is_user_home(d)):
            return m
    for e in entries:
        x = os.path.splitext(e.name)[1].lower()
        if x in PROJECT_MARKER_EXTS:
            return x
    return None


def child_level(path, name, parent_level, engine_project):
    """Level for a subfolder. Stricter levels win over the parent's."""
    n = name.lower()
    p = norm(path)
    if n in SKIP_NAMES or (engine_project and n in SKIP_IN_ENGINE_PROJECT):
        return "skip"
    if parent_level == "apps":
        return "apps"
    if n in APPS_NAMES or p in APPS_PATHS_N:
        return "apps"
    if parent_level in ("names", "chat"):
        return parent_level
    if n in CHAT_NAMES or p in CHAT_PATHS_N:
        return "chat"
    if n in NAMES_NAMES or p in NAMES_PATHS_N:
        return "names"
    return "full"


# ---------------------------------------------------------------- PDF pages

PUA = re.compile(r"[\ue000-\uf8ff\ufffd]")
CID = re.compile(r"\(cid:\d+\)")
MOJIBAKE = re.compile(r"[\u00c0-\u00ff]")   # Cyrillic read as cp1252 lands here
LETTER = re.compile(r"[^\W\d_]")


def text_quality(text):
    """'good', 'broken' or 'none' for one page's text layer."""
    t = "".join(text.split())
    if len(t) < 20:
        return "none"
    bad = len(PUA.findall(t)) + 5 * len(CID.findall(t))
    letters = len(LETTER.findall(t))
    if bad / len(t) > 0.05:
        return "broken"
    # no "too few letters" rule: math pages are mostly symbols and digits
    # and still have a perfectly good text layer (checked on 10_ALGEBRA.pdf)
    if letters and len(MOJIBAKE.findall(t)) / letters > 0.3:
        return "broken"
    return "good"


def check_pdf(path, st):
    pdf["files"] += 1
    if fitz is None:
        return
    if is_cloud_only(st):
        pdf["cloud_skipped"] += 1
        return
    t0 = time.time()
    fitz.TOOLS.reset_mupdf_warnings()
    try:
        with fitz.open(path) as doc:
            for page in doc:
                pdf["pages"] += 1
                q = text_quality(page.get_text())
                imgs = [i for i in page.get_images(full=True)
                        if i[2] >= MIN_IMAGE_SIDE and i[3] >= MIN_IMAGE_SIDE]
                pdf[{"good": "good_text", "broken": "broken_text", "none": "no_text"}[q]] += 1
                if imgs:
                    pdf["with_images"] += 1
                if q != "good":
                    pdf["need_ocr"] += 1
                if imgs or q == "none":
                    pdf["need_tiles"] += 1
                if q == "broken" and len(broken_examples) < 15:
                    broken_examples.append(f"{path} p.{page.number + 1}")
    except Exception:
        pdf["failed"] += 1
    msgs = fitz.TOOLS.mupdf_warnings()
    if msgs:
        pdf["damaged_files"] += 1
        if len(damaged_examples) < 20:
            damaged_examples.append(f"{path}  ({msgs.splitlines()[0][:80]})")
    pdf["seconds"] += time.time() - t0


# ---------------------------------------------------------------- walk

def walk(root):
    stack = [(root, "full", None)]   # (dir, level, entry key for apps/names/chat)
    while stack:
        d, level, key = stack.pop()
        try:
            with os.scandir(d) as it:
                entries = list(it)
        except Exception as e:
            errors.append((d, type(e).__name__))
            continue

        engine_project = any(e.name.lower() == "projectsettings" or e.name.lower().endswith(".uproject")
                             for e in entries)
        if level == "full":
            marker = detect_project(d, entries)
            if marker:
                project_roots.append((d, marker))

        for e in entries:
            try:
                if e.is_symlink() or (hasattr(e, "is_junction") and e.is_junction()):
                    continue
                if e.is_dir(follow_symlinks=False):
                    lv = child_level(e.path, e.name, level, engine_project)
                    if lv == "skip":
                        skipped_dirs.append(e.path)
                        continue
                    if lv == level and key is not None:
                        k = key
                        # direct children of an apps root become their own entries
                        if level == "apps" and norm(d) == norm(key[0]) and key[1]:
                            k = (e.path, False)
                    elif lv == "apps":
                        is_container = e.name.lower() in APPS_NAMES
                        k = (e.path, is_container)
                    elif lv in ("names", "chat"):
                        k = (e.path, False)
                    else:
                        k = None
                    stack.append((e.path, lv, k))
                    continue
                if not e.is_file(follow_symlinks=False):
                    continue
                if e.name.lower() in SKIP_FILE_NAMES:
                    continue

                st = e.stat(follow_symlinks=False)
                size = st.st_size
                files_seen[0] += 1
                if files_seen[0] % 50000 == 0:
                    print(f"  ...{files_seen[0]:,} files", flush=True)

                if level == "apps":
                    apps[key[0]][0] += 1
                    apps[key[0]][1] += size
                    level_stats["apps"][0] += 1
                    level_stats["apps"][1] += size
                    continue

                name = e.name
                for suf in JUNK_SUFFIXES:
                    if name.lower().endswith(suf):
                        name = name[: -len(suf)]
                        fixed_suffix[0] += 1
                        break
                ext = os.path.splitext(name)[1].lower() or "(no ext)"

                if is_cloud_only(st):
                    cf = top_folder(d, root)
                    cloud_only[cf][0] += 1
                    cloud_only[cf][1] += size

                if level in ("names", "chat"):
                    bucket = chat_sources if level == "chat" else names_folders
                    bucket[key[0]][0] += 1
                    bucket[key[0]][1] += size
                    level_stats[level][0] += 1
                    level_stats[level][1] += size
                    continue

                if ext in NAMES_ONLY_EXTS:
                    level_stats["names"][0] += 1
                    level_stats["names"][1] += size
                    names_folders["(by extension: programs, build files, backups)"][0] += 1
                    names_folders["(by extension: programs, build files, backups)"][1] += size
                    continue

                cat = EXT_TO_CAT.get(ext, "unknown")
                level_stats["full"][0] += 1
                level_stats["full"][1] += size
                cat_stats[cat][0] += 1
                cat_stats[cat][1] += size
                ext_stats[ext][0] += 1
                ext_stats[ext][1] += size
                folder_bytes[top_folder(d, root)] += size
                if ext == ".pdf":
                    check_pdf(e.path, st)
            except Exception as ex:
                errors.append((e.path, type(ex).__name__))


# ---------------------------------------------------------------- report

def gb(b):
    return f"{b / 1024**3:.2f} GB"


def table(rows, head):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" + "---:|" * (len(head) - 1)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def main():
    t0 = time.time()
    disks = {}
    for root in ROOTS:
        if not os.path.exists(root):
            print(f"Skipping {root}: not found")
            continue
        print(f"Scanning {root} ...", flush=True)
        try:
            u = shutil.disk_usage(root)
            disks[root] = {"total": u.total, "used": u.used, "free": u.free}
        except Exception:
            pass
        walk(root)
    elapsed = time.time() - t0

    L = ["# Pomegranate scan report (v2)", ""]
    L.append(f"Roots: {', '.join(ROOTS)} | time: {elapsed/60:.1f} min | files seen: {files_seen[0]:,}")
    for r, v in disks.items():
        L.append(f"- {r} used {gb(v['used'])} of {gb(v['total'])}, free {gb(v['free'])}")
    L.append(f"- WhatsApp '.без названия' names fixed: {fixed_suffix[0]:,}")
    L.append(f"- Errors: {len(errors):,}")

    L += ["", "## By level", ""]
    L += table([(lv, f"{n:,}", gb(b)) for lv, (n, b) in sorted(level_stats.items(), key=lambda kv: -kv[1][1])],
               ["level", "files", "size"])

    L += ["", "## Full level by category", ""]
    L += table([(c, f"{n:,}", gb(b)) for c, (n, b) in sorted(cat_stats.items(), key=lambda kv: -kv[1][1])],
               ["category", "files", "size"])

    L += ["", "## PDFs (full level, local files only)", ""]
    if fitz is None:
        L.append("PyMuPDF not installed: `pip install pymupdf` and rerun.")
    else:
        L.append(f"- {pdf['files']:,} PDFs, {pdf['pages']:,} pages, checked in {pdf['seconds']/60:.1f} min "
                 f"(failed: {pdf['failed']}, online-only skipped: {pdf['cloud_skipped']})")
        L.append(f"- text layer good: {pdf['good_text']:,} | broken: {pdf['broken_text']:,} | none: {pdf['no_text']:,}")
        L.append(f"- pages with images (>= {MIN_IMAGE_SIDE}px): {pdf['with_images']:,}")
        L.append(f"- **need OCR** (broken or no text): {pdf['need_ocr']:,}")
        L.append(f"- **need image tiles** (has images or no text): {pdf['need_tiles']:,}")
        L.append(f"- damaged PDFs (MuPDF errors, e.g. missing figures): {pdf['damaged_files']:,}")
        if damaged_examples:
            L += ["", "Damaged PDFs, first 20:", ""]
            L += [f"- {x}" for x in damaged_examples]
        if broken_examples:
            L += ["", "Pages flagged as broken text (open a few to check the detector):", ""]
            L += [f"- {x}" for x in broken_examples]

    L += ["", "## Online-only files (OneDrive / iCloud), by folder", ""]
    L += table([(f, f"{n:,}", gb(b)) for f, (n, b) in sorted(cloud_only.items(), key=lambda kv: -kv[1][1])[:15]],
               ["folder", "files", "size"])

    L += ["", "## Unknown extensions in full level, top 30", ""]
    unk = [(x, v) for x, v in ext_stats.items() if EXT_TO_CAT.get(x, "unknown") == "unknown"]
    L += table([(x, f"{n:,}", gb(b)) for x, (n, b) in sorted(unk, key=lambda kv: -kv[1][1])[:30]],
               ["ext", "files", "size"])

    L += ["", "## Top 40 full-level folders (3 deep)", ""]
    L += table([(f, gb(b)) for f, b in sorted(folder_bytes.items(), key=lambda kv: -kv[1])[:40]],
               ["folder", "size"])

    L += ["", f"## Apps ({len(apps):,} entries), top 40", ""]
    L += table([(f, f"{n:,}", gb(b)) for f, (n, b) in sorted(apps.items(), key=lambda kv: -kv[1][1])[:40]],
               ["app folder", "files", "size"])

    L += ["", "## Chat sources (for step 7)", ""]
    L += table([(f, f"{n:,}", gb(b)) for f, (n, b) in sorted(chat_sources.items(), key=lambda kv: -kv[1][1])],
               ["folder", "files", "size"])

    L += ["", "## Names-only folders, top 25", ""]
    L += table([(f, f"{n:,}", gb(b)) for f, (n, b) in sorted(names_folders.items(), key=lambda kv: -kv[1][1])[:25]],
               ["folder", "files", "size"])

    L += ["", f"## Project roots ({len(project_roots):,}), first 80", ""]
    L += [f"- {p}  `{m}`" for p, m in sorted(project_roots)[:80]]

    top_skips = sorted({s for s in skipped_dirs if s.count(os.sep) <= 3})
    L += ["", f"## Skipped ({len(skipped_dirs):,} folders), shallow ones", ""]
    L += [f"- {p}" for p in top_skips[:60]]

    if errors:
        L += ["", "## Errors, first 30", ""]
        L += [f"- {p}  ({err})" for p, err in errors[:30]]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "scan_report.md").write_text("\n".join(L), encoding="utf-8")
    data = {
        "roots": ROOTS, "elapsed_s": elapsed, "files_seen": files_seen[0], "disks": disks,
        "levels": level_stats, "categories": cat_stats, "extensions": ext_stats, "pdf": pdf,
        "cloud_only": cloud_only, "folders": folder_bytes, "apps": apps,
        "chat_sources": chat_sources, "names_folders": names_folders,
        "project_roots": project_roots, "skipped_dirs": skipped_dirs, "errors": errors,
    }
    (OUT_DIR / "scan_data.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nDone in {elapsed/60:.1f} min. Report: {OUT_DIR / 'scan_report.md'}")


if __name__ == "__main__":
    main()
