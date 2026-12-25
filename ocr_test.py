"""
Pomegranate step 3 test: which OCR reads YOUR documents best?

Trick for measuring without typing anything: take PDF pages that already have
a correct text layer, render them as images (like a scan) and let each OCR read
them. The text layer is the answer key, so accuracy is calculated automatically
for Kazakh, Russian and English pages separately.

Engines:
  rapidocr   PaddleOCR PP-OCRv5 "cyrillic" model (covers Kazakh, Russian + English),
             on the GPU if onnxruntime-gpu works, else CPU
  tesseract  only if installed (kaz+rus+eng language packs)

Setup:   pip install rapidocr onnxruntime-gpu
Run:     python ocr_test.py           (about 5-10 min)
"""

import collections
import random
import re
import shutil
import sqlite3
import time
from pathlib import Path

import numpy as np
import pymupdf

import sys
from pom.ocrfix import build_lexicon, fix_mixed_scripts, kazakh_fix

HERE = Path(__file__).resolve().parent
DB = HERE / "data" / "pomegranate.db"
OUT = HERE / "reports" / "ocr_test"
PAGES_PER_LANG = 10
DPI = int(sys.argv[sys.argv.index('--dpi') + 1]) if '--dpi' in sys.argv else 200

pymupdf.TOOLS.mupdf_display_errors(False)
pymupdf.TOOLS.mupdf_display_warnings(False)

KAZ = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
CYR = re.compile(r"[а-яё]", re.I)
LAT = re.compile(r"[a-z]", re.I)
WORD = re.compile(r"[^\W\d_]{2,}", re.U)


def lang_of(text):
    if sum(ch in KAZ for ch in text) >= 15:
        return "kazakh"
    c, l = len(CYR.findall(text)), len(LAT.findall(text))
    if c > 300 and c > 2 * l:
        return "russian"
    if l > 300 and l > 2 * c:
        return "english"
    return None


def pick_pages():
    """Find PDF pages with a good text layer in each language."""
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows = con.execute("SELECT f.path, p.page FROM pdf_pages p JOIN files f ON f.id = p.file_id "
                       "WHERE p.quality = 'good' AND f.status != 'missing' AND f.private_type IS NULL").fetchall()
    random.seed(7)
    random.shuffle(rows)
    picked = collections.defaultdict(list)
    seen_files = set()
    for path, page in rows:
        if all(len(v) >= PAGES_PER_LANG for v in picked.values()) and len(picked) == 3:
            break
        if path in seen_files:
            continue                      # max one page per file -> more variety
        try:
            with pymupdf.open(path) as doc:
                text = doc[page - 1].get_text()
        except Exception:
            continue
        lang = lang_of(text)
        if lang and len(picked[lang]) < PAGES_PER_LANG:
            picked[lang].append((path, page, text))
            seen_files.add(path)
    return picked


def render(path, page):
    with pymupdf.open(path) as doc:
        pix = doc[page - 1].get_pixmap(dpi=DPI)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()


def words(t):
    return collections.Counter(w.lower() for w in WORD.findall(t))


def word_score(ocr, truth):
    """Share of the page's real words that OCR got exactly right (order doesn't matter)."""
    tw, ow = words(truth), words(ocr)
    total = sum(tw.values())
    hit = sum(min(n, ow[w]) for w, n in tw.items())
    kaz_total = sum(n for w, n in tw.items() if set(w) & KAZ)
    kaz_hit = sum(min(n, ow[w]) for w, n in tw.items() if set(w) & KAZ)
    return hit / total if total else 0, (kaz_hit / kaz_total if kaz_total else None)


# ---------------------------------------------------------------- engines
def make_rapidocr():
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
    params = {"Rec.lang_type": LangRec.CYRILLIC, "Rec.ocr_version": OCRVersion.PPOCRV5,
              "Det.ocr_version": OCRVersion.PPOCRV5, "Rec.model_type": ModelType.MOBILE, "Det.model_type": ModelType.MOBILE,
              "Global.log_level": "error"}
    device = "cpu"
    try:
        import onnxruntime as ort
        if "CUDAExecutionProvider" in ort.get_available_providers():
            try:
                ort.preload_dlls()            # use the CUDA/cuDNN libraries that came with torch
            except Exception:
                pass
            params["EngineConfig.onnxruntime.use_cuda"] = True
            device = "gpu"
    except ImportError:
        pass
    eng = RapidOCR(params=params)

    def run(img):
        r = eng(img)
        return "\n".join(r.txts or [])
    return f"rapidocr PP-OCRv5 cyrillic ({device})", run


def make_tesseract():
    import pytesseract
    exe = shutil.which("tesseract") or r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if not Path(exe).exists():
        raise RuntimeError("not installed")
    pytesseract.pytesseract.tesseract_cmd = exe
    have = set(pytesseract.get_languages())
    langs = "+".join(l for l in ("kaz", "rus", "eng") if l in have)
    from PIL import Image
    return f"tesseract ({langs})", lambda img: pytesseract.image_to_string(Image.fromarray(img), lang=langs)


def main():
    picked = pick_pages()
    for lang, items in picked.items():
        print(f"{lang}: {len(items)} pages")
    imgs = {(p, n): render(p, n) for items in picked.values() for p, n, _ in items}

    engines = []
    for make in (make_rapidocr, make_tesseract):
        try:
            engines.append(make())
        except Exception as e:
            print(f"skipping {make.__name__[5:]}: {type(e).__name__}: {e}")

    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    todo = con.execute("SELECT count(*) FROM pdf_pages WHERE quality != 'good'").fetchone()[0]
    test_files = tuple({p for items in picked.values() for p, _, _ in items})
    t0 = time.time()
    rows = con.execute("SELECT t.text, f.path FROM chunks_fts t JOIN chunks c ON c.id = t.rowid "
                       "JOIN files f ON f.id = c.file_id WHERE f.ext = '.pdf'")
    lex = build_lexicon(text for text, path in rows if path not in test_files)   # test pages not used
    print(f"Kazakh word list from your PDFs: {len(lex):,} words ({time.time() - t0:.0f} s), DPI {DPI}")
    for name, run in engines:
        print(f"\n=== {name}")
        d = OUT / re.sub(r"\W+", "_", name)
        d.mkdir(parents=True, exist_ok=True)
        run(next(iter(imgs.values())))                     # warm-up (model download / load)
        secs, n = 0.0, 0
        for lang, items in picked.items():
            scores, kscores, fixed, kfixed = [], [], [], []
            for path, page, truth in items:
                t0 = time.time()
                text = run(imgs[(path, page)])
                secs += time.time() - t0
                n += 1
                s, ks = word_score(text, truth)
                scores.append(s)
                clean = fix_mixed_scripts(text)
                fixed.append(word_score(clean, fix_mixed_scripts(truth))[0])
                kfixed.append(word_score(kazakh_fix(clean, lex), fix_mixed_scripts(truth)))
                if ks is not None:
                    kscores.append(ks)
                (d / f"{lang}_{Path(path).stem[:40]}_p{page}.txt").write_text(text, encoding="utf-8")
            line = (f"   {lang:8} words right: {np.mean(scores) * 100:5.1f}%  (worst page {min(scores) * 100:.0f}%)"
                    f"  after mixed-letter fix: {np.mean(fixed) * 100:5.1f}%")
            line += f"  + Kazakh fix: {np.mean([k[0] for k in kfixed]) * 100:5.1f}%"
            if kscores:
                kk = [k[1] for k in kfixed if k[1] is not None]
                line += (f"\n            words with Kazakh letters: {np.mean(kscores) * 100:5.1f}%"
                         f" -> after fixes {np.mean(kk) * 100:5.1f}%")
            print(line, flush=True)
        per = secs / max(n, 1)
        print(f"   speed: {per:.2f} s/page -> the {todo:,} scanned pages: {todo * per / 3600:.1f} h")
    print(f"\nOCR text saved in {OUT}")


if __name__ == "__main__":
    main()
