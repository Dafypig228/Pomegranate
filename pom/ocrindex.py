"""
Step 3: OCR for scanned / broken PDF pages and for images (screenshots, photos of documents).

  * text goes through the mixed-letter fix and the Kazakh-letter fix
  * results are stored in ocr_text (so a text-index rebuild never needs a new OCR run)
    and added to the keyword index; embed_index.py picks them up for meaning search
  * private detection runs on OCR text too (passport scans, receipt screenshots)
  * resumable: stop any time, run again to continue; pauses on battery
"""

import json
import sqlite3
import time

import numpy as np

from . import config as C
from . import extract as X
from .db import connect
from .ocrfix import build_lexicon, fix_mixed_scripts, kazakh_fix
from .private import analyze

DPI = 300
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
MIN_IMAGE_BYTES = 20_000          # icons, emoji, tiny UI bits
MIN_IMAGE_SIDE = 200
COMMIT_EVERY = 25


def version(row):
    return row["fp"] or f"{row['size']}:{row['mtime_ns']}"


def plugged_in():
    try:
        import psutil
        b = psutil.sensors_battery()
        return b is None or b.power_plugged
    except Exception:
        return True


def wanted(path):
    p = path.lower()
    return not any(s.lower() in p for s in C.MEANING_SKIP_PARTS + C.OCR_SKIP_PARTS) and not C.program_junk(p)


def drop_unwanted(con):
    """Remove OCR text of files that are now skipped (e.g. thumbnail caches)."""
    fids = {r[0] for r in con.execute("SELECT DISTINCT o.file_id, f.path FROM ocr_text o "
                                      "JOIN files f ON f.id = o.file_id") if not wanted(r[1])}
    for fid in fids:
        old = [c[0] for c in con.execute("SELECT id FROM chunks WHERE file_id=? AND source='ocr'", (fid,))]
        con.executemany("DELETE FROM chunks_fts WHERE rowid=?", [(c,) for c in old])
        con.execute("DELETE FROM chunks WHERE file_id=? AND source='ocr'", (fid,))
        con.execute("DELETE FROM ocr_text WHERE file_id=?", (fid,))
    con.commit()
    return len(fids)


def add_chunks(con, fid, page, text):
    n = 0
    for k, piece in enumerate(X.chunks(text)):
        cid = con.execute("INSERT INTO chunks(file_id, page, ord, source) VALUES (?,?,?, 'ocr')",
                          (fid, page, 1000 + k)).lastrowid
        con.execute("INSERT INTO chunks_fts(rowid, text) VALUES (?,?)", (cid, piece))
        n += 1
    return n


def restore(con):
    """Put stored OCR text back into the index where a text re-read removed it."""
    rows = con.execute(
        "SELECT o.file_id, o.page, o.text FROM ocr_text o JOIN files f ON f.id = o.file_id "
        "WHERE o.ver = COALESCE(f.fp, f.size || ':' || f.mtime_ns) AND o.text != '' AND NOT EXISTS "
        "(SELECT 1 FROM chunks c WHERE c.file_id = o.file_id AND c.page = o.page AND c.source = 'ocr')").fetchall()
    for fid, page, text in rows:
        add_chunks(con, fid, page, text)
    con.commit()
    return len(rows)


def todo_list(con):
    done = {(f, p): v for f, p, v in con.execute("SELECT file_id, page, ver FROM ocr_text")}
    items = []
    for r in con.execute(
            "SELECT f.id, f.path, f.fp, f.size, f.mtime_ns, p.page FROM pdf_pages p "
            "JOIN files f ON f.id = p.file_id WHERE p.quality != 'good' AND f.status != 'missing' "
            "AND f.cloud_only = 0 ORDER BY f.path, p.page"):
        if wanted(r["path"]) and done.get((r["id"], r["page"])) != version(r):
            items.append(("pdf", r))
    for r in con.execute(
            "SELECT id, path, fp, size, mtime_ns, ext, 0 AS page FROM files WHERE level = 'full' "
            "AND status != 'missing' AND cloud_only = 0 AND size >= ? ORDER BY path", (MIN_IMAGE_BYTES,)):
        if (r["ext"] or "") in IMAGE_EXTS and wanted(r["path"]) and done.get((r["id"], 0)) != version(r):
            items.append(("img", r))
    return items


def load_image(path):
    from PIL import Image
    if path.lower().endswith((".heic", ".heif")):
        import pillow_heif
        pillow_heif.register_heif_opener()
    with Image.open(path) as im:
        im = im.convert("RGB")
        if min(im.size) < MIN_IMAGE_SIDE:
            return None
        im.thumbnail((2400, 2400))
        return np.asarray(im)


def render_page(doc, page):
    pix = doc[page - 1].get_pixmap(dpi=DPI)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()


def run(targets=None):
    import pymupdf
    pymupdf.TOOLS.mupdf_display_errors(False)
    pymupdf.TOOLS.mupdf_display_warnings(False)
    from .ocr import make_engine

    con = connect()
    con.row_factory = sqlite3.Row
    print(f"removed OCR text of {drop_unwanted(con):,} skipped files", flush=True)
    print(f"restored {restore(con):,} OCR pages into the index", flush=True)
    items = todo_list(con)
    if targets:
        low = [t.lower().rstrip("\\/") for t in targets]
        items = [it for it in items if any(it[1]["path"].lower().startswith(t) for t in low)]
    n_pdf = sum(1 for k, _ in items if k == "pdf")
    print(f"to read: {n_pdf:,} PDF pages + {len(items) - n_pdf:,} images", flush=True)
    if not items:
        return

    t0 = time.time()
    lex = build_lexicon(r[0] for r in con.execute(
        "SELECT t.text FROM chunks_fts t JOIN chunks c ON c.id = t.rowid WHERE c.source IS NULL"))
    print(f"Kazakh word list: {len(lex):,} words ({time.time() - t0:.0f} s)", flush=True)
    device, ocr = make_engine()
    print(f"OCR on {device}", flush=True)

    stats = {"pages": 0, "chars": 0, "empty": 0, "errors": 0, "private": 0}
    t0, docs = time.time(), {}
    for i, (kind, r) in enumerate(items, 1):
        while not plugged_in():
            print("  on battery - paused, plug in to continue", flush=True)
            time.sleep(60)
        fid, page = r["id"], r["page"]
        try:
            if kind == "pdf":
                if r["path"] not in docs:
                    docs.clear()                       # keep one PDF open at a time
                    docs[r["path"]] = pymupdf.open(r["path"])
                img = render_page(docs[r["path"]], page)
            else:
                img = load_image(r["path"])
            text, boxes = ("", []) if img is None else ocr(img)
            text = kazakh_fix(fix_mixed_scripts(text), lex)
        except Exception as e:
            stats["errors"] += 1
            text, boxes = "", []
            con.execute("UPDATE files SET error=? WHERE id=?", (f"OCR {type(e).__name__}: {e}"[:300], fid))

        old = [c[0] for c in con.execute(
            "SELECT id FROM chunks WHERE file_id=? AND page=? AND source='ocr'", (fid, page))]
        if old:
            con.executemany("DELETE FROM chunks_fts WHERE rowid=?", [(c,) for c in old])
            con.execute(f"DELETE FROM chunks WHERE id IN ({','.join('?' * len(old))})", old)
        con.execute("INSERT OR REPLACE INTO ocr_text VALUES (?,?,?,?,?)",
                    (fid, page, version(r), text, json.dumps(boxes)))
        if text.strip():
            add_chunks(con, fid, page, text)
            stats["chars"] += len(text)
            f = con.execute("SELECT private_type FROM files WHERE id=?", (fid,)).fetchone()
            if not f["private_type"]:
                priv = analyze(text)
                if priv:
                    con.execute("UPDATE files SET private_type=?, private_summary=? WHERE id=?",
                                (priv["type"], json.dumps(priv["summary"], ensure_ascii=False), fid))
                    stats["private"] += 1
        else:
            stats["empty"] += 1
        stats["pages"] += 1

        if i % COMMIT_EVERY == 0:
            con.commit()
        if i % 100 == 0:
            rate = i / (time.time() - t0)
            print(f"  {i:,}/{len(items):,}  {rate:.2f}/s  ~{(len(items) - i) / rate / 3600:.1f} h left",
                  flush=True)
    con.commit()
    print(f"\nDone in {(time.time() - t0) / 3600:.1f} h: {stats['pages']:,} read, {stats['empty']:,} without text,"
          f" {stats['errors']:,} errors, {stats['private']:,} newly private")
