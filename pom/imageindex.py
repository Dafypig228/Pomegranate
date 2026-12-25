"""
Step 4: image search index (SigLIP 2).

What gets a picture vector:
  * image files (photos, screenshots, scans): the whole picture, plus a 3x3 grid of
    half-size tiles for big pictures, so a small detail can be found
  * PDF pages: the whole page, plus crops around pictures / diagrams on it
    (crop_plan.py); scanned pages get the tile grid instead, minus text-only tiles

Every vector is one row in `visuals` (file, page, region). Rendering runs in
several worker processes (CPU) while the GPU encodes. Resumable; pauses on battery.
"""

import json
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import config as C
from . import vectors
from .db import connect

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif", ".gif"}
MIN_IMAGE_BYTES = 20_000          # icons, emoji, stickers
MIN_SIDE = 128
TILE_MIN_SIDE = 900               # pictures at least this big also get the 3x3 tile grid
SIZE = 224                        # SigLIP input; workers resize, so little data moves between processes
PAGES_PER_JOB = 16
WORKERS = 5                       # i5-11400H: 6 cores, one left for the GPU feeder + you
PART_SIZE = 2000

SCHEMA = """
CREATE TABLE IF NOT EXISTS visuals (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,   -- = vector id; never reused
    file_id INTEGER NOT NULL,
    page    INTEGER,                             -- PDF page, 0 for image files
    kind    TEXT,                                -- image | tile | page | crop
    box     TEXT                                 -- JSON [x0,y0,x1,y1] as fractions of the picture/page
);
CREATE INDEX IF NOT EXISTS visuals_file ON visuals(file_id);
CREATE TABLE IF NOT EXISTS visual_files (
    file_id INTEGER PRIMARY KEY,
    ver     TEXT,
    n       INTEGER
);
"""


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


# ------------------------------------------------------------------ worker side (separate processes)

def _square(img):
    from PIL import Image
    return np.asarray(img.convert("RGB").resize((SIZE, SIZE), Image.BICUBIC), dtype=np.uint8)


def _tiles(w, h):
    out = []
    for r in range(3):
        for c in range(3):
            out.append((c / 4, r / 4, c / 4 + 0.5, r / 4 + 0.5))
    return out


def _is_blank(img):
    from PIL import ImageStat
    return max(ImageStat.Stat(img.convert("L").resize((64, 64))).stddev) < 6


def work_image(path):
    """-> list of (page, kind, box, 224x224x3 array)"""
    from PIL import Image
    if path.lower().endswith((".heic", ".heif")):
        import pillow_heif
        pillow_heif.register_heif_opener()
    with Image.open(path) as im:
        im.seek(0)                                     # first frame of a GIF
        im = im.convert("RGB")
    w, h = im.size
    if min(w, h) < MIN_SIDE:
        return []
    if max(w, h) > 2400:
        im.thumbnail((2400, 2400))
        w, h = im.size
    out = [(0, "image", [0, 0, 1, 1], _square(im))]
    if min(w, h) >= TILE_MIN_SIDE:
        for b in _tiles(w, h):
            t = im.crop((int(b[0] * w), int(b[1] * h), int(b[2] * w), int(b[3] * h)))
            if not _is_blank(t):
                out.append((0, "tile", list(b), _square(t)))
    return out


def work_pdf(path, pages, ocr_boxes):
    """pages: list of page numbers (1-based); ocr_boxes: {page: [[x0,y0,x1,y1] fractions]}"""
    import pymupdf
    from PIL import Image
    from .crop_plan import plan_page
    pymupdf.TOOLS.mupdf_display_errors(False)
    pymupdf.TOOLS.mupdf_display_warnings(False)
    out = []
    with pymupdf.open(path) as doc:
        for pno in pages:
            try:
                page = doc[pno - 1]
                pr = page.rect
                if pr.width <= 0 or pr.height <= 0:
                    continue
                boxes = [[b[0] * pr.width, b[1] * pr.height, b[2] * pr.width, b[3] * pr.height]
                         for b in ocr_boxes.get(pno, [])]
                mode, rects, _ = plan_page(page, ocr_boxes=boxes or None)
                regions = [("page", pr)] + [("tile" if mode == "tiles" else "crop", r) for r in rects]
                for kind, r in regions:
                    zoom = min(4.0, 448 / max(r.width, r.height))
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=r, alpha=False)
                    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                    if kind != "page" and _is_blank(img):
                        continue
                    box = [round((r.x0 - pr.x0) / pr.width, 4), round((r.y0 - pr.y0) / pr.height, 4),
                           round((r.x1 - pr.x0) / pr.width, 4), round((r.y1 - pr.y0) / pr.height, 4)]
                    out.append((pno, kind, box, _square(img)))
            except Exception:
                continue                               # one broken page doesn't stop the file
    return out


def work(job):
    kind, file_id, path, arg, ocr = job
    try:
        res = work_image(path) if kind == "img" else work_pdf(path, arg, ocr)
        return file_id, kind, arg, res, None
    except Exception as e:
        return file_id, kind, arg, [], f"{type(e).__name__}: {e}"[:300]


# ------------------------------------------------------------------ main process

def todo_jobs(con, targets=None):
    done = dict(con.execute("SELECT file_id, ver FROM visual_files"))
    low = [t.lower().rstrip("\\/") for t in (targets or [])]
    jobs, files = [], {}
    rows = con.execute(
        "SELECT id, path, ext, fp, size, mtime_ns FROM files WHERE level = 'full' AND status != 'missing' "
        "AND cloud_only = 0").fetchall()
    for r in rows:
        ext = (r["ext"] or "").lower()
        if ext != ".pdf" and (ext not in IMAGE_EXTS or r["size"] < MIN_IMAGE_BYTES):
            continue
        if not wanted(r["path"]) or done.get(r["id"]) == version(r):
            continue
        if low and not any(r["path"].lower().startswith(t) for t in low):
            continue
        files[r["id"]] = r
    pdf_pages = {}
    for fid, page in con.execute("SELECT file_id, page FROM pdf_pages ORDER BY file_id, page"):
        if fid in files:
            pdf_pages.setdefault(fid, []).append(page)
    for fid, r in files.items():
        if (r["ext"] or "").lower() != ".pdf":
            jobs.append(("img", fid, r["path"], None, None))
            continue
        pages = pdf_pages.get(fid, [])
        boxes = {p: json.loads(b or "[]") for p, b in con.execute(
            "SELECT page, boxes FROM ocr_text WHERE file_id=?", (fid,))}
        for i in range(0, len(pages), PAGES_PER_JOB):
            part = pages[i:i + PAGES_PER_JOB]
            jobs.append(("pdf", fid, r["path"], part, {p: boxes[p] for p in part if p in boxes}))
    return jobs, files


def run(targets=None):
    from collections import deque
    from PIL import Image
    from .visual import Siglip

    con = connect()
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    jobs, files = todo_jobs(con, targets)
    n_pdf = sum(1 for j in jobs if j[0] == "pdf")
    n_pages = sum(len(j[3]) for j in jobs if j[0] == "pdf")
    print(f"to do: {len(jobs) - n_pdf:,} images + {n_pages:,} PDF pages in "
          f"{len({j[1] for j in jobs if j[0] == 'pdf'}):,} PDFs", flush=True)
    if not jobs:
        return

    t0 = time.time()
    enc = Siglip()
    print(f"SigLIP 2 on {enc.device} ({time.time() - t0:.0f} s)", flush=True)

    # a file that is (re)done loses its old regions; their old vectors then point at nothing
    for fid in {j[1] for j in jobs}:
        con.execute("DELETE FROM visuals WHERE file_id=?", (fid,))
    con.commit()

    left = {}                                  # file_id -> jobs not finished yet
    for j in jobs:
        left[j[1]] = left.get(j[1], 0) + 1
    counts, finished = {}, []                  # finished: files whose vectors wait in the buffer
    buf_ids, buf_vecs, batch = [], [], []      # batch: (file_id, page, kind, box, array) to encode
    stats = {"vectors": 0, "errors": 0}

    def encode():
        if not batch:
            return
        vecs = enc.images([Image.fromarray(b[4]) for b in batch])
        for (fid, page, kind, box, _), v in zip(batch, vecs):
            buf_ids.append(con.execute("INSERT INTO visuals(file_id, page, kind, box) VALUES (?,?,?,?)",
                                       (fid, page, kind, json.dumps(box))).lastrowid)
        buf_vecs.append(vecs)
        stats["vectors"] += len(batch)
        batch.clear()

    def save(force=False):
        """rows committed first (their ids are then final), then vectors, then 'file done' marks."""
        if not force and len(buf_ids) < PART_SIZE:
            return
        encode()
        con.commit()
        if buf_ids:
            vectors.save_part(buf_ids, np.concatenate(buf_vecs), C.IMAGE_VEC_DIR)
        buf_ids.clear()
        buf_vecs.clear()
        for fid in finished:
            con.execute("INSERT OR REPLACE INTO visual_files VALUES (?,?,?)",
                        (fid, version(files[fid]), counts.get(fid, 0)))
        finished.clear()
        con.commit()

    t0, done_jobs, last_print = time.time(), 0, time.time()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        it = iter(jobs)
        flying = deque()
        for j in it:                                    # keep a few jobs ahead of the GPU, not all
            flying.append(pool.submit(work, j))
            if len(flying) >= WORKERS * 3:
                break
        while flying:
            file_id, kind, arg, res, err = flying.popleft().result()
            nxt = next(it, None)
            if nxt is not None:
                flying.append(pool.submit(work, nxt))
            while not plugged_in():
                print("  on battery - paused, plug in to continue", flush=True)
                time.sleep(60)
            if err:
                stats["errors"] += 1
                con.execute("UPDATE files SET error=? WHERE id=?", (f"images {err}", file_id))
            for page, k, box, arr in res:
                batch.append((file_id, page, k, box, arr))
            counts[file_id] = counts.get(file_id, 0) + len(res)
            if len(batch) >= 64:
                encode()
            left[file_id] -= 1
            if left[file_id] == 0:
                encode()                                # this file's last regions get their ids now
                finished.append(file_id)
            save()
            done_jobs += 1
            if time.time() - last_print > 60:
                last_print = time.time()
                rate = done_jobs / (time.time() - t0)
                print(f"  {done_jobs:,}/{len(jobs):,} jobs  {stats['vectors']:,} pictures  "
                      f"{stats['vectors'] / (time.time() - t0):.1f} pictures/s  "
                      f"~{(len(jobs) - done_jobs) / rate / 3600:.1f} h left", flush=True)
    save(force=True)
    print(f"\nDone in {(time.time() - t0) / 3600:.2f} h: {stats['vectors']:,} pictures from "
          f"{len(files):,} files, {stats['errors']:,} errors", flush=True)
