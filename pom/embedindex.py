"""
Step 2b: embed text pieces with bge-m3. Resumable: stop with Ctrl+C any time,
run again and it continues. Pauses while the laptop runs on battery.
"""

import time

from . import config as C
from . import vectors
from .db import connect

PART_SIZE = 2000


def plugged_in():
    try:
        import psutil
        b = psutil.sensors_battery()
        return b is None or b.power_plugged
    except Exception:
        return True


def wanted(path, ext):
    p = path.lower()
    return ext not in C.MEANING_SKIP_EXTS and not any(s.lower() in p for s in C.MEANING_SKIP_PARTS) \
        and not C.program_junk(path)


def under(path, targets):
    p = path.lower()
    return not targets or any(p.startswith(t.lower().rstrip("\\/")) for t in targets)


def pending(con, targets=None):
    done = vectors.done_ids()
    rows = con.execute(
        "SELECT c.id, f.path, f.ext, f.id, f.fp, f.size FROM chunks c JOIN files f ON f.id = c.file_id "
        "WHERE f.level IN ('full', 'chat') AND f.status != 'missing' ORDER BY f.id").fetchall()
    # exact copies (same fingerprint) need vectors once: search already lists a file's copies
    owner = {}
    for _, _, _, fid, fp, size in rows:
        if fp:
            owner.setdefault((fp, size), fid)
    copy = {fid for _, _, _, fid, fp, size in rows if fp and owner[(fp, size)] != fid}
    todo = [cid for cid, path, ext, fid, _, _ in rows
            if cid not in done and fid not in copy and wanted(path, ext or "") and under(path, targets)]
    skipped = sum(1 for _, path, ext, fid, _, _ in rows if fid in copy or not wanted(path, ext or ""))
    return todo, len(done), skipped


def run(embedder_factory=None, targets=None):
    """targets: optional list of folders/files to embed now (a quick test); the rest waits."""
    con = connect()
    todo, already, skipped = pending(con, targets)
    print(f"{already:,} pieces already embedded, {len(todo):,} to go, {skipped:,} left to keyword search only",
          flush=True)
    if not todo:
        return
    # read texts and sort by length: similar lengths in one batch = less padding = faster
    texts = {}
    for i in range(0, len(todo), 900):
        ids = todo[i:i + 900]
        for rid, text in con.execute(f"SELECT rowid, text FROM chunks_fts WHERE rowid IN ({','.join('?' * len(ids))})", ids):
            texts[rid] = text
    order = sorted(texts, key=lambda r: len(texts[r]))

    print("Loading bge-m3 ...", flush=True)
    emb = (embedder_factory or __import__("pom.embed", fromlist=["Embedder"]).Embedder)()
    t0, done = time.time(), 0
    for s in range(0, len(order), PART_SIZE):
        while not plugged_in():
            print("  on battery - paused, plug in to continue", flush=True)
            time.sleep(60)
        ids = order[s:s + PART_SIZE]
        vecs = emb([texts[i] for i in ids])
        vectors.save_part(ids, vecs)
        done += len(ids)
        rate = done / (time.time() - t0)
        print(f"  {already + done:,}/{already + len(order):,}  {rate:.1f} pieces/s,"
              f" ~{(len(order) - done) / rate / 3600:.1f} h left", flush=True)
    print(f"Done in {(time.time() - t0) / 3600:.1f} h")
