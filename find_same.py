"""
Find copies of given pictures anywhere on the drives (resized, recompressed or cropped a little).
    python find_same.py <ref picture> [<ref picture> ...] [--root E:\\]
Compares a 16x16 difference hash of every picture with the references; prints the closest ones.
Read-only. Private files are compared but never printed by name.
"""
import os
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pom.config import DB_PATH

EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff")


def dhash(path, n=16):
    from PIL import Image
    with Image.open(path) as im:
        if im.format == "JPEG":
            im.draft("L", (n * 8, n * 8))
        g = im.convert("L").resize((n + 1, n), Image.BILINEAR)
    px = list(g.getdata())
    bits = 0
    for y in range(n):
        row = px[y * (n + 1):(y + 1) * (n + 1)]
        for x in range(n):
            bits = bits << 1 | (row[x] > row[x + 1])
    return bits


def main():
    args = sys.argv[1:]
    root = None
    if "--root" in args:
        i = args.index("--root")
        root = args[i + 1]
        args = args[:i] + args[i + 2:]
    refs = [(os.path.basename(r), dhash(r)) for r in args]
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    q = ("SELECT path, private_type FROM files WHERE status != 'missing' AND cloud_only = 0 "
         "AND lower(path) NOT LIKE '%\\.thumbnails\\%' AND (" + " OR ".join("lower(ext) = ?" for _ in EXTS) + ")")
    params = list(EXTS)
    if root:
        q += " AND path LIKE ?"
        params.append(root.rstrip("\\") + "\\%")
    rows = con.execute(q, params).fetchall()
    print(f"comparing {len(rows):,} pictures with {len(refs)} reference(s)", flush=True)
    t0 = time.time()
    best = {name: [] for name, _ in refs}

    def one(row):
        try:
            return row, dhash(row[0])
        except Exception:
            return row, None

    done = 0
    with ThreadPoolExecutor(8) as ex:
        for (path, priv), h in ex.map(one, rows, chunksize=64):
            done += 1
            if done % 5000 == 0:
                print(f"  {done:,} ({time.time() - t0:.0f} s)", flush=True)
            if h is None:
                continue
            for name, rh in refs:
                d = bin(h ^ rh).count("1")
                if d <= 60:
                    best[name].append((d, "(private file)" if priv else path))
    for name, hits in best.items():
        hits.sort()
        print(f"\n{name}: {len(hits)} close pictures (distance out of 256; under ~25 = same picture)")
        for d, p in hits[:15]:
            print(f"  {d:3}  {p}")
    print(f"\ndone in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
