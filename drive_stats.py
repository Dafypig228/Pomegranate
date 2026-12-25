"""
Where a drive's files and text pieces sit, folder by folder. Read-only.
    python drive_stats.py text   <root> [depth]          text pieces per folder (default depth 3)
    python drive_stats.py images <root> [from] [to]      folders with pictures: count, date span
                                                         from/to = YYYY-MM-DD (file modified time)
Private files are counted but never named.
"""
import collections
import datetime as dt
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pom.config import DB_PATH

# installed programs, engines, libraries: not the user's own pictures
JUNK = ("\\unity\\", "\\program files", "\\adobe ", "blender-2.", "\\addons\\", "\\lib\\", "\\go\\src",
        "\\packagemanager\\", "\\curseforge\\", "\\windows\\", "\\appdata\\", "meshroom", "\\node_modules\\",
        "\\library\\", "\\packages\\", "\\icons", "\\textures", "\\$sysreset", "\\site-packages\\",
        "\\.thumbnails\\", "\\bin\\", "\\obj\\", "\\samples~", "\\resources\\", "\\steamapps\\")
IMG = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".exr", ".hdr")


def cut(folder, depth):
    parts = folder.rstrip("\\").split("\\")
    return "\\".join(parts[:depth + 1])


def day(ns):
    return dt.datetime.fromtimestamp(ns / 1e9).strftime("%Y-%m-%d") if ns else "?"


def main():
    mode, root = sys.argv[1], sys.argv[2]
    like = root.rstrip("\\") + "\\%"
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    if mode == "text":
        depth = int(sys.argv[3]) if len(sys.argv) > 3 else 3
        agg = collections.Counter()
        files = collections.Counter()
        for folder, n in con.execute(
                "SELECT f.folder, count(c.id) FROM chunks c JOIN files f ON f.id = c.file_id "
                "WHERE f.path LIKE ? GROUP BY f.id", (like,)):
            k = cut(folder, depth)
            agg[k] += n
            files[k] += 1
        total = sum(agg.values())
        print(f"{total:,} text pieces under {root}\n")
        for k, n in agg.most_common(60):
            print(f"{n:>10,}  {n / total:6.1%}  {files[k]:>7,} files  {k}")
    else:
        lo = sys.argv[3] if len(sys.argv) > 3 else "0000"
        hi = sys.argv[4] if len(sys.argv) > 4 else "9999"
        q = "SELECT folder, mtime_ns, private_type FROM files WHERE path LIKE ? AND status != 'missing' AND (" + \
            " OR ".join("lower(ext) = ?" for _ in IMG) + ")"
        rows = con.execute(q, (like, *IMG)).fetchall()
        f = collections.defaultdict(lambda: [0, "9999", "0000", 0])
        for folder, m, priv in rows:
            d = day(m)
            if not (lo <= d <= hi + "~") or any(j in (folder.lower() + "\\") for j in JUNK):
                continue
            r = f[folder]
            r[0] += 1
            r[1] = min(r[1], d)
            r[2] = max(r[2], d)
            r[3] += bool(priv)
        print(f"{sum(r[0] for r in f.values()):,} pictures in {len(f):,} folders ({lo} .. {hi})\n")
        for folder, (n, a, b, p) in sorted(f.items(), key=lambda kv: -kv[1][0])[:80]:
            print(f"{n:>6}  {a} .. {b}  {folder}" + (f"  ({p} private)" if p else ""))


if __name__ == "__main__":
    main()
