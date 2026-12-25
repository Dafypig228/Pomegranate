"""
Find every Blender render on the drives by the metadata Blender writes into its PNG/JPG output
(RenderTime, Frame, Scene, Camera, File = the .blend it came from). Groups them by folder.
    python render_find.py
Reads only file headers. Private files are skipped.
"""
import collections
import os
import sqlite3
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pom.config import DB_PATH

KEYS = ("RenderTime", "Frame", "Scene", "Camera", "File", "Date", "Time", "Software", "Note")


def meta(path):
    from PIL import Image
    with Image.open(path) as im:
        info = {k: v for k, v in im.info.items() if isinstance(v, str)}
        if hasattr(im, "text"):
            info.update({k: v for k, v in im.text.items() if isinstance(v, str)})
    return {k: fix(v) for k, v in info.items()}


def fix(v):
    """Blender writes UTF-8 into PNG tEXt, which PIL reads as latin-1 (Р—Р°... style garbage)."""
    try:
        return v.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return v


def main():
    t0 = time.time()
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    rows = con.execute("SELECT path FROM files WHERE status != 'missing' AND cloud_only = 0 "
                       "AND private_type IS NULL AND lower(ext) IN ('.png', '.jpg', '.jpeg') "
                       "AND lower(path) NOT LIKE '%\\.thumbnails\\%'").fetchall()
    folders = collections.defaultdict(lambda: {"n": 0, "blend": collections.Counter(), "dates": set(),
                                               "example": ""})
    checked = 0
    for (p,) in rows:
        try:
            m = meta(p)
        except Exception:
            continue
        checked += 1
        is_render = "RenderTime" in m or ("Software" in m and "blender" in m["Software"].lower()) \
            or ("File" in m and m["File"].lower().endswith((".blend", ".blend1")))
        if not is_render:
            continue
        f = folders[os.path.dirname(p)]
        f["n"] += 1
        if m.get("File"):
            f["blend"][m["File"]] += 1
        if m.get("Date"):
            f["dates"].add(m["Date"][:10])
        if not f["example"]:
            f["example"] = os.path.basename(p) + "  " + ", ".join(f"{k}={m[k]}" for k in KEYS if k in m)[:200]
    print(f"checked {checked:,} pictures in {time.time() - t0:.0f} s")
    print(f"folders with Blender renders: {len(folders)}\n")
    for folder, f in sorted(folders.items(), key=lambda kv: -kv[1]["n"]):
        dates = sorted(f["dates"])
        span = f"{dates[0]} .. {dates[-1]}" if dates else "no date"
        print(f"{f['n']:5}  {folder}   [{span}]")
        for b, n in f["blend"].most_common(3):
            print(f"         from {b} ({n})")
        print(f"         e.g. {f['example']}")


if __name__ == "__main__":
    main()
