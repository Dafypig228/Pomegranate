"""Total length of all videos (and audio) on the drives, by folder. Reads only file headers.
    python video_stats.py
"""
import collections
import os
import sqlite3
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pom.config import DB_PATH

VIDEO = (".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".wmv", ".flv", ".3gp", ".ts")
AUDIO = (".mp3", ".wav", ".m4a", ".ogg", ".opus", ".flac", ".aac", ".wma")


def duration(path):
    import cv2
    cap = cv2.VideoCapture(path)
    try:
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        return n / fps if fps > 0 and n > 0 else None
    finally:
        cap.release()


def main():
    t0 = time.time()
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    rows = con.execute("SELECT path, ext, size, cloud_only FROM files WHERE status != 'missing'").fetchall()
    vids = [r for r in rows if (r[1] or "").lower() in VIDEO]
    auds = [r for r in rows if (r[1] or "").lower() in AUDIO]
    total, unknown, cloud = 0.0, 0, 0
    by_folder = collections.Counter()
    longest = []
    for p, ext, size, co in vids:
        if co:
            cloud += 1
            continue
        d = duration(p)
        if d is None:
            unknown += 1
            continue
        total += d
        parts = p.split("\\")
        by_folder["\\".join(parts[:3])] += d
        longest.append((d, p))
    print(f"videos: {len(vids):,} files, {cloud:,} online-only, {unknown:,} unreadable")
    print(f"total video length: {total / 3600:.1f} h (local files)")
    print("by folder (hours):")
    for f, d in by_folder.most_common(15):
        print(f"  {d / 3600:7.1f}  {f}")
    print("longest:")
    for d, p in sorted(longest, reverse=True)[:8]:
        print(f"  {d / 60:7.1f} min  {p}")
    asize = sum(r[2] for r in auds if not r[3])
    print(f"audio files: {len(auds):,}, {asize / 1e9:.2f} GB")
    imgs = con.execute("SELECT COUNT(*), SUM(cloud_only) FROM files WHERE status != 'missing' AND lower(ext) IN "
                       "('.jpg','.jpeg','.png','.heic','.webp')").fetchone()
    print(f"pictures: {imgs[0]:,} files, {imgs[1] or 0:,} online-only (not downloaded)")
    print(f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
