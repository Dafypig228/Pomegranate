"""
Look where the scanner never looks: C:\\Windows.old (an earlier Windows install's user folders)
and the Recycle Bin on every drive. Lists folders with pictures and .blend files; names only.
    python find_hidden.py
"""
import collections
import os
import struct
import sys

PICS = (".png", ".jpg", ".jpeg", ".exr", ".webp", ".tif", ".tiff")


def walk_old():
    root = r"C:\Windows.old\Users"
    if not os.path.isdir(root):
        print("no C:\\Windows.old\\Users")
        return
    print("users in Windows.old:", ", ".join(os.listdir(root)))
    pics, blends = collections.Counter(), []
    for dirpath, dirnames, filenames in os.walk(root):
        low = dirpath.lower()
        if "\\appdata" in low or "\\node_modules" in low or "\\.git" in low:
            dirnames[:] = []
            continue
        for f in filenames:
            e = os.path.splitext(f)[1].lower()
            if e in PICS:
                pics[dirpath] += 1
            elif e in (".blend", ".blend1"):
                blends.append(os.path.join(dirpath, f))
    print("\nfolders with most pictures:")
    for d, n in pics.most_common(25):
        print(f"  {n:5}  {d}")
    print(f"\n.blend files: {len(blends)}")
    for b in blends[:40]:
        print("  ", b)


def recycle_bin():
    print("\nRecycle Bin (original paths of deleted items):")
    found = 0
    for drive in ("C:\\", "D:\\"):
        rb = os.path.join(drive, "$Recycle.Bin")
        if not os.path.isdir(rb):
            continue
        for sid in os.listdir(rb):
            d = os.path.join(rb, sid)
            try:
                names = os.listdir(d)
            except OSError:
                continue
            for n in names:
                if not n.startswith("$I"):
                    continue
                try:
                    raw = open(os.path.join(d, n), "rb").read()
                    ver = struct.unpack("<q", raw[:8])[0]
                    size = struct.unpack("<q", raw[8:16])[0]
                    if ver == 2:
                        ln = struct.unpack("<i", raw[24:28])[0]
                        orig = raw[28:28 + 2 * ln].decode("utf-16-le").rstrip("\x00")
                    else:
                        orig = raw[24:24 + 520].decode("utf-16-le").split("\x00")[0]
                except Exception:
                    continue
                r_path = os.path.join(d, "$R" + n[2:])
                kind = "folder" if os.path.isdir(r_path) else "file"
                found += 1
                print(f"  {kind:6} {size / 1e6:9.1f} MB  {orig}")
    print(f"  ({found} items)")


if __name__ == "__main__":
    walk_old()
    recycle_bin()
