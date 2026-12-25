"""
Contact sheets for checking test answers by eye.
    python look_files.py blend <folder>...        previews stored inside .blend files
    python look_files.py images <folder> [n]      n evenly spaced pictures from a folder (default 24)
    python look_files.py pages <file.pdf>...      each PDF page as a readable JPEG (reports/look/pages_<name>_<n>.jpg)
Writes reports/look/<name>.jpg; numbered tiles, with an index .txt of which file each number is.
Private files (marked in the index) are never put on a sheet.
"""
import gzip
import io
import os
import sqlite3
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "reports" / "look"
sys.path.insert(0, str(HERE))


def private_paths():
    from pom.config import DB_PATH
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    return {p.lower() for (p,) in con.execute("SELECT path FROM files WHERE private_type IS NOT NULL")}


def blend_preview(path):
    """RGBA preview from the TEST block of a .blend file (Blender 2.5-4.x layout), or None."""
    from PIL import Image
    with open(path, "rb") as f:
        head = f.read(4)
        f.seek(0)
        if head[:2] == b"\x1f\x8b":
            data = gzip.open(f).read(64 << 20)
        elif head == b"\x28\xb5\x2f\xfd":
            import zstandard
            data = zstandard.ZstdDecompressor().stream_reader(f).read(64 << 20)
        else:
            data = f.read(64 << 20)
    if not data.startswith(b"BLENDER"):
        return None
    if data[7:8] in (b"_", b"-"):                       # classic 12-byte header
        ptr = 4 if data[7:8] == b"_" else 8
        end = "<" if data[8:9] == b"v" else ">"
        pos, bh = 12, 16 + ptr
        while pos + bh <= len(data):
            code = data[pos:pos + 4]
            size = struct.unpack(end + "i", data[pos + 4:pos + 8])[0]
            body = pos + bh
            if code == b"TEST":
                w, h = struct.unpack(end + "ii", data[body:body + 8])
                px = data[body + 8:body + 8 + w * h * 4]
                if w <= 0 or h <= 0 or len(px) < w * h * 4:
                    return None
                return Image.frombytes("RGBA", (w, h), px).transpose(Image.FLIP_TOP_BOTTOM)
            if code == b"ENDB" or size < 0:
                return None
            pos = body + size
        return None
    # Blender 5.x header: "BLENDER" + 2-digit header size + "-" + 2-digit format + endian + version
    hsize = int(data[7:9])
    pos = hsize
    while pos + 32 <= len(data):
        code = data[pos:pos + 4]
        size = struct.unpack("<q", data[pos + 16:pos + 24])[0]
        body = pos + 32
        if code == b"TEST":
            w, h = struct.unpack("<ii", data[body:body + 8])
            px = data[body + 8:body + 8 + w * h * 4]
            if w <= 0 or h <= 0 or len(px) < w * h * 4:
                return None
            return Image.frombytes("RGBA", (w, h), px).transpose(Image.FLIP_TOP_BOTTOM)
        if code == b"ENDB" or size < 0:
            return None
        pos = body + size
    return None


def sheet(tiles, name):
    from PIL import Image, ImageDraw
    OUT.mkdir(parents=True, exist_ok=True)
    cols, side = 6, 220
    rows = (len(tiles) + cols - 1) // cols
    img = Image.new("RGB", (cols * side, max(1, rows) * side), "white")
    d = ImageDraw.Draw(img)
    lines = []
    for i, (label, im) in enumerate(tiles):
        x, y = (i % cols) * side, (i // cols) * side
        if im is not None:
            t = im.convert("RGB")
            t.thumbnail((side - 8, side - 28))
            img.paste(t, (x + 4, y + 24))
        d.rectangle([x, y, x + 30, y + 20], fill="black")
        d.text((x + 4, y + 4), str(i + 1), fill="white")
        lines.append(f"{i + 1}\t{label}")
    img.save(OUT / f"{name}.jpg", quality=85)
    (OUT / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote reports/look/{name}.jpg ({len(tiles)} tiles)")


def main():
    mode, args = sys.argv[1], sys.argv[2:]
    priv = private_paths()
    tiles = []
    if mode == "blend":
        for folder in args:
            for p in sorted(Path(folder).rglob("*.blend")):
                if "blenderkit" in str(p).lower():
                    continue
                try:
                    im = blend_preview(p)
                except Exception as e:
                    print(f"  {p}: {type(e).__name__} {e}")
                    im = None
                tiles.append((f"{p}  {'(no preview stored)' if im is None else ''}", im))
        sheet(tiles, "blend_previews")
    elif mode == "blendgrep":                              # which words occur inside a .blend
        import gzip as _gz
        path, words = args[0], args[1:]
        raw = open(path, "rb").read()
        if raw[:4] == b"\x28\xb5\x2f\xfd":
            import zstandard
            raw = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)).read()
        elif raw[:2] == b"\x1f\x8b":
            raw = _gz.decompress(raw)
        print(path, f"{len(raw):,} bytes; header {raw[:12]!r}")
        for w in words:
            print(f"  {w}: {raw.count(w.encode())}")
        names = sorted({m.decode('latin-1') for m in __import__('re').findall(rb'(?:OB|MA|WO|IM|SC)[A-Za-z0-9_. ]{3,40}', raw)})
        print("  objects/materials/worlds/images (first 60):", ", ".join(names[:60]))
        return
    elif mode == "pages":                               # whole pages, big enough to read handwriting
        import fitz
        OUT.mkdir(parents=True, exist_ok=True)
        for path in args:
            if path.lower() in priv:
                print(f"{path}: private, not rendered")
                continue
            doc = fitz.open(path)
            stem = Path(path).stem.replace(" ", "_")[:40]
            for i, page in enumerate(doc, 1):
                pix = page.get_pixmap(dpi=110)
                out = OUT / f"pages_{stem}_{i}.jpg"
                pix.save(str(out), jpg_quality=82) if hasattr(pix, "save") else None
                print(out)
        return
    elif mode == "images":
        from PIL import Image
        folder = Path(args[0])
        n = int(args[1]) if len(args) > 1 else 24
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
        step = max(1, len(files) // n)
        for p in files[::step][:n]:
            if str(p).lower() in priv:
                tiles.append((f"{p}  (private, not shown)", None))
                continue
            try:
                with Image.open(p) as im:
                    tiles.append((str(p), im.copy()))
            except Exception as e:
                tiles.append((f"{p}  ({type(e).__name__})", None))
        print(f"{len(files)} pictures in {folder}")
        sheet(tiles, "images_" + folder.name)


if __name__ == "__main__":
    main()
