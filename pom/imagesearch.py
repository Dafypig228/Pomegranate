"""Step 4: find pictures (photos, screenshots, regions of PDF pages) by a description."""

import json
import sqlite3

from .private import mask


def where(kind, box, page):
    """Plain words for where the match is: 'whole picture', 'page 3, bottom-right corner' ..."""
    if kind in ("image", "page"):
        part = "whole picture" if kind == "image" else "whole page"
    else:
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        v = "top" if cy < 0.36 else "bottom" if cy > 0.64 else ""
        h = "left" if cx < 0.36 else "right" if cx > 0.64 else ""
        spot = f"{v}-{h} corner" if v and h else (v or h or "middle")
        size = (x1 - x0) * (y1 - y0)
        part = f"{spot}, {'small part' if size < 0.1 else 'about ' + str(round(size * 100 / 5) * 5) + '% of it'}"
    return f"page {page}, {part}" if page else part


def find(q, con, enc, index, limit=8, k=400):
    """-> list of {id, visual, path, page, where, score, private?} best file first."""
    con.row_factory = sqlite3.Row
    ids, scores = index.top(enc.texts([q])[0], k=k)
    out, seen = [], set()
    for vid, score in zip(ids, scores):
        v = con.execute("SELECT v.file_id, v.page, v.kind, v.box, f.path, f.private_type, f.private_summary "
                        "FROM visuals v JOIN files f ON f.id = v.file_id WHERE v.id=? AND f.status != 'missing'",
                        (vid,)).fetchone()
        if v is None or v["file_id"] in seen:
            continue                       # stale vector, or a file already listed with a better match
        seen.add(v["file_id"])
        item = {"id": v["file_id"], "visual": vid, "path": mask(v["path"]), "page": v["page"] or None,
                "where": where(v["kind"], json.loads(v["box"]), v["page"]), "score": round(score, 3)}
        if v["private_type"]:
            item["private"] = json.loads(v["private_summary"] or "{}")
        out.append(item)
        if len(out) >= limit:
            break
    return out


def render(con, visual_id, max_side=768):
    """JPEG bytes of the matched region (for show_picture). None for private files."""
    import io

    from PIL import Image
    v = con.execute("SELECT v.page, v.kind, v.box, f.path, f.private_type FROM visuals v "
                    "JOIN files f ON f.id = v.file_id WHERE v.id=?", (visual_id,)).fetchone()
    if v is None:
        raise ValueError(f"no picture {visual_id}")
    page, kind, box, path, private = v
    if private:
        return None
    x0, y0, x1, y1 = json.loads(box)
    if path.lower().endswith(".pdf"):
        import pymupdf
        with pymupdf.open(path) as doc:
            p = doc[page - 1]
            r = p.rect
            clip = pymupdf.Rect(r.x0 + x0 * r.width, r.y0 + y0 * r.height, r.x0 + x1 * r.width, r.y0 + y1 * r.height)
            zoom = min(4.0, max_side / max(clip.width, clip.height))
            pix = p.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip, alpha=False)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    else:
        if path.lower().endswith((".heic", ".heif")):
            import pillow_heif
            pillow_heif.register_heif_opener()
        with Image.open(path) as im:
            im.seek(0)
            im = im.convert("RGB")
            w, h = im.size
            img = im.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue()
