"""
Pomegranate - decide what parts of a PDF page get embedded by SigLIP.

Per page:
  * find visual regions: placed raster images (works even when the image
    can't be extracted) + clusters of vector drawings (charts, diagrams)
  * "crops" mode: whole page + one crop per region (padded)
  * "tiles" fallback: when the page has no text layer (scanned), or a region
    covers most of the page (full-page background / scan) -> whole page +
    2x2 + 3x3 tiles, minus tiles that are text-only or blank
"""

import pymupdf

MIN_REGION_FRAC = 0.01     # regions smaller than 1% of the page are ignored (icons, bullets)
BIG_REGION_FRAC = 0.60     # a region this big means "the page is basically one picture"
MERGE_GAP = 12             # points; drawings closer than this join one cluster
PAD_FRAC = 0.04            # crop padding, fraction of the region size
MIN_TEXT_CHARS = 20
FRAME_FRAC = 0.5        # a simple path bigger than half the page = frame/background
CROP_MAX_FRAC = 0.8     # crops bigger than this duplicate the whole-page embedding
TEXT_TILE_FRAC = 0.35
TEXT_IN_BOX_FRAC = 0.3  # ...or, with a table finder match, a table (bar charts have little text)   # tile this much covered by text boxes = text-only
MAX_ASPECT = 12          # regions thinner than 1:12 are rules/bars
TABLE_OVERLAP = 0.6      # vector cluster this much inside a detected table = table


def _area(r):
    return max(0.0, r.width) * max(0.0, r.height)


def _merge(rects, gap):
    """Union rectangles that touch after growing them by `gap`."""
    rects = [pymupdf.Rect(r) for r in rects]
    changed = True
    while changed:
        changed = False
        out = []
        while rects:
            a = rects.pop()
            grown = a + (-gap, -gap, gap, gap)
            i = 0
            while i < len(rects):
                if grown.intersects(rects[i]):
                    a |= rects.pop(i)
                    grown = a + (-gap, -gap, gap, gap)
                    changed = True
                else:
                    i += 1
            out.append(a)
        rects = out
    return rects


def _text_coverage(r, texts):
    a = _area(r)
    return sum(_area(r & t) for t in texts) / a if a else 0


def table_rects(page):
    try:
        return [pymupdf.Rect(t.bbox) for t in page.find_tables().tables]
    except Exception:
        return []


def visual_regions(page):
    """Returns (raster_regions, vector_regions)."""
    pr = page.rect
    page_area = _area(pr)

    # placed raster images: position comes from the page itself, so this works
    # even when the image data can't be extracted
    raster = []
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"]) & pr
        if _area(r) >= MIN_REGION_FRAC * page_area:
            raster.append(r)

    # vector drawings, clustered
    texts = text_rects(page)
    tables = None
    paths = []   # (rect, curved, n_items)
    for d in page.get_drawings():
        r = pymupdf.Rect(d["rect"])
        if r.width < 1 and r.height < 1:
            continue
        # straight lines have zero width or height; PyMuPDF treats such rects
        # as empty and they never touch anything, so give them 1pt thickness
        if r.width < 1:
            r.x0, r.x1 = r.x0 - 0.5, r.x1 + 0.5
        if r.height < 1:
            r.y0, r.y1 = r.y0 - 0.5, r.y1 + 0.5
        r &= pr
        if _area(r) > FRAME_FRAC * page_area:
            continue          # one path bigger than half the page = frame / background box
        paths.append((r, any(it[0] == "c" for it in d["items"]), len(d["items"])))
    vector = []
    for c in _merge([r for r, _, _ in paths], MERGE_GAP):
        if c.width < 3 or c.height < 3 or _area(c) < MIN_REGION_FRAC * page_area:
            continue
        if max(c.width / c.height, c.height / c.width) > MAX_ASPECT:
            continue          # long bars and rules: decoration, not a picture
        inside = [(cv, n) for r, cv, n in paths if c.contains(r)]
        items = sum(n for _, n in inside)
        curved = any(cv for cv, _ in inside)
        textcov = _text_coverage(c, texts)
        if not curved and textcov >= TEXT_IN_BOX_FRAC:
            if tables is None:
                tables = table_rects(page)   # slow-ish, so only when needed
            if any(_area(c & t) / _area(c) > TABLE_OVERLAP for t in tables):
                continue      # real table: text search covers it
        vector.append(c)
    return _merge(raster, 2), _merge(vector, 2)


def text_rects(page):
    return [pymupdf.Rect(b[:4]) for b in page.get_text("blocks") if b[4].strip()]


def tile_rects(pr):
    """3x3 grid of half-page tiles with 50% overlap (9 tiles).
    Its 4 corner tiles ARE the 2x2 grid, so a separate 2x2 pass would only
    produce duplicates."""
    w, h = pr.width, pr.height
    tiles = []
    for r in range(3):
        for c in range(3):
            x, y = pr.x0 + c * w / 4, pr.y0 + r * h / 4
            tiles.append(pymupdf.Rect(x, y, x + w / 2, y + h / 2))
    return tiles


def plan_page(page, ocr_boxes=None):
    """Returns (mode, [rects to embed besides the whole page], info).

    ocr_boxes: text boxes from OCR for pages without a text layer (scans).
    When given, text-only tiles on scans are skipped too.
    """
    pr = page.rect
    page_area = _area(pr)
    has_text = len(page.get_text().strip()) >= MIN_TEXT_CHARS
    raster, vector = visual_regions(page)
    big = [r for r in raster if _area(r) >= BIG_REGION_FRAC * page_area]
    small = _merge([r for r in raster if r not in big] + vector, 2)
    info = {"regions": len(small) + len(big), "big_raster": len(big), "has_text": has_text}

    if not has_text or big:
        texts = text_rects(page) if has_text else [pymupdf.Rect(b) for b in (ocr_boxes or [])]
        keep = []
        for t in tile_rects(pr):
            if any(t.intersects(r) for r in small):
                keep.append(t)        # contains a real picture / diagram
            elif texts and _text_coverage(t, texts) >= TEXT_TILE_FRAC:
                continue              # mostly text: text search / OCR covers it
            elif has_text and not big:
                continue
            else:
                keep.append(t)        # unknown content on a scan / background image
        return "tiles", keep, info

    crops = []
    for r in small:
        if _area(r) > CROP_MAX_FRAC * page_area:
            continue                  # the whole-page embedding already covers it
        px, py = r.width * PAD_FRAC + 4, r.height * PAD_FRAC + 4
        crops.append((r + (-px, -py, px, py)) & pr)
    return "crops", crops, info


def is_blank(img, min_std=6):
    """True for near-empty tiles (margins, white halves). img = PIL image."""
    from PIL import ImageStat
    return max(ImageStat.Stat(img.convert("L").resize((64, 64))).stddev) < min_std
