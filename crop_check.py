"""
Pomegranate - check crop_plan.py on YOUR PDFs.

Picks random pages from PDFs under the given folders, draws red boxes where
crops would be taken (blue = tile mode), and saves contact sheets of 6 pages
each to reports/crop_check/. Also prints how many embeddings the crop plan
needs vs. blind 9 tiles + page.

Look through the sheets: every picture / diagram / chart should have a red
box. Tables and plain text should not.

Run (needs crop_plan.py in the same folder):
    python crop_check.py "C:\\Загрузки" "D:\\Загрузки"
"""

import random
import sys
import time
from pathlib import Path

import pymupdf
from PIL import Image

from crop_plan import plan_page

pymupdf.TOOLS.mupdf_display_errors(False)
pymupdf.TOOLS.mupdf_display_warnings(False)

N_PAGES = 60
SEED = 1
OUT = Path(__file__).resolve().parent / "reports" / "crop_check"


def main():
    folders = sys.argv[1:] or [r"C:\Загрузки", r"D:\Загрузки"]
    pdfs = [p for f in folders for p in Path(f).rglob("*.pdf")]
    print(f"{len(pdfs)} PDFs found")
    random.seed(SEED)
    random.shuffle(pdfs)

    OUT.mkdir(parents=True, exist_ok=True)
    picked, stats = [], {"pages": 0, "crops": 0, "tiles": 0, "embeds": 0, "seconds": 0.0}
    for path in pdfs:
        if len(picked) >= N_PAGES:
            break
        try:
            doc = pymupdf.open(path)
            if doc.page_count == 0:
                continue
            n = random.randrange(doc.page_count)
            page = doc[n]
            t0 = time.time()
            mode, rects, _ = plan_page(page)
            stats["seconds"] += time.time() - t0
        except Exception as e:
            print(f"skip {path.name}: {type(e).__name__}")
            continue
        stats["pages"] += 1
        stats[mode] += 1
        stats["embeds"] += 1 + len(rects)
        color = (1, 0, 0) if mode == "crops" else (0, 0, 1)
        for r in rects:
            page.draw_rect(r, color=color, width=2.5)
        pix = page.get_pixmap(dpi=50)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        picked.append((img, f"{path.name[:40]} p{n + 1}"))

    for i in range(0, len(picked), 6):
        group = picked[i:i + 6]
        w = max(im.width for im, _ in group)
        h = max(im.height for im, _ in group)
        sheet = Image.new("RGB", (w * 3, h * 2), "white")
        for k, (im, _) in enumerate(group):
            sheet.paste(im, ((k % 3) * w, (k // 3) * h))
        sheet.save(OUT / f"sheet_{i // 6 + 1:02}.png")
        with open(OUT / f"sheet_{i // 6 + 1:02}.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(name for _, name in group))

    p = stats["pages"] or 1
    print(f"\nPages checked: {stats['pages']}  (crops mode {stats['crops']}, tiles mode {stats['tiles']})")
    print(f"Embeddings: {stats['embeds']}  vs blind tiling {stats['pages'] * 10}  "
          f"-> {stats['embeds'] / (stats['pages'] * 10) * 100:.0f}% of the work")
    print(f"Planning time: {stats['seconds'] / p * 1000:.0f} ms/page (CPU)")
    print(f"Sheets saved in {OUT}")


if __name__ == "__main__":
    main()
