"""
Pomegranate - SigLIP 2 speed test on this laptop.

Measures:
  1. GPU-only speed: images/second SigLIP 2 can embed
  2. End-to-end speed: resize/normalize on CPU + GPU
  3. (optional) PDF page cost: render a page at 150 dpi, cut 14 tiles, embed
Then estimates total time for the PDF pages the scanner said need tiles.

Models are downloaded to D:\\Pomegranate\\models (C: is almost full).

Setup (once):
    pip install torch --index-url https://download.pytorch.org/whl/cu126
    pip install transformers pillow pymupdf

Run:
    python speed_test.py                      # synthetic images only
    python speed_test.py "D:\\some\\file.pdf"   # also time real PDF pages
"""

import os
import sys
import time
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(HERE / "models"))   # keep downloads off C:
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

MODEL = "google/siglip2-base-patch16-224"
BATCH = 32
N_IMAGES = 512
TILES_PER_PAGE = 10   # whole page + 3x3 overlapping (its corners are the 2x2 grid)


def make_tiles(img):
    """whole page + 3x3 grid of half-size tiles with 50% overlap."""
    w, h = img.size
    tiles = [img]
    tw, th = w // 2, h // 2
    for r in range(3):
        for c in range(3):
            x, y = c * w // 4, r * h // 4
            tiles.append(img.crop((x, y, x + tw, y + th)))
    return tiles


def embed(model, processor, images, device):
    inputs = processor(images=images, return_tensors="pt")
    pv = inputs["pixel_values"].to(device, dtype=model.dtype)
    with torch.no_grad():
        feats = model.get_image_features(pixel_values=pv)
    if device == "cuda":
        torch.cuda.synchronize()
    return feats


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch {torch.__version__} | device: {device}", end="")
    if device == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f" | {p.name}, {p.total_memory / 1024**3:.1f} GB VRAM")
    else:
        print("\n!! CUDA not available: this measures CPU speed. Check that the CUDA build of torch is installed.")

    print(f"Loading {MODEL} (first run downloads ~1.5 GB to {os.environ['HF_HOME']}) ...")
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL)
    # fp32 on purpose: gpu_check.py measured fp16 at 9.7 img/s vs fp32 at 43 img/s on this GTX 1650
    model = model.to(device).eval()

    # synthetic photos, 1024x768 like a typical screenshot/photo
    imgs = [Image.effect_noise((1024, 768), 64).convert("RGB") for _ in range(N_IMAGES)]

    embed(model, processor, imgs[:BATCH], device)   # warm-up

    # GPU only: preprocess once, time just the model
    pv = processor(images=imgs[:BATCH], return_tensors="pt")["pixel_values"].to(device, dtype=model.dtype)
    t0 = time.time()
    runs = N_IMAGES // BATCH
    with torch.no_grad():
        for _ in range(runs):
            model.get_image_features(pixel_values=pv)
    if device == "cuda":
        torch.cuda.synchronize()
    gpu_speed = runs * BATCH / (time.time() - t0)

    # end to end
    t0 = time.time()
    for i in range(0, N_IMAGES, BATCH):
        embed(model, processor, imgs[i:i + BATCH], device)
    e2e_speed = N_IMAGES / (time.time() - t0)

    print(f"\nGPU only:    {gpu_speed:7.1f} images/s")
    print(f"End to end:  {e2e_speed:7.1f} images/s  (includes CPU resizing)")
    if device == "cuda":
        print(f"Peak VRAM:   {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")

    page_s = None
    if len(sys.argv) > 1:
        import pymupdf
        path = sys.argv[1]
        doc = pymupdf.open(path)
        n = min(20, doc.page_count)
        t_render = t_embed = 0.0
        for i in range(n):
            t0 = time.time()
            pix = doc[i].get_pixmap(dpi=150)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            tiles = make_tiles(img)
            t1 = time.time()
            embed(model, processor, tiles, device)
            t2 = time.time()
            t_render += t1 - t0
            t_embed += t2 - t1
        page_s = (t_render + t_embed) / n
        print(f"\nPDF test on {n} pages of {Path(path).name}:")
        print(f"  render + tiles: {t_render / n * 1000:6.0f} ms/page")
        print(f"  embed 10 tiles: {t_embed / n * 1000:6.0f} ms/page")
        print(f"  total:          {page_s * 1000:6.0f} ms/page")

    data_file = HERE / "reports" / "scan_data.json"
    if data_file.exists():
        pdf = json.loads(data_file.read_text(encoding="utf-8"))["pdf"]
        need = pdf.get("need_tiles")
        allp = pdf.get("pages")
        if need is not None:
            per_page = page_s if page_s else TILES_PER_PAGE / e2e_speed
            how = "measured on your PDF" if page_s else "from synthetic speed, render time not included"
            print(f"\nEstimate ({how}):")
            print(f"  pages that need tiles: {need:,} -> {need * per_page / 3600:.1f} h")
            print(f"  (all {allp:,} pages would be {allp * per_page / 3600:.1f} h)")


if __name__ == "__main__":
    main()
