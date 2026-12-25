"""
Pomegranate - GPU check 2: can the GTX 1650 go faster?

Spec sheet for GTX 1650 Mobile (TU117): FP32 ~3.1 TFLOPS, FP16 ~6.2 TFLOPS (2:1).
Your clocks run at 1770 MHz, so the real peak is ~3.6 (fp32) and ~7.2 (fp16).
gpu_check.py measured 1.84 (fp32) and 0.34 (fp16).

Likely reason for slow fp16: PyTorch does fp16 matmuls with fp32 accumulation,
which on GTX 16xx (no tensor cores) falls onto a slow path. PyTorch has a flag
for pure fp16 accumulation: torch.backends.cuda.matmul.allow_fp16_accumulation.

This script tests:
  1. matmul speed at several sizes, fp32 / fp16 / fp16 with fp16 accumulation
  2. SigLIP 2 vision model speed in those modes and with two attention backends
  3. accuracy: how close fp16 embeddings are to fp32 ones (cosine similarity,
     1.000 = identical; NaN = broken)

Run plugged in:  python gpu_check2.py
"""

import os
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / "models"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
import torch.nn.functional as F

MODEL = "google/siglip2-base-patch16-224"
HAS_FP16_ACC = hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation")


def set_fp16_acc(on):
    if HAS_FP16_ACC:
        torch.backends.cuda.matmul.allow_fp16_accumulation = on


def timed(fn, iters):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(max(3, iters // 4)):   # warm-up, lets clocks settle
        fn()
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 1000


def matmul(dtype, n, fp16_acc=False):
    set_fp16_acc(fp16_acc)
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    b = torch.randn(n, n, device="cuda", dtype=dtype)
    iters = {2048: 100, 4096: 30, 8192: 5}[n]
    t = timed(lambda: a @ b, iters)
    set_fp16_acc(False)
    return 2 * n ** 3 * iters / t / 1e12


def load_vision(attn):
    from transformers import AutoModel
    m = AutoModel.from_pretrained(MODEL, attn_implementation=attn)
    return m.vision_model.cuda().eval()


def run_vision(model, pv):
    with torch.no_grad():
        out = model(pixel_values=pv)
    return out.pooler_output


def main():
    print(f"torch {torch.__version__} | fp16-accumulation flag available: {HAS_FP16_ACC}")
    print(f"GPU: {torch.cuda.get_device_name(0)}\n")

    print("1. matmul TFLOPS")
    print("   size   fp32   fp16   fp16+fp16acc")
    for n in (2048, 4096, 8192):
        r32 = matmul(torch.float32, n)
        r16 = matmul(torch.float16, n)
        r16a = matmul(torch.float16, n, True) if HAS_FP16_ACC else float("nan")
        print(f"   {n:5}  {r32:5.2f}  {r16:5.2f}  {r16a:5.2f}")

    torch.manual_seed(0)
    batch = 32
    pv32 = torch.randn(batch, 3, 224, 224, device="cuda")
    pv16 = pv32.half()

    print("\n2-3. SigLIP 2 vision model, images/s and accuracy vs fp32")
    print("   attention  mode            img/s   cos-sim min / mean")
    for attn in ("sdpa", "eager"):
        try:
            model = load_vision(attn)
        except Exception as e:
            print(f"   {attn}: could not load ({e})")
            continue
        ref = run_vision(model, pv32).float()
        modes = [("fp32", torch.float32, False), ("fp16", torch.float16, False)]
        if HAS_FP16_ACC:
            modes.append(("fp16+fp16acc", torch.float16, True))
        for name, dtype, acc in modes:
            try:
                model = model.to(dtype)
                pv = pv32 if dtype == torch.float32 else pv16
                set_fp16_acc(acc)
                t = timed(lambda: run_vision(model, pv), 8)
                out = run_vision(model, pv).float()
                set_fp16_acc(False)
                cos = F.cosine_similarity(out, ref, dim=-1)
                print(f"   {attn:9}  {name:14}  {8 * batch / t:6.1f}   {cos.min().item():.4f} / {cos.mean().item():.4f}")
            except Exception as e:
                set_fp16_acc(False)
                print(f"   {attn:9}  {name:14}  failed ({type(e).__name__}: {e})")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
