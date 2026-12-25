"""
Pomegranate - why is SigLIP 2 slow? (9.7 images/s on a GTX 1650 is ~10x too low)

Checks, in order:
  1. Is the laptop plugged in? (on battery the GPU runs at low clocks)
  2. Raw GPU speed: big matrix multiply in fp32 and fp16 (TFLOPS)
  3. GPU clocks / power state / temperature while it is busy (nvidia-smi)
  4. SigLIP 2 speed in fp32 vs fp16, batch 8 vs 32

Run:  python gpu_check.py
"""

import os
import subprocess
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / "models"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch

MODEL = "google/siglip2-base-patch16-224"


def plugged_in():
    try:
        import psutil
        b = psutil.sensors_battery()
        return None if b is None else (b.power_plugged, b.percent)
    except Exception:
        return None


def matmul_tflops(dtype, n=4096, iters=20):
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    b = torch.randn(n, n, device="cuda", dtype=dtype)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize()
    return 2 * n ** 3 * iters / (time.time() - t0) / 1e12


def nvidia_smi():
    q = "name,pstate,clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu,utilization.gpu"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return out
    except Exception as e:
        return f"nvidia-smi failed: {e}"


def smi_while_busy():
    """Read nvidia-smi while the GPU is under load."""
    stop = [False]

    def load():
        a = torch.randn(4096, 4096, device="cuda")
        while not stop[0]:
            a @ a
        torch.cuda.synchronize()

    t = threading.Thread(target=load)
    t.start()
    time.sleep(3)
    out = nvidia_smi()
    stop[0] = True
    t.join()
    return out


def siglip_speed(dtype, batch, n=256):
    from transformers import AutoModel
    model = AutoModel.from_pretrained(MODEL).vision_model.to("cuda", dtype=dtype).eval()
    pv = torch.randn(batch, 3, 224, 224, device="cuda", dtype=dtype)
    with torch.no_grad():
        for _ in range(2):
            model(pixel_values=pv)
        torch.cuda.synchronize()
        t0 = time.time()
        runs = max(1, n // batch)
        for _ in range(runs):
            model(pixel_values=pv)
        torch.cuda.synchronize()
    speed = runs * batch / (time.time() - t0)
    del model
    torch.cuda.empty_cache()
    return speed


def main():
    print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        return
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name}, compute capability {p.major}.{p.minor}, {p.total_memory / 1024**3:.1f} GB")
    print(f"Arch list in this torch build: {torch.cuda.get_arch_list()}")

    pi = plugged_in()
    print(f"\n1. Plugged in: {pi[0] if pi else 'unknown'}" + (f" (battery {pi[1]:.0f}%)" if pi else ""))

    print("\n2. Raw GPU speed (expected for GTX 1650 laptop: fp32 ~2.5-3, fp16 ~5-6 TFLOPS)")
    print(f"   fp32: {matmul_tflops(torch.float32):.2f} TFLOPS")
    print(f"   fp16: {matmul_tflops(torch.float16):.2f} TFLOPS")

    print("\n3. nvidia-smi at idle:")
    print("   " + nvidia_smi().replace("\n", "\n   "))
    print("   nvidia-smi under load:")
    print("   " + smi_while_busy().replace("\n", "\n   "))

    print("\n4. SigLIP 2 vision model only, images/s:")
    for dtype in (torch.float16, torch.float32):
        for batch in (8, 32):
            try:
                s = siglip_speed(dtype, batch)
                print(f"   {str(dtype).split('.')[-1]:8} batch {batch:2}: {s:7.1f}")
            except Exception as e:
                print(f"   {dtype} batch {batch}: failed ({type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
