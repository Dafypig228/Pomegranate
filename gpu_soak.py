"""
Pomegranate - GPU soak test: does the GTX 1650 slow down under long load?

gpu_check2.py showed fp32 matmul at 2.67 TFLOPS on short runs (2048) but
1.59 on long runs (8192). Bigger matrices are normally MORE efficient, so the
GPU is probably dropping its clock when it hits a power or heat limit.

This runs SigLIP 2 (fp32) non-stop for 3 minutes and every 10 s prints:
images/s, GPU clock, power draw, temperature, and the reason NVIDIA gives
for lowering the clock.

Run plugged in, with your usual fan / power mode:  python gpu_soak.py
Then run it again in NitroSense "Turbo" / max fan mode and compare.
"""

import os
import subprocess
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / "models"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
from transformers import AutoModel

MODEL = "google/siglip2-base-patch16-224"
DURATION = 180
REPORT_EVERY = 10

FIELDS_NEW = "clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active"
FIELDS_OLD = "clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active"

# bit meanings of the "reasons" value (NVML clocks event reasons)
REASONS = {
    0x1: "idle", 0x2: "app-clock-setting", 0x4: "POWER-CAP", 0x8: "hw-slowdown",
    0x20: "SW-THERMAL", 0x40: "HW-THERMAL", 0x80: "HW-POWER-BRAKE", 0x100: "display-clock",
}


def smi(fields):
    r = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=10)
    return r.stdout.strip(), r.returncode


def read_gpu():
    out, rc = smi(FIELDS_NEW)
    if rc != 0 or "Field" in out:
        out, rc = smi(FIELDS_OLD)
    parts = [p.strip() for p in out.split(",")]
    if len(parts) < 4:
        return out
    clock, power, temp, reasons = parts[:4]
    try:
        bits = int(reasons, 16)
        names = [n for b, n in REASONS.items() if bits & b] or ["none"]
    except ValueError:
        names = [reasons]
    return f"{clock:>5} MHz  {power:>6} W  {temp:>3} C  limit: {', '.join(names)}"


def main():
    model = AutoModel.from_pretrained(MODEL).vision_model.cuda().eval()
    pv = torch.randn(32, 3, 224, 224, device="cuda")
    done = [0]
    stop = [False]

    def worker():
        with torch.no_grad():
            while not stop[0]:
                model(pixel_values=pv)
                torch.cuda.synchronize()
                done[0] += 32

    t = threading.Thread(target=worker)
    t.start()
    print(f"Running {DURATION} s. Columns: time, img/s, clock, power, temp, why the clock is limited\n")
    start = last_t = time.time()
    last_n = 0
    try:
        while time.time() - start < DURATION:
            time.sleep(REPORT_EVERY)
            now, n = time.time(), done[0]
            speed = (n - last_n) / (now - last_t)
            print(f"{now - start:5.0f}s  {speed:6.1f} img/s  {read_gpu()}", flush=True)
            last_t, last_n = now, n
    finally:
        stop[0] = True
        t.join()


if __name__ == "__main__":
    main()
