"""
Pomegranate - can Qwen3-VL-2B run on this laptop, how fast, and are its descriptions useful?

    python vlm_test.py            # 20 pictures + 3 video collages from your drives
    python vlm_test.py --n 5      # fewer pictures

One-time setup it does by itself:
  * llama.cpp (official Windows CUDA build from github.com/ggml-org/llama.cpp) -> tools\\llama\\
  * Qwen3-VL-2B-Instruct GGUF, Q4_K_M + vision part (huggingface.co/Qwen) -> models\\qwen3vl\\
Results: reports\\vlm_test\\results.md (+ the exact pictures it saw, so they can be checked).
Private files (ID scans, receipts) are never picked.
"""

import base64
import io
import json
import os
import random
import sqlite3
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE / "tools" / "llama"
MODELS = HERE / "models" / "qwen3vl"   # one folder for both sizes (file names differ)
OUT = HERE / "reports" / "vlm_test"
def arg(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


SIZE = arg("--model", "2b").upper()                  # 2B or 4B
REPO = f"Qwen/Qwen3-VL-{SIZE}-Instruct-GGUF"
GRID = arg("--grid", 3)                              # video collage: 3 = 3x3 frames, 2 = 2x2 bigger frames
TAG = f"{SIZE.lower()}_g{GRID}"
PORT = 8089
MAX_SIDE = 768

PROMPT_IMG = ("Describe this image for a personal file search index. In 2-3 sentences say what kind of "
              "image it is (photo, screenshot of an app/game/website, 3D render, diagram, scanned document...), "
              "what it shows, the setting and the mood. Count people but do not guess names. Quote any big "
              "visible text. Then a line 'Keywords:' with 10 short keywords.")
PROMPT_VID = ("These are frames from one video, in time order (left to right, top to bottom). In 2-3 "
              "sentences say what kind of video it is (game recording, phone video, screen recording...) and "
              "what happens over time. Quote any big visible text (scores, titles, chat). Then a line "
              "'Keywords:' with 10 short keywords.")


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ setup

def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "pomegranate"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def download(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "pomegranate"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)


def ensure_llama():
    found = list(TOOLS.rglob("llama-server.exe")) if TOOLS.exists() else []
    if found:
        return found[0]
    TOOLS.mkdir(parents=True, exist_ok=True)
    rels = get_json("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=40")
    rel, main, cudart = None, [], []
    for r in rels:                                   # newest release that has a Windows CUDA build
        assets = {a["name"]: a["browser_download_url"] for a in r.get("assets", [])}
        win = [n for n in assets if "win" in n and "cuda" in n and "x64" in n and n.endswith(".zip")]
        main = sorted([n for n in win if not n.startswith("cudart")], key=lambda n: "cuda-12" not in n)
        if main:
            ver = "cuda-12" if "cuda-12" in main[0] else "cuda-13" if "cuda-13" in main[0] else "cuda"
            cudart = [n for n in win if n.startswith("cudart") and ver in n]
            rel = r
            break
    if not rel:
        sys.exit("no llama.cpp release with a Windows CUDA build: " + ", ".join(r["tag_name"] for r in rels[:10]))
    for name in main[:1] + cudart[:1]:
        log(f"downloading {name} (llama.cpp {rel['tag_name']}) ...")
        z = TOOLS / name
        download(assets[name], z)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(TOOLS)
        z.unlink()
    found = list(TOOLS.rglob("llama-server.exe"))
    if not found:
        sys.exit("llama-server.exe not found after unpacking")
    return found[0]


def ensure_model():
    from huggingface_hub import hf_hub_download, list_repo_files
    files = list_repo_files(REPO)
    llm = [f for f in files if f.lower().endswith("q4_k_m.gguf") and "mmproj" not in f.lower()]
    pref = "q8" if SIZE == "4B" else "f16"
    proj = [f for f in files if "mmproj" in f.lower() and pref in f.lower()] or \
           [f for f in files if "mmproj" in f.lower()]
    if not llm or not proj:
        sys.exit(f"model files not found in {REPO}: {files}")
    MODELS.mkdir(parents=True, exist_ok=True)
    paths = []
    for f in (llm[0], proj[0]):
        log(f"model file {f} ...")
        paths.append(Path(hf_hub_download(REPO, f, local_dir=MODELS)))
    return paths


# ------------------------------------------------------------------ sample

def pick(n_img, n_vid, seed=7):
    sys.path.insert(0, str(HERE))
    from pom.config import DB_PATH
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT path, ext, size FROM files WHERE level='full' AND status!='missing' AND cloud_only=0 "
        "AND private_type IS NULL").fetchall()
    rnd = random.Random(seed)
    skip = (".thumbnails", "_files\\", "\\appdata\\", "\\.cache", "\\packages\\", "\\library\\")
    imgs = [r for r in rows if (r[1] or "").lower() in (".jpg", ".jpeg", ".png", ".webp", ".heic")
            and r[2] > 60_000 and not any(s in r[0].lower() for s in skip)]
    vids = [r for r in rows if (r[1] or "").lower() in (".mp4", ".mov", ".mkv", ".webm")
            and 1_000_000 < r[2] < 400_000_000 and not any(s in r[0].lower() for s in skip)]
    by_folder = {}
    for r in imgs:
        by_folder.setdefault(os.path.dirname(r[0]).lower(), []).append(r[0])
    folders = list(by_folder)
    rnd.shuffle(folders)
    chosen = []
    while len(chosen) < n_img and folders:                 # one picture per folder, then a second round
        for f in list(folders):
            if len(chosen) >= n_img:
                break
            lst = by_folder[f]
            p = lst.pop(rnd.randrange(len(lst)))
            chosen.append(p)
            if not lst:
                folders.remove(f)
    rnd.shuffle(vids)
    return chosen, [v[0] for v in vids[:n_vid]]


def load_img(path):
    from PIL import Image
    if path.lower().endswith(".heic"):
        import pillow_heif
        pillow_heif.register_heif_opener()
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        return im


def collage(path):
    import cv2
    from PIL import Image
    k = GRID * GRID
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if n < k:
        return None
    frames = []
    for i in range(k):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * n / k))
        ok, fr = cap.read()
        if ok:
            frames.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
    cap.release()
    if len(frames) < k:
        return None
    w = 960 // GRID
    h = int(w * frames[0].height / frames[0].width)
    sheet = Image.new("RGB", (w * GRID, h * GRID))
    for i, f in enumerate(frames):
        sheet.paste(f.resize((w, h)), ((i % GRID) * w, (i // GRID) * h))
    return sheet


# ------------------------------------------------------------------ run

def ask(img, prompt):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    body = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}},
        {"type": "text", "text": prompt}]}],
        "max_tokens": 220, "temperature": 0.2, "repeat_penalty": 1.15}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        res = json.load(r)
    return res["choices"][0]["message"]["content"].strip(), time.time() - t, res.get("usage", {})


def vram():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip()
    except Exception:
        return "?"


def main():
    n_img, n_vid = arg("--n", 20), arg("--vids", 3)
    exe = ensure_llama()
    llm, proj = ensure_model()
    imgs, vids = pick(n_img, n_vid)
    log(f"sample: {len(imgs)} pictures, {len(vids)} videos")

    OUT.mkdir(parents=True, exist_ok=True)
    srv_log = open(OUT / "llama_server.log", "w", encoding="utf-8")
    srv = subprocess.Popen([str(exe), "-m", str(llm), "--mmproj", str(proj), "-ngl", str(arg("--ngl", 99)), "-c", "4096",
                            "--host", "127.0.0.1", "--port", str(PORT), "--jinja"],
                           stdout=srv_log, stderr=subprocess.STDOUT, cwd=exe.parent,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        t0 = time.time()
        while True:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            if srv.poll() is not None or time.time() - t0 > 300:
                sys.exit("llama-server did not start: see reports\\vlm_test\\llama_server.log")
            time.sleep(2)
        log(f"server up in {time.time() - t0:.0f} s | VRAM {vram()}")

        lines, times = [f"# Qwen3-VL-{SIZE} test, video grid {GRID}x{GRID}\n"], []
        items = [("img", p) for p in imgs] + [("vid", p) for p in vids]
        for k, (kind, p) in enumerate(items, 1):
            try:
                im = load_img(p) if kind == "img" else collage(p)
                if im is None:
                    log(f"  skip (unreadable): {p}")
                    continue
                name = f"{TAG}_{k:02}_{kind}.jpg"
                im.save(OUT / name, quality=85)
                text, dt, use = ask(im, PROMPT_IMG if kind == "img" else PROMPT_VID)
                times.append((kind, dt))
                log(f"  {k:2}/{len(items)} {kind} {dt:5.1f} s  {p[-70:]}")
                lines += [f"## {name}  ({dt:.1f} s, {use.get('prompt_tokens', '?')} in / "
                          f"{use.get('completion_tokens', '?')} out tokens)", f"`{p}`", "", text, ""]
            except Exception as e:
                log(f"  error on {p}: {type(e).__name__}: {e}")
        (OUT / f"results_{TAG}.md").write_text("\n".join(lines), encoding="utf-8")
        for kind in ("img", "vid"):
            ts = [t for k, t in times if k == kind]
            if ts:
                log(f"{kind}: {len(ts)} done, average {sum(ts) / len(ts):.1f} s, slowest {max(ts):.1f} s")
        log(f"VRAM while loaded: {vram()}")
        log(f"results: {OUT / f'results_{TAG}.md'}")
    finally:
        srv.terminate()


if __name__ == "__main__":
    main()
