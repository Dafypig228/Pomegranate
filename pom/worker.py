"""The search models run in separate worker processes, so the server itself stays small.

Why (measured with mem_profile.py, 26 Dec 2026): inside one process, the reranker's CUDA setup keeps
about 5 GB of memory reserved even though only 1.2 GB is really used, and Python cannot give it back
without ending the process. So:
  - "cpu" worker: bge-m3 for questions (bfloat16, ~3 GB) and SigLIP 2 for find_picture (loaded only when asked)
  - "gpu" worker: bge-reranker-v2-m3 on the card
A worker quits by itself after IDLE seconds without a request (default 10 min), and all its memory goes
back to Windows. The next search starts it again (the first search after a pause is ~20 s slower).
It also quits when the server goes away, so no worker is left behind.

The server uses the proxies at the bottom; they look like Embedder / Reranker / Siglip to the search code.
    python -m pom.worker cpu      (started by the server, talks over stdin/stdout)
"""

import os
import pickle
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

IDLE = int(os.environ.get("POM_WORKER_IDLE", "600"))
HOME = Path(__file__).resolve().parent.parent


# ---------- framing: 4-byte length + pickle ----------

def _send(f, obj):
    b = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    f.write(struct.pack("<I", len(b)) + b)
    f.flush()


def _recv(f):
    h = f.read(4)
    if len(h) < 4:
        return None
    n = struct.unpack("<I", h)[0]
    b = f.read(n)
    return pickle.loads(b) if len(b) == n else None


# ---------- worker side ----------

def _serve(role):
    # the real stdout is only for answers; anything a library prints goes to stderr (the log file)
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    inp = sys.stdin.buffer
    sys.path.insert(0, str(HOME))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    models = {}
    last = [time.time()]

    def watchdog():
        while True:
            time.sleep(5)
            if time.time() - last[0] > IDLE:
                print(f"{role} worker: idle {IDLE} s, quitting", flush=True)
                os._exit(0)
    threading.Thread(target=watchdog, daemon=True).start()

    def get(name):
        if name not in models:
            t = time.time()
            if name == "emb":
                from pom.embed import Embedder
                models[name] = Embedder(device="cpu")
            elif name == "sig":
                from pom.visual import Siglip
                models[name] = Siglip(device="cpu")
            elif name == "rr":
                import torch
                if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 2700 * 2**20:
                    models[name] = None                  # no card or no room: search goes on without it
                else:
                    from pom.rerank import Reranker
                    models[name] = Reranker(device="cuda")
                    models[name]("warm up", ["warm up text"])
            print(f"{role} worker: loaded {name} in {time.time() - t:.1f} s", flush=True)
        return models[name]

    while True:
        req = _recv(inp)
        if req is None:                                   # server closed the pipe: it is gone
            os._exit(0)
        last[0] = time.time()
        op, args = req[0], req[1:]
        try:
            if op == "load":
                res = [get(n) is not None for n in args]
            elif op == "embed":
                res = get("emb")(args[0])
            elif op == "sig_texts":
                res = get("sig").texts(args[0])
            elif op == "rerank":
                rr = get("rr")
                res = None if rr is None else (rr(args[0], args[1], batch=args[2]), rr.last_time)
            else:
                raise ValueError(f"unknown request {op}")
            _send(out, ("ok", res))
        except Exception as e:                            # noqa: BLE001 - the error goes back to the server
            _send(out, ("err", f"{type(e).__name__}: {e}"))
        last[0] = time.time()


# ---------- server side ----------

class Worker:
    """One worker process, started when first needed and again after it quit for being idle."""

    def __init__(self, role):
        self.role = role
        self.p = None
        self.lock = threading.Lock()

    def alive(self):
        return self.p is not None and self.p.poll() is None

    def _start(self):
        log = open(HOME / "data" / f"worker_{self.role}.log", "ab")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        self.p = subprocess.Popen([sys.executable, "-m", "pom.worker", self.role], cwd=str(HOME),
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                  creationflags=flags, env=env)
        log.close()

    def call(self, *req):
        with self.lock:
            for attempt in (1, 2):                        # a worker may quit for idleness just as we ask
                if not self.alive():
                    self._start()
                try:
                    _send(self.p.stdin, req)
                    ans = _recv(self.p.stdout)
                except (BrokenPipeError, OSError):
                    ans = None
                if ans is not None:
                    break
                self.stop_locked()
                if attempt == 2:
                    raise RuntimeError(f"{self.role} worker stopped while answering {req[0]}")
        if ans[0] == "err":
            raise RuntimeError(ans[1])
        return ans[1]

    def stop_locked(self):
        if self.p is not None:
            try:
                self.p.kill()
                self.p.wait(10)
            except Exception:                             # noqa: BLE001
                pass
        self.p = None

    def stop(self):
        with self.lock:
            self.stop_locked()

    def pid(self):
        return self.p.pid if self.alive() else None


class EmbedProxy:
    def __init__(self, worker):
        self.w = worker

    def __call__(self, texts):
        return self.w.call("embed", list(texts))


class SiglipProxy:
    def __init__(self, worker):
        self.w = worker

    def texts(self, texts):
        return self.w.call("sig_texts", list(texts))


class RerankProxy:
    device = "cuda (worker)"

    def __init__(self, worker):
        self.w = worker
        self.last_time = 0.0

    def __call__(self, query, docs, batch=16):
        res = self.w.call("rerank", query, list(docs), batch)
        if res is None:
            raise RuntimeError("reranker not available")
        scores, self.last_time = res
        return scores


if __name__ == "__main__":
    _serve(sys.argv[1])
