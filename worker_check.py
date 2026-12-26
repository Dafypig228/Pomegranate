"""
Read-only check of the model workers (pom/worker.py). Changes nothing in the index.
  1. starts both workers with a short idle time (30 s), asks one question of each
  2. prints the memory of this process and of each worker
  3. waits until both have quit by themselves, and checks their memory is gone
  4. asks again: the workers start again and give the same answer as before
    python worker_check.py
"""
import os
import sys
import time

os.environ["POM_WORKER_IDLE"] = "30"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import psutil

from pom.worker import EmbedProxy, RerankProxy, Worker

Q = "rules for the robot battle at the STEM olympiad"
DOCS = ["The battle of robots rules", "a cake recipe"]
gb = lambda pid: round(psutil.Process(pid).memory_info().private / 2**30, 2)   # noqa: E731

cpu, gpu = Worker("cpu"), Worker("gpu")
t = time.time()
v1 = EmbedProxy(cpu)([Q])
print(f"cpu worker: first answer in {time.time() - t:.1f} s")
t = time.time()
ok = gpu.call("load", "rr") == [True]
s1 = RerankProxy(gpu)(Q, DOCS) if ok else None
print(f"gpu worker: reranker {'on the card' if ok else 'NOT available'}, first answer in {time.time() - t:.1f} s, scores {s1}")
print(f"memory: this process {gb(os.getpid())} GB, cpu worker {gb(cpu.pid())} GB, gpu worker {gb(gpu.pid())} GB")

t = time.time()
while (cpu.alive() or gpu.alive()) and time.time() - t < 90:
    time.sleep(2)
print(f"after {time.time() - t:.0f} s idle: cpu worker {'still running' if cpu.alive() else 'quit'}, "
      f"gpu worker {'still running' if gpu.alive() else 'quit'}")

t = time.time()
v2 = EmbedProxy(cpu)([Q])
s2 = RerankProxy(gpu)(Q, DOCS) if ok else None
print(f"started again in {time.time() - t:.1f} s; same vector: {bool(np.allclose(v1, v2, atol=1e-6))}, "
      f"same scores: {s1 == s2}")
cpu.stop()
gpu.stop()
