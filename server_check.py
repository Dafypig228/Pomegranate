"""
Read-only: calls the MCP server's own tool functions (search, find_picture, timeline) the way Claude
would, without starting a second server, and prints memory. Use --test for the test folder.
    python server_check.py --test
    python server_check.py --test --idle    workers quit after 30 s; then checks the next search starts them again
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if "--idle" in sys.argv:
    os.environ["POM_WORKER_IDLE"] = "30"
import psutil

import mcp_server as S

gb = lambda pid: round(psutil.Process(pid).memory_info().private / 2**30, 2) if pid else 0   # noqa: E731
QS = ["rules for the robot battle at the STEM olympiad", "unity script that tears storm clouds into pieces",
      "skiing video in the mountains"]

for q in QS:
    t = time.time()
    res = S.search(q, limit=3)
    top = [(r.get("name") or r.get("path", ""))[-60:] for r in res]
    conf = [r.get("confidence") for r in res]
    print(f"search {q!r}: {time.time() - t:.1f} s -> {list(zip(top, conf))}")

t = time.time()
try:
    pics = S.find_picture("photo of a robot on a table", limit=3)
    print(f"find_picture: {time.time() - t:.1f} s -> {len(pics)} results"
          + (f", first: {pics[0].get('error') or str(pics[0].get('path', ''))[-50:]}" if pics else ""))
except Exception as e:                      # noqa: BLE001
    print(f"find_picture: error {e}")

t = time.time()
tl = S.timeline(around="WRO rules", direction="after", only="downloads")
print(f"timeline: {time.time() - t:.1f} s -> keys {list(tl)[:5]}")

print(f"memory: server {gb(os.getpid())} GB, cpu worker {gb(S._cpu.pid())} GB, gpu worker {gb(S._gpu.pid())} GB")
if "--idle" in sys.argv:
    t = time.time()
    while (S._cpu.alive() or S._gpu.alive()) and time.time() - t < 120:
        time.sleep(2)
    print(f"after {time.time() - t:.0f} s without searches: cpu worker {'running' if S._cpu.alive() else 'quit'}, "
          f"gpu worker {'running' if S._gpu.alive() else 'quit'}; server {gb(os.getpid())} GB")
    t = time.time()
    res = S.search(QS[0], limit=3)
    print(f"next search (both workers start again): {time.time() - t:.1f} s -> "
          f"{[(r.get('name') or r.get('path', ''))[-50:] for r in res][:1]} {res[0].get('confidence') if res else ''}")
S._cpu.stop()
S._gpu.stop()
