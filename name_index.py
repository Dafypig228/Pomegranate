"""
Embed file names for name-meaning search (pom/names.py). Rebuilds the whole small file each time.
    python name_index.py --test          the test folder
    python name_index.py --drives=CD     the real index, only names on these drives (E: is left out for now)
    python name_index.py --dry           only count and show examples, embed nothing
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from pom import config as C
from pom import names as N
from pom.db import connect


def main():
    drives = next((a.split("=")[1].upper() for a in sys.argv if a.startswith("--drives=")), None)
    if not C.TEST and not drives:
        sys.exit("say which drives: --drives=CD (or --test)")
    con = connect()
    rows = [(fid, p) for fid, p in con.execute("SELECT id, path FROM files") if N.wanted(p, drives)]
    texts = [N.name_text(p) for _, p in rows]
    print(f"{len(rows)} names to embed ({'test folder' if C.TEST else 'drives ' + drives})")
    for t in texts[:: max(1, len(texts) // 8)][:8]:
        print("  e.g.", t)
    if "--dry" in sys.argv or not rows:
        return
    from pom.embed import Embedder
    t0 = time.time()
    emb = Embedder()
    vecs = np.concatenate([emb(texts[i:i + 256]) for i in range(0, len(texts), 256)])
    tmp = N.PATH.with_suffix(".tmp.npz")
    np.savez(tmp, ids=np.asarray([f for f, _ in rows], np.int64), vecs=vecs.astype(np.float16))
    os.replace(tmp, N.PATH)
    print(f"done: {len(rows)} names in {time.time() - t0:.0f} s -> {N.PATH.name} "
          f"({N.PATH.stat().st_size / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
