"""
Read-only: why does a search miss a file? Prints where that file stands in each list.
    python q_probe.py "schedule of practice exams for next school year" Карта_пробных
    python q_probe.py --test "..." part_of_name
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np

from pom import search as S
from pom import vectors
from pom.db import connect
from pom.embed import Embedder
from pom.private import mask

args = [a for a in sys.argv[1:] if not a.startswith("--")]
q, part = args[0], args[1]
con = connect()
fids = [r[0] for r in con.execute("SELECT id FROM files WHERE path LIKE ?", (f"%{part}%",))]   # exact case for non-Latin
if not fids:
    sys.exit(f"no file with {part!r} in its path")
fid = fids[0]
path = con.execute("SELECT path FROM files WHERE id=?", (fid,)).fetchone()[0]
print(f"file {fid}: {mask(path)}")

emb = Embedder(device="cpu")
vindex = vectors.Index()
qv = emb([q])[0]

# 1. its pieces: how close each is to the question
cids = [r[0] for r in con.execute("SELECT id FROM chunks WHERE file_id=? ORDER BY page, ord", (fid,))]
print(f"pieces: {len(cids)}")
ids, scores = vindex.top(qv, k=1500)
pos = {int(c): (i + 1, float(s)) for i, (c, s) in enumerate(zip(ids, scores))}
for c in cids[:8]:
    txt = con.execute("SELECT text FROM chunks_fts WHERE rowid=?", (c,)).fetchone()
    r = pos.get(c)
    print(f"  piece {c}: {'rank %d of 1500, cosine %.3f' % r if r else 'not in top 1500'}"
          f"  | {' '.join((txt[0] if txt else '').split())[:110]}")
print(f"best piece over all: cosine {float(scores[0]):.3f}; floor for the pool {S.POOL_MEANING_MIN}, "
      f"for meaning hits {S.MEANING_MIN}")

# 2. the file name alone, as text
name = os.path.splitext(os.path.basename(path))[0].replace("_", " ")
nv = emb([name])[0]
print(f"name alone {name!r}: cosine {float(nv @ qv):.3f}")

# 3. each list of the real search
mh = S.meaning_hits(q, con, emb, vindex, pool=True)
print(f"meaning list (pool): {'rank %d' % mh[fid]['rank'] if fid in mh else 'not in it'} of {len(mh)}")
dbg = []
res = S.search(q, limit=10, safe=False, con=con, embedder=emb, vindex=vindex, reranker=None, debug=dbg)
print(f"fused result (no reranker): {next((i + 1 for i, r in enumerate(res) if r.get('_id') == fid), 'not in top 10')}")
for r in res[:5]:
    print(f"   {r.get('found_by')}: {mask(r['path'])[-70:]}")

# 4. the name-meaning list (pom/names.py)
from pom import names as N
nids, nmat = N.load()
if nids is not None:
    sc = nmat.astype(np.float32) @ qv
    order = np.argsort(-sc)
    where = np.where(nids[order] == fid)[0]
    print(f"name-meaning list: {'rank %d, cosine %.3f' % (where[0] + 1, sc[order][where[0]]) if len(where) else 'name not embedded'}"
          f" of {len(nids)}; top 5:")
    for i in order[:5]:
        p = con.execute("SELECT path FROM files WHERE id=?", (int(nids[i]),)).fetchone()[0]
        print(f"   {sc[i]:.3f}  {mask(os.path.basename(p))}")

# 5. what the reranker says about it
if "--rerank" in sys.argv:
    from pom.rerank import Reranker
    rr = Reranker()
    cid = cids[0] if cids else None
    doc = S._doc_text(con, fid, cid, path)
    print(f"reranker on it: {rr(q, [doc])[0]:.3f}  (reads: {' '.join(doc.split())[:160]})")
    res = S.search(q, limit=10, safe=False, con=con, embedder=emb, vindex=vindex, reranker=rr)
    print(f"with the reranker: {next((i + 1 for i, r in enumerate(res) if r.get('_id') == fid), 'not in top 10')}")
