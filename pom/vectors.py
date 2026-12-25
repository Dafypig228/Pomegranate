"""
Vector store: plain numpy files in data/vectors/ (part_00001.npy + ids_00001.npy).
float16 on disk; ~2 KB per piece. Search = one matrix product, no extra database.
"""

import numpy as np

from . import config as C


def parts(d=None):
    d = d or C.EMBED_DIR
    if not d.exists():
        return []
    return sorted(d.glob("part_*.npy"))


def done_ids(d=None):
    ids = set()
    for p in parts(d):
        ids.update(np.load(p.with_name(p.name.replace("part_", "ids_"))).tolist())
    return ids


def save_part(ids, vecs, d=None):
    d = d or C.EMBED_DIR
    d.mkdir(parents=True, exist_ok=True)
    n = len(parts(d)) + 1
    np.save(d / f"ids_{n:05}.npy", np.asarray(ids, dtype=np.int64))
    np.save(d / f"part_{n:05}.npy", np.asarray(vecs, dtype=np.float16))   # ids first: a part without ids never exists


def clear(d=None):
    d = d or C.EMBED_DIR
    for p in d.glob("*.npy") if d.exists() else []:
        p.unlink()


class Index:
    """All vectors loaded once (keep it alive in the MCP server)."""

    def __init__(self, d=None, dim=1024):
        mats, ids = [], []
        for p in parts(d):
            i = p.with_name(p.name.replace("part_", "ids_"))
            if i.exists():
                mats.append(np.load(p))
                ids.append(np.load(i))
        self.ids = np.concatenate(ids) if ids else np.zeros(0, np.int64)
        self.mat = np.concatenate(mats) if mats else np.zeros((0, dim), np.float16)

    def __len__(self):
        return len(self.ids)

    def top(self, qvec, k=200, block=50000):
        """Chunk ids and scores of the k most similar pieces."""
        if not len(self.ids):
            return [], []
        q = np.asarray(qvec, dtype=np.float32).ravel()
        scores = np.empty(len(self.ids), dtype=np.float32)
        for s in range(0, len(self.ids), block):          # fp16 -> fp32 in blocks: low RAM, fast BLAS
            scores[s:s + block] = self.mat[s:s + block].astype(np.float32) @ q
        k = min(k, len(scores))
        best = np.argpartition(-scores, k - 1)[:k]
        best = best[np.argsort(-scores[best])]
        return self.ids[best].tolist(), scores[best].tolist()
