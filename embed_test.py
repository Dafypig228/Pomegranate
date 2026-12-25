"""
Pomegranate step 2b test: which meaning-search model fits this laptop?

For each model it measures, on YOUR text pieces:
  * speed   - pieces per second on the GTX 1650 (fp32)
  * quality - for each line in eval.txt ("query | part of the expected file path"),
              where the expected file lands among ~3000 other pieces
              (rank 1 = perfect). Keyword search is shown as a baseline.

Run (plugged in):   python embed_test.py
First run downloads the models to D:\\Pomegranate\\models (~0.5 + 2.3 + 1.2 GB).
"""

import os
import random
import sqlite3
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(HERE / "models"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from pom.search import search as keyword_search

DB = HERE / "data" / "pomegranate.db"
EVAL = HERE / "eval.txt"
MAX_TOKENS = 512
N_SPEED = 300          # pieces used for the speed test
N_DISTRACT = 3000      # random pieces the expected file must beat
QWEN_TASK = "Given a search query, retrieve the file content that matches it"

MODELS = {
    "e5-small (118M)": dict(name="intfloat/multilingual-e5-small", pool="mean",
                            q="query: ", p="passage: ", batch=32),
    "bge-m3 (568M)": dict(name="BAAI/bge-m3", pool="cls", q="", p="", batch=8),
    "qwen3-emb-0.6B": dict(name="Qwen/Qwen3-Embedding-0.6B", pool="last",
                           q=f"Instruct: {QWEN_TASK}\nQuery: ", p="", batch=4),
}


def load_eval():
    items = []
    for line in EVAL.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "|" in line:
            q, target = (s.strip() for s in line.split("|", 1))
            items.append((q, target.lower()))
    return items


def pieces_for(con, where, args=(), limit=None):
    sql = ("SELECT c.id, f.path, t.text FROM chunks c JOIN files f ON f.id = c.file_id "
           "JOIN chunks_fts t ON t.rowid = c.id WHERE " + where + (f" LIMIT {limit}" if limit else ""))
    return con.execute(sql, args).fetchall()


class Embedder:
    def __init__(self, cfg):
        self.cfg = cfg
        side = "left" if cfg["pool"] == "last" else "right"
        self.tok = AutoTokenizer.from_pretrained(cfg["name"], padding_side=side)
        self.model = AutoModel.from_pretrained(cfg["name"]).cuda().eval()   # fp32 on purpose

    @torch.no_grad()
    def __call__(self, texts, is_query=False):
        prefix = self.cfg["q"] if is_query else self.cfg["p"]
        out = []
        for i in range(0, len(texts), self.cfg["batch"]):
            batch = [prefix + t for t in texts[i:i + self.cfg["batch"]]]
            enc = self.tok(batch, padding=True, truncation=True, max_length=MAX_TOKENS,
                           return_tensors="pt").to("cuda")
            h = self.model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            if self.cfg["pool"] == "mean":
                v = (h * m).sum(1) / m.sum(1)
            elif self.cfg["pool"] == "cls":
                v = h[:, 0]
            else:                                   # last token (left padding)
                v = h[:, -1]
            out.append(F.normalize(v.float(), dim=-1).cpu())
        torch.cuda.synchronize()
        return torch.cat(out)

    def close(self):
        del self.model
        torch.cuda.empty_cache()


def main():
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    evals = load_eval()
    random.seed(0)
    total = con.execute("SELECT max(id) FROM chunks").fetchone()[0]
    ids = random.sample(range(1, total + 1), min(N_DISTRACT * 2, total))
    distract = pieces_for(con, f"c.id IN ({','.join(map(str, ids))})")[:N_DISTRACT]
    targets = {}
    for _, t in evals:
        rows = pieces_for(con, "lower(f.path) LIKE ?", (f"%{t}%",), limit=40)
        if not rows:
            print(f"!! no indexed text for '{t}' - check the path part in eval.txt")
        targets[t] = rows
    pool = distract + [r for rows in targets.values() for r in rows]
    texts = [r[2] for r in pool]
    paths = [r[1].lower() for r in pool]
    speed_texts = [r[2] for r in distract[:N_SPEED]]
    avg_len = sum(map(len, speed_texts)) / len(speed_texts)
    n_total = con.execute("SELECT count(*) FROM chunks").fetchone()[0]

    print(f"{len(evals)} test queries, {len(pool)} pieces in the test pool, average piece {avg_len:.0f} chars\n")
    print("Keyword search (baseline):")
    for q, t in evals:
        res = keyword_search(q, limit=20, safe=False)
        rank = next((i for i, r in enumerate(res, 1) if t in r["path"].lower()), None)
        print(f"   {'-' if rank is None else rank:>3}  {q}")

    names = sys.argv[1:] or list(MODELS)
    for label in names:
        cfg = MODELS[label]
        print(f"\n=== {label}  ({cfg['name']})")
        try:
            emb = Embedder(cfg)
        except Exception as e:
            print(f"   could not load: {type(e).__name__}: {e}")
            continue
        try:
            emb(speed_texts[:cfg["batch"]])                    # warm-up
            t0 = time.time()
            emb(speed_texts)
            rate = len(speed_texts) / (time.time() - t0)
            print(f"   speed: {rate:.1f} pieces/s  -> all {n_total:,} pieces: {n_total / rate / 3600:.1f} h"
                  f"  | peak VRAM {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
            P = emb(texts)
            ranks = []
            for q, t in evals:
                s = (emb([q], is_query=True) @ P.T)[0]
                best = {}
                for score, path in zip(s.tolist(), paths):
                    best[path] = max(best.get(path, -1), score)
                order = sorted(best, key=best.get, reverse=True)
                rank = next((i for i, p in enumerate(order, 1) if t in p), None)
                ranks.append(rank)
                print(f"   {'-' if rank is None else rank:>3}  {q}")
            hits5 = sum(1 for r in ranks if r and r <= 5)
            mrr = sum(1 / r for r in ranks if r) / len(ranks)
            print(f"   top-5 hits: {hits5}/{len(ranks)}   MRR: {mrr:.2f}  (1.00 = always first)")
        except torch.cuda.OutOfMemoryError:
            print("   out of GPU memory")
        finally:
            emb.close()
            torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    main()
