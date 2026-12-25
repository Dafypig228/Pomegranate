"""
Look at meaning-search scores for a set of queries, to pick a cutoff for weak matches.
Prints, per query: the top meaning hits (score, file) and the score spread.
    python meaning_check.py            (built-in queries)
    python meaning_check.py "query" ...
"""

import sqlite3
import sys
import time

from pom import vectors
from pom.db import connect
from pom.embed import Embedder
from pom.private import mask

QUERIES = [
    "award certificate for robotics competition",
    "диплом олимпиады",
    "промокод",
    "code that draws a flower",
    "inequalities exam questions",
    "FTC robot autonomous code",
    "kaspi receipt",
    "telegram usernames of teammates",
    "мектеп бітіру",
    "how to cook pasta carbonara",          # probably nothing on the laptop: shows what "no match" scores look like
    "quantum chromodynamics lattice simulation",
]


def main():
    qs = sys.argv[1:] or QUERIES
    t0 = time.time()
    con = connect()
    con.row_factory = sqlite3.Row
    vindex = vectors.Index()
    emb = Embedder()
    print(f"loaded {len(vindex):,} vectors + model in {time.time() - t0:.0f} s\n", flush=True)
    for q in qs:
        ids, scores = vindex.top(emb([q])[0], k=300)
        print(f"=== {q}")
        print(f"    scores: #1 {scores[0]:.3f}  #10 {scores[9]:.3f}  #50 {scores[49]:.3f}  #300 {scores[-1]:.3f}")
        seen = set()
        for cid, s in zip(ids, scores):
            row = con.execute("SELECT c.file_id, c.source, f.path FROM chunks c JOIN files f ON f.id=c.file_id "
                              "WHERE c.id=?", (cid,)).fetchone()
            if not row or row["file_id"] in seen:
                continue
            seen.add(row["file_id"])
            src = " [ocr]" if row["source"] == "ocr" else ""
            print(f"    {s:.3f}  {mask(row['path'])[-90:]}{src}")
            if len(seen) >= 10:
                break
        print(flush=True)


if __name__ == "__main__":
    main()
