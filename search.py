"""
Pomegranate - search from the command line.

    python search.py регламент битвы роботов
    python search.py -n 10 receipt 500       # more results (default 5)
    python search.py --rerank my diploma     # with the reranker and high / medium / low, as Claude gets it
    python search.py --local паспорт         # --local: also show private snippets (stays on this laptop)
    python search.py --fast промокод         # keyword only, skips loading the meaning model

Without --local it prints exactly what Claude would get.
"""
import sys
import time

from pom import vectors
from pom.search import search


def main():
    args = sys.argv[1:]
    local = "--local" in args
    fast = "--fast" in args
    rerank = "--rerank" in args
    n = 5
    if "-n" in args:
        i = args.index("-n")
        n = int(args[i + 1])
        del args[i:i + 2]
    q = " ".join(a for a in args if a not in ("--local", "--fast", "--rerank"))
    emb = vindex = rr = None
    if not fast and vectors.parts():
        from pom.embed import Embedder
        vindex = vectors.Index()
        emb = Embedder(device="cpu") if rerank else Embedder()
    if rerank:
        from pom.rerank import Reranker
        try:
            rr = Reranker()
        except Exception:
            rr = Reranker(device="cpu")       # the GPU is busy (Claude Desktop holds a reranker)
    t = time.time()
    res = search(q, limit=n, safe=not local, embedder=emb, vindex=vindex, reranker=rr)
    took = time.time() - t
    print()
    print(f'  search "{q}"   {took:.1f} s')
    print()
    for i, r in enumerate(res, 1):
        name = r["path"].split("\\")[-1]
        folder = "\\".join(r["path"].split("\\")[:-1])
        pages = f"  p.{','.join(map(str, r['pages'][:3]))}" if r.get("pages") else ""
        conf = f"  [{r['confidence']} {r['score']:.2f}]" if r.get("confidence") else ""
        print(f"  {i}. {name}{pages}{conf}")
        print(f"     {folder}   found by {r['found_by']}")
        if "private" in r:
            print(f"     PRIVATE: {r['private']}")
        elif r.get("snippet"):
            print("     " + " ".join(r["snippet"].split())[:110])
    if res and all(r.get("confidence") == "low" for r in res):
        print()
        print("  everything is low: probably not on this laptop")
    print()


if __name__ == "__main__":
    main()
