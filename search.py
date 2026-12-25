"""
Pomegranate - search from the command line.

    python search.py receipt 500
    python search.py --local паспорт     # --local: also show private snippets (stays on this laptop)
    python search.py --fast промокод     # keyword only, skips loading the meaning model

Without --local it prints exactly what Claude would get.
"""
import sys
from pom.search import search
from pom import vectors

if __name__ == "__main__":
    args = sys.argv[1:]
    local = "--local" in args
    fast = "--fast" in args              # keyword only, no model loading
    q = " ".join(a for a in args if a not in ("--local", "--fast"))
    emb = vindex = None
    if not fast and vectors.parts():
        from pom.embed import Embedder
        print("loading meaning search ...", flush=True)
        vindex = vectors.Index()
        emb = Embedder()
    for i, r in enumerate(search(q, limit=10, safe=not local, embedder=emb, vindex=vindex), 1):
        pages = f"  p.{','.join(map(str, r['pages']))}" if r["pages"] else ""
        print(f"{i:2}. {r['path']}{pages}   [{r['found_by']}]")
        if r.get("copies"):
            print(f"    identical copies: {'; '.join(r['copies'])}")
        if "private" in r:
            print(f"    PRIVATE {r['private']}")
        if r.get("snippet"):
            print("    " + " ".join(r["snippet"].split())[:220])
