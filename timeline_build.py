"""
Build the timeline (git commits, Windows "opened" times, Claude Code backups, chat dates), then ask it.
    python timeline_build.py                              build
    python timeline_build.py after  "<words or date>" [hours]   what came right after that moment
    python timeline_build.py before "<words or date>" [hours]
    python timeline_build.py versions "<file path>" [word]       every version of one file
    python timeline_build.py span "<project name>"               first and last dates of a project
Add --test to work on the test folder, --rerank to find the moment with the reranker (GPU),
--only=downloads|files|commits|chats|opened to keep one kind, --json for the full answer.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pom import config as C          # noqa: E402  (reads --test)
from pom import timeline as T        # noqa: E402


def searcher():
    from pom import vectors
    from pom.embed import Embedder
    from pom.search import search
    con = T.connect_rw()
    vindex = vectors.Index() if vectors.parts() else None
    emb = Embedder(device="cpu") if vindex is not None else None
    rr = None
    if "--rerank" in sys.argv:
        from pom.rerank import Reranker
        rr = Reranker(device="cpu")      # the MCP server may hold the GPU one

    def run(q):
        res = search(q, limit=8, safe=True, con=con, embedder=emb, vindex=vindex, reranker=rr)
        for r in res:
            r["id"] = r.pop("_id", None)
        return res
    return run


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        T.build()
        return
    con = T.connect_rw()
    mode = args[0]
    if mode in ("after", "before"):
        hours = int(args[2]) if len(args) > 2 else 72
        only = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--only=")), "")
        res = T.ask(con, around=args[1], direction=mode, hours=hours, search_fn=searcher(), only=only)
    elif mode == "versions":
        path = C.to_test_path(args[1]) if C.TEST else args[1]
        row = con.execute("SELECT id FROM files WHERE lower(path) = lower(?)", (path,)).fetchone()
        if not row:
            print("not in the index:", path)
            return
        def read_text(fid):
            p = con.execute("SELECT path FROM files WHERE id = ?", (fid,)).fetchone()[0]
            with open(p, encoding="utf-8", errors="replace") as f:
                return f.read(2_000_000)
        res = T.versions(con, row[0], word=args[2] if len(args) > 2 else None, read_text=read_text)
    elif mode == "span":
        res = T.ask(con, project=args[1])
    else:
        print(__doc__)
        return
    if "--json" in sys.argv:
        print(json.dumps(res, ensure_ascii=False, indent=1))
    elif mode == "versions":
        short_versions(res, args[1], args[2] if len(args) > 2 else None)
    elif mode in ("after", "before"):
        short_moments(res, mode, args[1])
    else:
        print(json.dumps(res, ensure_ascii=False, indent=1))


def name_of(path):
    return (path or "").rstrip("\\").split("\\")[-1]


def cut(s, n):
    s = s or ""
    return s if len(s) <= n else s[:n - 1] + "…"


def short_moments(res, mode, q, per=6):
    if "error" in res:
        print(" ", res["error"])
        return
    print()
    print(f'  {mode} "{q}"')
    for i, m in enumerate(res.get("moments", []), 1):
        a = m["anchor"]
        how, _, path = a["from"].partition(": ")
        conf = f'  [{a["confidence"]}]' if a.get("confidence") else ""
        print()
        print(f"  Moment {i} · {a['when']} · {how} {cut(name_of(path) or a['from'], 60)}{conf}")
        items = m.get(mode, [])
        if items and items[0].get("gap"):
            print(f"    (nothing within the window; the next things after the gap)")
        for it in items[:per]:
            what = name_of(it.get("what")) if it["kind"] == "file" else it.get("what")
            extra = f"  ({it['files']} files)" if it.get("files") else ""
            kind = "" if it["kind"] == "file" else f"[{it['kind']}] "
            print(f"    {it['when']}  {kind}{cut(what, 70)}{extra}")
        if len(items) > per:
            print(f"    … {len(items) - per} more")
    print()


def short_versions(res, path, word):
    rows = [v for v in res if "when" in v]
    notes = [v["note"] for v in res if "note" in v]
    print()
    print(f"  {name_of(path)} · {len(rows)} versions" + (f' · looking for "{word}"' if word else ""))
    print()
    for v in rows:
        src = f"git {v['sha'][:7]}" if v["source"] == "git" else ("on disk" if v["source"] == "this file"
                                                                    else v["source"][:11])
        has = "" if "has_word" not in v else ("has it " if v["has_word"] else "no     ")
        mark = "  <-" if v.get("answer") else ""
        print(f"   {v['when']}  {src:<11}  {has}{cut(v.get('commit') or name_of(v.get('path')), 58)}{mark}")
    ans = next((v for v in rows if v.get("answer")), None)
    print()
    if ans:
        print(f'  last version before "{word}": {ans.get("sha", "")[:7]} ({ans["when"]}) {cut(ans.get("commit"), 50)}')
    for n in notes:
        print(" ", n)
    print()


if __name__ == "__main__":
    main()
