"""
Score search against the test sets in tests/*.jsonl.
    python eval_run.py               # all sets
    python eval_run.py heldout       # one set
    python eval_run.py working --test --rerank --workers   # models in worker processes, as in the server
    python eval_run.py working --limit=200   # ranks up to 200: is the answer in the candidate pool at all?
An item with answers = [] is scored as a "not found" question: right only if search says nothing
passes (not possible until calibrated confidence exists, so it counts as a miss for now).
Items whose status starts with "pending" are listed but not scored.
"""
import collections
import fnmatch
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load(sets):
    items = []
    for f in sorted((HERE / "tests").glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                it = json.loads(line)
                if not sets or it["set"] in sets:
                    from pom import config as C
                    if C.TEST:                   # test folder: same files under test_files\<drive>\...
                        it["answers"] = [C.to_test_path(a) for a in it["answers"]]
                    items.append(it)
    return items


def answer_fps(con, answers):
    """Fingerprints of the answer files: an identical copy elsewhere counts as the same answer."""
    out = set()
    for a in answers:
        like = a.replace("%", "").replace("_", "\\_").replace("*", "%")
        for fp, size in con.execute("SELECT fp, size FROM files WHERE path LIKE ? ESCAPE '\\' AND fp IS NOT NULL "
                                    "AND status != 'missing' LIMIT 500", (like,)):
            out.add(f"{fp}:{size}")
    return out


def is_answer(path, fp, answers, fps):
    p = path.lower().rstrip("\\")
    return any(fnmatch.fnmatch(p, a.lower()) or p == a.lower() or (a.endswith("\\*") and p == a.lower()[:-2])
               for a in answers) or (fp is not None and fp in fps)


def rank_of(results, answers, con=None, fps=None):
    fps = fps if fps is not None else (answer_fps(con, answers) if con else set())
    for i, r in enumerate(results, 1):
        paths = [r["path"]] + r.get("copies", [])
        if any(is_answer(p, None, answers, set()) for p in paths):
            return i
        f = con.execute("SELECT fp, size FROM files WHERE id=?", (r["_id"],)).fetchone() if con and r["_id"] else None
        if f and f[0] and f"{f[0]}:{f[1]}" in fps:
            return i
    return None


def main():
    from pom import vectors
    from pom.db import connect
    from pom.embed import Embedder
    from pom.search import search
    from pom.private import mask
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    limit = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--limit=")), 10))
    items = load(set(args))
    con = connect()
    t0 = time.time()
    vindex = vectors.Index() if vectors.parts() else None
    emb = (Embedder(device="cpu" if "--rerank" in sys.argv else None)) if vindex is not None and "--workers" not in sys.argv else None
    rr = None
    if "--workers" in sys.argv:                 # the same models, run in worker processes like the server does
        from pom.worker import EmbedProxy, RerankProxy, Worker
        cpu_w, gpu_w = Worker("cpu"), Worker("gpu")
        emb = EmbedProxy(cpu_w) if vindex is not None else None
        if "--rerank" in sys.argv:
            if gpu_w.call("load", "rr") != [True]:
                sys.exit("reranker worker: no card or no room on it")
            rr = RerankProxy(gpu_w)
    elif "--rerank" in sys.argv or "--rerank-cpu" in sys.argv:
        from pom.rerank import Reranker
        model = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--model=")), None)
        rr = Reranker(device="cpu" if "--rerank-cpu" in sys.argv else None, model=model,
                      max_tokens=int(next((a.split("=")[1] for a in sys.argv if a.startswith("--tokens=")), 160)))
        rr("warm up", ["warm up text"])
    pool = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--pool=")), 0)) or None
    rtimes, dumps = [], []
    print(f"loaded models and vectors in {time.time() - t0:.0f} s; {len(items)} items\n", flush=True)
    per_type = collections.defaultdict(lambda: {"n": 0, "top1": 0, "top3": 0, "top10": 0, "notfound_items": 0})
    times, rows = [], []
    for it in items:
        if str(it.get("status", "")).startswith("pending"):
            rows.append((it["id"], it["type"], "pending", "", it["q"]))
            continue
        ex = it.get("expect")
        if ex and ex.get("tool") == "timeline":         # a date answer: checked with the timeline, not search
            from pom import timeline as T
            try:
                got = T.ask(con, project=ex["project"]).get("project", {})
                first = min((v["first"] for v in got.values() if isinstance(v, dict) and "first" in v), default="")
            except Exception as e:
                first = f"error {e}"
            ok = first.startswith(ex["first"])
            rows.append((it["id"], it["type"], "timeline: OK" if ok else f"timeline: got {first}", "", it["q"]))
            continue
        t = time.time()
        dbg = [] if rr else None
        res = search(it["q"], limit=limit, safe=False, con=con, embedder=emb, vindex=vindex, reranker=rr, pool=pool,
                     debug=dbg, pieces=int(next((a.split("=")[1] for a in sys.argv if a.startswith("--pieces=")), 2)))
        if dbg is not None:
            for c in dbg:
                c["path"] = mask(c["path"])
            dumps.append({"id": it["id"], "type": it["type"], "answers": it["answers"], "fps": sorted(answer_fps(con, it["answers"])),
                          "cands": dbg})
        if rr:
            rtimes.append(rr.last_time)
        dt = time.time() - t
        times.append(dt)
        s = per_type[it["type"]]
        s["n"] += 1
        if not it["answers"]:
            s["notfound_items"] += 1
            top = mask(res[0]["path"]) if res else "-"
            tsc = res[0].get("score") if res else None
            ok = not res or res[0].get("confidence") == "low"
            s["notfound_ok"] = s.get("notfound_ok", 0) + ok
            rows.append((it["id"], it["type"], "not found: OK" if ok else "should be 'not found'",
                         f"top {tsc:.2f}" if tsc is not None else "", f"{dt:.1f}s", f"{it['q']}  -> top: {top[-70:]}"))
            continue
        fps = answer_fps(con, it["answers"])
        r = rank_of(res, it["answers"], con, fps)
        sc = res[r - 1].get("score") if r else None
        s["top1"] += r == 1
        s["top3"] += bool(r and r <= 3)
        s["top10"] += bool(r and r <= 10)
        top = res[0].get("score") if res else None
        conf = f"score {sc:.2f} {res[r - 1].get('confidence', '')}" if sc is not None else (
            f"top {top:.2f}" if top is not None else "")
        tail = "" if r == 1 or not res else f"  -> top: {mask(res[0]['path'])[-60:]}"
        rows.append((it["id"], it["type"], f"rank {r}" if r else "miss", conf, f"{dt:.1f}s", it["q"] + tail))
    for row in rows:
        print("  ".join(str(x) for x in row))
    print("\nper type:  n  top1  top3  top10  not-found-items (said 'not found')")
    for ty, s in sorted(per_type.items()):
        nf = f"{s['notfound_items']:3} ({s.get('notfound_ok', 0)})" if s['notfound_items'] else "  0"
        print(f"  {ty:28} {s['n']:2}  {s['top1']:3}  {s['top3']:4}  {s['top10']:5}  {nf}")
    if times:
        times.sort()
        print(f"\nsearch time: median {times[len(times) // 2]:.2f} s, slowest {times[-1]:.2f} s")
    if dumps:                                  # for tuning; ИИН/card numbers in paths are masked
        with open(HERE / "reports" / "eval_dump.jsonl", "w", encoding="utf-8") as f:
            for d in dumps:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
    if rtimes:
        rtimes.sort()
        print(f"of which rerank ({rr.device}, pool {pool or 10}): median {rtimes[len(rtimes) // 2]:.2f} s, slowest {rtimes[-1]:.2f} s")


if __name__ == "__main__":
    main()
