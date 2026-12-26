"""
Keyword search over file contents and file names (step 2a).
Meaning search (embeddings) gets added in step 2b.

safe=True returns what Claude is allowed to see:
  * normal files: path, page, snippet with ИИН/card/IBAN numbers masked
  * private files: path + safe summary only, no snippet
"""

import json
import re
import sqlite3

from . import names as N
from .db import connect
from .private import mask

TOKEN_RE = re.compile(r"[\w@#$%&+\-.']+", re.U)


# small words that match almost every piece of text; dropped from keyword queries
STOPWORDS = set("""
a an the of for to in on at by with from and or is are was be it this that these those my your our
what which who how where when about into as do does did can i me we you he she they them some any
и в во на с со к ко по о об от до из за для не ни но а же ли что как где когда это этот эта эти
мой моя мои мне я ты он она мы вы они у бы был была были есть
және мен бен пен да де та те ма ме ба бе па пе бұл сол осы не неге қалай қайда менің сенің
""".split())


def fts_query(q, any_word=False):
    toks = [t.replace('"', "") for t in TOKEN_RE.findall(q)]
    keep = [t for t in toks if t and t.lower() not in STOPWORDS]
    if any_word:                           # OR mode: also drop 1-2 letter bits ("x", "is") unless numbers
        keep = [t for t in keep if len(t) >= 3 or t.isdigit()]
    toks = keep or [t for t in toks if t]  # a query made only of small words: keep them
    return (" OR " if any_word else " ").join(f'"{t}"*' for t in toks)


def names_query(q):
    toks = [t for t in TOKEN_RE.findall(q) if len(t) >= 3]      # trigram needs 3+ chars
    return " ".join(f'"{t}"' for t in toks)


RRF_K = 60       # reciprocal rank fusion: a file's score = sum of 1/(60 + its rank in each list)


# meaning scores (cosine, bge-m3) on this laptop: real matches ~0.58-0.66, queries with nothing
# on the laptop top out at ~0.55 (measured with meaning_check.py, 2026-12-09)
MEANING_MIN = 0.555        # weaker pieces are dropped
MEANING_GAP = 0.06         # ... and so is anything this far below the best piece


POOL_MEANING_MIN = 0.45
# reranker score -> confidence (first guess; re-measured on the working set after each change)
CONF_HIGH, CONF_MID, CONF_LOW = 0.5, 0.15, 0.05     # candidate pool for the reranker: wider than what is shown without it


def meaning_hits(q, con, embedder, vindex, k=300, pool=False):
    """file_id -> {rank, pages, snip, cid, score} from vector search.
    pool=True: wide net for the reranker (more pieces, low floor, no gap cut)."""
    from . import config as C
    skip = [s.lower() for s in C.MEANING_SKIP_PARTS + C.OCR_SKIP_PARTS]
    ids, scores = vindex.top(embedder([q])[0], k=1500 if pool else k)
    floor, gap = (POOL_MEANING_MIN, 1.0) if pool else (MEANING_MIN, MEANING_GAP)
    out, best = {}, None
    info = {}
    ids = [int(c) for c in ids]
    for i in range(0, len(ids), 900):                 # one query per 900 pieces, not one per piece
        part = ids[i:i + 900]
        for cid_, fid_, page_, path_ in con.execute(
                f"SELECT c.id, c.file_id, c.page, f.path FROM chunks c JOIN files f ON f.id = c.file_id "
                f"WHERE c.id IN ({','.join('?' * len(part))})", part):
            info[cid_] = (fid_, page_, path_)
    for cid, score in zip(ids, scores):
        row = info.get(cid)
        if not row:
            continue                       # piece of a file that changed since; vector is stale
        if any(s in row[2].lower() for s in skip):
            continue                       # folder skipped after it was embedded
        best = score if best is None else best
        if score < floor or score < best - gap:
            break                          # scores are sorted: everything after is weaker
        fid, page = row[0], row[1]
        hit = out.get(fid)
        if hit is None:
            text = con.execute("SELECT text FROM chunks_fts WHERE rowid=?", (int(cid),)).fetchone()
            out[fid] = hit = {"rank": len(out) + 1, "pages": [], "cid": int(cid), "score": float(score),
                              "snip": (text[0][:240] + "…") if text else None}
        if page and page not in hit["pages"] and len(hit["pages"]) < 5:
            hit["pages"].append(page)
    return out


def _doc_text(con, fid, cid, path):
    """What the reranker reads for one file: its name, the last folders, and its best-matching piece."""
    text = None
    if cid is not None:
        r = con.execute("SELECT text FROM chunks_fts WHERE rowid=?", (cid,)).fetchone()
        text = r[0] if r else None
    if text is None:
        r = con.execute("SELECT f.text FROM chunks c JOIN chunks_fts f ON f.rowid = c.id WHERE c.file_id=? "
                        "ORDER BY c.page, c.ord LIMIT 1", (fid,)).fetchone()
        text = r[0] if r else ""
    parts = path.replace("/", "\\").split("\\")
    head = " / ".join(parts[-3:])
    return f"{head}\n{' '.join(text.split())[:700]}"


_thing_vecs = {"n": -1, "ids": None, "mat": None}


def _thing_meaning(q, con, embedder, k):
    import numpy as np
    n = con.execute("SELECT count(*), coalesce(max(thing_id), 0) FROM thing_vec").fetchone()
    if n[0] == 0:
        return []
    if _thing_vecs["n"] != n:                 # reload after a rebuild
        rows = con.execute("SELECT thing_id, vec FROM thing_vec").fetchall()
        _thing_vecs.update(n=n, ids=[r[0] for r in rows],
                           mat=np.stack([np.frombuffer(r[1], dtype=np.float16) for r in rows]).astype(np.float32))
    sc = _thing_vecs["mat"] @ embedder([q])[0]
    best = np.argsort(-sc)[:k]
    return [(_thing_vecs["ids"][i],) for i in best if sc[i] >= POOL_MEANING_MIN]


def thing_hits(q, con, k=8, embedder=None):
    """Projects (and later people, games...) whose names, description or meaning match: thing_id -> rank."""
    out = {}
    try:
        fq = fts_query(q, any_word=True)
        rows = con.execute("SELECT rowid FROM things_fts WHERE things_fts MATCH ? ORDER BY bm25(things_fts, 3.0, 1.0) "
                           "LIMIT ?", (fq, k)).fetchall() if fq else []
        nq = names_query(q).replace('" "', '" OR "')
        rows2 = con.execute("SELECT rowid FROM things_tri WHERE things_tri MATCH ? ORDER BY bm25(things_tri) LIMIT ?",
                            (nq, k)).fetchall() if nq else []
    except sqlite3.OperationalError:          # things table not built yet
        return out
    try:
        rows3 = _thing_meaning(q, con, embedder, k) if embedder is not None else []
    except sqlite3.OperationalError:
        rows3 = []
    for lst in (rows, rows2, rows3):
        for rank, r in enumerate(lst, 1):
            tid = r[0]
            out[tid] = min(out.get(tid, 99), rank)
    return dict(sorted(out.items(), key=lambda kv: kv[1])[:k])


def _thing_doc(con, tid):
    t = con.execute("SELECT label, root, descr, files, kind FROM things WHERE id=?", (tid,)).fetchone()
    names = [r[0] for r in con.execute("SELECT name FROM thing_names WHERE thing_id=? AND strength != 'weak'", (tid,))]
    return t, names


FILTER_BONUS = 0.1       # type/time words lift matching files; they never hide the rest ("TSA 2018" is content)


def _apply_filters(ranked, pq, con):
    """Type words ("video", "скрин") and time words ("в октябре", "last spring") mark the candidates that
    match them; matches are lifted, nothing is dropped (a year in the request is often about the content)."""
    from . import qparse
    kinds, after, before = pq["kinds"], pq["after"], pq["before"]
    if not kinds and not after:
        return ranked
    for fid, hit in ranked:
        if isinstance(fid, tuple):
            hit["filter_ok"] = not kinds
            continue
        f = con.execute("SELECT path, category, mtime_ns FROM files WHERE id=?", (fid,)).fetchone()
        ok = bool(f) and qparse.kind_ok(kinds, f[1], f[0])
        if ok and after:
            in_time = qparse.in_range(f[2], after, before)
            if not in_time and hit.get("cid") is not None:     # a chat piece carries its own date
                t = con.execute("SELECT text FROM chunks_fts WHERE rowid=?", (hit["cid"],)).fetchone()
                d = qparse.chat_date(t[0] if t else "")
                in_time = d is not None and after <= d < before
            ok = in_time
        hit["filter_ok"] = ok
    if not any(h.get("filter_ok") for _, h in ranked):
        for _, hit in ranked:
            hit["filters_not_met"] = True
    return sorted(ranked, key=lambda kv: not kv[1].get("filter_ok"))     # stable: matches first, order kept


def search(q, limit=10, safe=True, con=None, embedder=None, vindex=None, reranker=None, pool=None, debug=None,
           pieces=2, deep=False):
    """Keyword + name search, plus meaning search when an embedder and vector index are given.
    With a reranker: the top `pool` candidates of all lists are re-read with the question and re-ordered;
    each result then carries `score` (0..1, how well it matches)."""
    con = con or connect()
    con.row_factory = sqlite3.Row
    results = {}
    wide = reranker is not None
    from . import qparse
    pq = qparse.parse(q)
    kq = pq["rest"] or q                      # keyword lookups skip type and time words ("video", "в октябре")
    if embedder is not None:                  # the question is embedded once, used by every meaning lookup
        _orig, _qv = embedder, embedder([q])
        embedder = lambda texts: _qv if texts == [q] else _orig(texts)
    pool = pool or (30 if deep else 15)     # per list; measured on the working set (2026-12-12)

    rows = []
    for any_word in (False, True):        # all words first, then pieces with any of the words, ranked after
        fq = fts_query(kq, any_word)
        if not fq or (len(rows) >= 20 and not wide):
            break
        more = con.execute(
            "SELECT c.file_id, c.page, chunks_fts.rowid AS cid, bm25(chunks_fts) AS score, "
            "snippet(chunks_fts, 0, '[', ']', '…', 16) AS snip "
            "FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
            "WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?", (fq, 300 if wide else 200)).fetchall()
        if any_word and rows and more:    # any-word hits rank after every all-words hit (bm25: lower = better)
            shift = max(r["score"] for r in rows) - min(r["score"] for r in more) + 1e-6
            more = [dict(r, score=r["score"] + shift) for r in more]
        rows += [dict(r) for r in more]
    for r in rows:
        hit = results.setdefault(r["file_id"], {"score": r["score"], "pages": [], "snip": r["snip"],
                                                "via": "content", "cid": r["cid"]})
        if r["page"] and r["page"] not in hit["pages"] and len(hit["pages"]) < 5:
            hit["pages"].append(r["page"])

    nq = names_query(kq)
    if nq:
        for r in con.execute("SELECT rowid AS id, bm25(names_fts) AS score FROM names_fts "
                             "WHERE names_fts MATCH ? ORDER BY score LIMIT 50", (nq,)):
            hit = results.setdefault(r["id"], {"score": 0.0, "pages": [], "snip": None, "via": "name", "cid": None})
            hit["score"] += r["score"] * 1.5      # bm25 is negative: lower = better
            if hit["via"] == "content":
                hit["via"] = "content+name"

    ranked = sorted(results.items(), key=lambda kv: kv[1]["score"])
    if embedder is not None and vindex is not None and len(vindex):
        fused = {}
        for rank, (fid, hit) in enumerate(ranked, 1):
            fused[fid] = dict(hit, rrf=1 / (RRF_K + rank), kr=rank)
        for fid, mh in meaning_hits(q, con, embedder, vindex, pool=wide).items():
            if fid in fused:
                fused[fid]["rrf"] += 1 / (RRF_K + mh["rank"])
                fused[fid]["mcid"] = mh["cid"]
                fused[fid]["mr"] = mh["rank"]
                fused[fid]["mscore"] = mh["score"]
                fused[fid]["via"] += "+meaning"
                if fused[fid]["cid"] is None or "name" == fused[fid]["via"].split("+")[0]:
                    fused[fid]["cid"] = mh["cid"]
                for pg in mh["pages"]:
                    if pg not in fused[fid]["pages"] and len(fused[fid]["pages"]) < 5:
                        fused[fid]["pages"].append(pg)
            else:
                fused[fid] = {"pages": mh["pages"], "snip": mh["snip"], "via": "meaning", "cid": mh["cid"],
                              "rrf": 1 / (RRF_K + mh["rank"]), "mr": mh["rank"], "mscore": mh["score"]}
        # file names by meaning (a name can say what a bare table doesn't)
        for nrank, (fid, (r, ncos)) in enumerate(N.hits(_qv[0]).items(), 1):
            if fid in fused:
                fused[fid]["rrf"] += 1 / (RRF_K + r)
                fused[fid]["nr"] = r
                if "name meaning" not in fused[fid]["via"]:
                    fused[fid]["via"] += "+name meaning"
            else:
                fused[fid] = {"pages": [], "snip": None, "via": "name meaning", "cid": None,
                              "rrf": 1 / (RRF_K + r), "nr": r}
        for tid, trank in thing_hits(q, con, embedder=embedder).items():
            t, names = _thing_doc(con, tid)
            if not t or not t[1]:
                continue
            fused[("thing", tid)] = {"pages": [], "snip": t[2], "via": "project name", "rrf": 1 / (RRF_K + trank),
                                     "tr": trank, "thing": (t, names)}
        ranked = sorted(fused.items(), key=lambda kv: -kv[1]["rrf"])

    ranked = _apply_filters(ranked, pq, con)
    if wide and ranked:
        # candidates: the best `pool` of the keyword/name list AND the best `pool` of the meaning list
        # (a fused top-N lets common-word keyword hits crowd out meaning-only answers)
        fok = {fid for fid, h in [(f, h) for f, h in ranked if h.get("filter_ok")][:pool]}
        cand = [(fid, hit) for fid, hit in ranked if hit.get("kr", 1e9) <= pool or hit.get("mr", 1e9) <= pool
                or hit.get("tr", 1e9) <= 5 or hit.get("nr", 1e9) <= N.NAME_TOP or fid in fok]
        meta = {fid: (con.execute("SELECT path, fp, size FROM files WHERE id=?", (fid,)).fetchone()
                      if not isinstance(fid, tuple) else (hit["thing"][0][1], None, None)) for fid, hit in cand}
        paths = {fid: m[0] for fid, m in meta.items()}
        # each file is read through up to two pieces: its best keyword piece and its best meaning piece
        docs, owner = [], []
        for i, (fid, hit) in enumerate(cand):
            if isinstance(fid, tuple):            # a project: read its names and what it is
                (label, root, descr, nfiles, kind), names = hit["thing"]
                docs.append(f"{kind}: {label}\nalso called: {', '.join(names)}\n{descr or ''}\n"
                            f"folder: {' / '.join(root.split(chr(92))[-2:])}, {nfiles} files")
                owner.append(i)
                continue
            cids = []
            for c in (hit.get("cid"), hit.get("mcid"))[:pieces]:
                if c not in cids:
                    cids.append(c)
            for c in cids:
                docs.append(_doc_text(con, fid, c, paths[fid]))
                owner.append(i)
        scores = reranker(q, docs)
        best = [0.0] * len(cand)
        for i, sc in zip(owner, scores):
            best[i] = max(best[i], sc)
        for (fid, hit), sc in zip(cand, best):
            hit["rerank"] = sc
        if debug is not None:                 # for tuning: every candidate with its first-stage rank and score
            debug += [{"path": paths[fid], "fp": f"{meta[fid][1]}:{meta[fid][2]}" if meta[fid][1] else None,
                       "rrf_rank": i + 1, "rrf": hit["rrf"], "rerank": hit["rerank"],
                       "kr": hit.get("kr"), "mr": hit.get("mr"), "mscore": hit.get("mscore"), "nr": hit.get("nr"),
                       "via": hit["via"]} for i, (fid, hit) in enumerate(cand)]
        ranked = sorted(cand, key=lambda kv: -(kv[1]["rerank"] + FILTER_BONUS * bool(kv[1].get("filter_ok"))))

    out, by_fp = [], {}
    if wide and ranked:                       # how sure: from the reranker score and whether two lists agree
        for fid, hit in ranked:
            sc = hit.get("rerank", 0.0)
            both = "+" in hit.get("via", "")
            # the reranker scores Russian/Kazakh chat slang very low even when it is the right place;
            # the meaning score is calibrated (measured: real matches 0.58-0.66, nothing on disk < 0.555),
            # so the best meaning match above that line counts as medium on its own
            agree = hit.get("mr", 99) == 1 and hit.get("mscore", 0) >= MEANING_MIN
            hit["confidence"] = ("high" if sc >= CONF_HIGH or (sc >= CONF_MID and both)
                                 else "medium" if sc >= CONF_MID or (sc >= CONF_LOW and both) or agree
                                 else "low")
    for fid, hit in ranked:
        if len(out) >= limit:
            break
        if isinstance(fid, tuple):
            (label, root, descr, nfiles, kind), names = hit["thing"]
            item = {"_id": None, "path": mask(root) if safe else root, "kind": kind, "label": label, "names": names,
                    "files": nfiles, "found_by": hit["via"], "snippet": descr, "pages": [], "project": root}
            if "rerank" in hit:
                item["score"] = round(hit["rerank"], 3)
                item["confidence"] = hit["confidence"]
            out.append(item)
            continue
        f = con.execute("SELECT path, size, fp, private_type, private_summary, project "
                        "FROM files WHERE id=?", (fid,)).fetchone()
        key = (f["fp"], f["size"]) if f["fp"] else None
        if key and key in by_fp:                       # identical copy of a result already listed
            by_fp[key].setdefault("copies", []).append(mask(f["path"]) if safe else f["path"])
            continue
        item = {"_id": fid, "path": mask(f["path"]) if safe else f["path"], "found_by": hit["via"],
                "pages": hit["pages"], "project": f["project"]}
        if "rerank" in hit:
            item["score"] = round(hit["rerank"], 3)
            item["confidence"] = hit["confidence"]
        if hit.get("filters_not_met"):
            item["note"] = "nothing matched the type/date words; showing the closest anyway"
        if key:
            by_fp[key] = item
        if f["private_type"]:
            item["private"] = json.loads(f["private_summary"] or "{}")
            if not safe:
                item["snippet"] = hit["snip"]
        else:
            item["snippet"] = mask(hit["snip"]) if (safe and hit["snip"]) else hit["snip"]
        out.append(item)
    return out
