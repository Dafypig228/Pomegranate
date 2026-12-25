"""
Working set, pass 1 input: a random, stratified pick of the user's own files (and chat moments), each with a
short excerpt. Claude reads the excerpt and writes a vague two-line memory; a second pass that sees only the
memory writes the question (ws_ask.py). Never picks private files, program files or held-out answers.
    python ws_pick.py [seed]            -> reports/ws/candidates.jsonl
"""
import json
import os
import random
import re
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pom import config as C
from pom.config import DB_PATH
from pom.private import mask

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "reports", "ws")
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 12
KK = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
JUNK = [s.lower() for s in C.MEANING_SKIP_PARTS + C.OCR_SKIP_PARTS] + [
    "\\node_modules\\", "\\site-packages\\", "\\.git\\", "\\library\\", "\\packages\\", "\\build\\",
    "\\sfml-", "\\godotsdk", "\\everything-claude-code\\", "\\.venv\\", "\\venv\\", "\\pomegranate\\"]
MEANINGLESS = re.compile(r"^(img|image|photo|скриншот|screenshot|снимок|dsc|scan|document|file|untitled|"
                         r"безымянный|новый|new|\d{5,}|[a-z]{1,4}\d{3,}|[0-9a-f]{8,})", re.I)


def heldout_answers():
    out = set()
    p = os.path.join(HERE, "tests", "heldout.jsonl")
    for line in open(p, encoding="utf-8"):
        if line.strip():
            for a in json.loads(line)["answers"]:
                out.add(a.lower().replace("*", ""))
    return out


def ok(path, held):
    p = path.lower()
    return not C.program_junk(path) and not any(j in p for j in JUNK) and not any(h and h in p for h in held)


def text_of(con, fid, n=1400):
    rows = con.execute("SELECT c.page, f.text FROM chunks c JOIN chunks_fts f ON f.rowid = c.id "
                       "WHERE c.file_id = ? ORDER BY c.page, c.ord", (fid,)).fetchall()
    if not rows:
        rows = con.execute("SELECT page, text FROM ocr_text WHERE file_id = ? ORDER BY page", (fid,)).fetchall()
    if not rows:
        return "", 0
    pages = sorted({r[0] or 0 for r in rows})
    page = random.choice(pages)
    txt = " ".join(t for pg, t in rows if (pg or 0) == page and t)
    return mask(re.sub(r"\s+", " ", txt))[:n], len(pages)


def base(con, where, params, held, k, label, name_re=None):
    rows = con.execute(
        "SELECT id, path, ext, project FROM files WHERE status != 'missing' AND level = 'full' AND cloud_only = 0 "
        "AND private_type IS NULL AND (" + where + ")", params).fetchall()
    rows = [r for r in rows if ok(r[1], held) and (not name_re or name_re.match(os.path.basename(r[1])))]
    random.shuffle(rows)
    out = []
    for fid, path, ext, project in rows:
        if len(out) >= k:
            break
        txt, pages = text_of(con, fid)
        if label == "kazakh" and sum(ch in KK for ch in txt) < 15:
            continue
        if label == "russian" and (sum("а" <= ch.lower() <= "я" for ch in txt) < 300 or sum(ch in KK for ch in txt) > 5):
            continue
        if len(txt) < 120:
            continue
        out.append({"bucket": label, "file_id": fid, "path": path, "pages": pages, "project": project, "excerpt": txt})
    return out


def chats(con, held, k):
    rows = con.execute("SELECT id, path FROM files WHERE status != 'missing' AND lower(path) LIKE '%chatexport%' "
                       "AND lower(name) = 'result.json'").fetchall()
    out = []
    for fid, path in rows:
        try:
            data = json.load(open(path, encoding="utf-8"))
        except Exception:
            continue
        msgs = [m for m in data.get("messages", []) if m.get("type") == "message"]
        name = data.get("name") or "?"
        per_file = k // max(1, len(rows)) + 2
        for _ in range(per_file if len(msgs) > 40 else 0):
            i = random.randrange(0, len(msgs) - 15)
            win = msgs[i:i + 14]
            lines = []
            for m in win:
                t = m.get("text")
                if isinstance(t, list):
                    t = "".join(x if isinstance(x, str) else x.get("text", "") for x in t)
                if m.get("photo") or m.get("file"):
                    t = (t or "") + " [attachment]"
                if t:
                    lines.append(f"{m.get('date', '')[:16]} {m.get('from', '?')}: {t}")
            ex = mask("\n".join(lines))
            if len(ex) > 250:
                out.append({"bucket": "chat", "file_id": fid, "path": path, "chat": name,
                            "msg_ids": [win[0]["id"], win[-1]["id"]], "excerpt": ex[:1600]})
    random.shuffle(out)
    return out[:k]


def main():
    random.seed(SEED)
    os.makedirs(OUT, exist_ok=True)
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    held = heldout_answers()
    docs = "lower(ext) IN ('.pdf','.docx','.doc','.pptx','.txt','.md','.xlsx','.rtf','.odt')"
    imgs = "lower(ext) IN ('.png','.jpg','.jpeg','.webp','.heic')"
    code = "lower(ext) IN ('.py','.js','.ts','.html','.cs','.java','.cpp','.c','.gd','.shader','.hlsl','.glsl','.kt')"
    out = []
    out += base(con, docs, (), held, 9, "document")
    out += base(con, imgs, (), held, 7, "picture text", MEANINGLESS)
    out += base(con, docs + " OR " + imgs, (), held, 5, "kazakh")
    out += base(con, docs, (), held, 5, "russian")
    out += base(con, code + " AND project IS NOT NULL", (), held, 7, "code")
    out += chats(con, held, 9)
    with open(os.path.join(OUT, "candidates.jsonl"), "w", encoding="utf-8") as f:
        for i, o in enumerate(out, 1):
            o["n"] = i
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(out), "candidates:", dict(Counter(o["bucket"] for o in out)))


if __name__ == "__main__":
    main()
