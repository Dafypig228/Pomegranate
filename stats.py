"""
Read-only numbers about the index, for showing what Pomegranate holds. Changes nothing.
    python stats.py          a short table that fits one screen
    python stats.py --json   everything, as JSON
"""
import glob
import json
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pom import config as C  # noqa: E402

con = sqlite3.connect(f"file:{C.DB_PATH}?mode=ro", uri=True)


def one(sql):
    try:
        return con.execute(sql).fetchone()
    except sqlite3.OperationalError as e:
        return (f"n/a: {e}",)


out = {
    "files": one("SELECT count(*), sum(size) FROM files WHERE status != 'missing'"),
    "fully_read": one("SELECT count(*) FROM files WHERE status != 'missing' AND level IN ('full', 'chat')"),
    "drives": con.execute("SELECT substr(path, 1, 2), count(*) FROM files WHERE status != 'missing' GROUP BY 1").fetchall(),
    "pieces": one("SELECT count(*) FROM chunks"),
    "pieces_from_ocr": one("SELECT count(*) FROM chunks WHERE source = 'ocr'"),
    "pdf_pages": one("SELECT count(*) FROM pdf_pages"),
    "ocr_pages_and_images": one("SELECT count(*), count(DISTINCT file_id) FROM ocr_text"),
    "projects": one("SELECT count(*) FROM things WHERE kind = 'project'"),
    "project_names": one("SELECT count(*) FROM thing_names"),
    "commits_repos": one("SELECT count(*), count(DISTINCT repo) FROM commits"),
    "events": con.execute("SELECT kind, count(*) FROM events GROUP BY kind").fetchall()
    if one("SELECT 1 FROM sqlite_master WHERE name = 'events'") else [],
    "private_files": one("SELECT count(*) FROM files WHERE private_type IS NOT NULL"),
    "chat_files": one("SELECT count(*) FROM files WHERE level = 'chat' OR lower(path) LIKE '%chatexport%messages%.html'"),
    "languages_note": "ru / kk / en",
}
vec = glob.glob(str(C.EMBED_DIR / "*"))
out["vector_files"] = len(vec)
out["vector_bytes"] = sum(os.path.getsize(f) for f in vec)
rows = con.execute("SELECT category, count(*) FROM files WHERE status != 'missing' GROUP BY category "
                   "ORDER BY 2 DESC").fetchall()
out["categories"] = rows
if "--json" in sys.argv:
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    sys.exit()

ev = dict(out["events"])
drives = ", ".join(f"{d} {n:,}" for d, n in out["drives"])
rows = [
    ("Files indexed", f"{out['files'][0]:,}", f"{out['files'][1] / 1e9:.0f} GB on {drives}"),
    ("Read in full", f"{out['fully_read'][0]:,}", "text, code, documents, chats"),
    ("Searchable pieces", f"{out['pieces'][0]:,}", f"{out['pieces_from_ocr'][0]:,} of them from OCR"),
    ("Meaning vectors", f"{out['vector_bytes'] / 2**20:,.0f} MB", "bge-m3, in " + f"{out['vector_files']} parts"),
    ("PDF pages", f"{out['pdf_pages'][0]:,}", "each findable by page"),
    ("OCR", f"{out['ocr_pages_and_images'][0]:,}", f"scanned pages and images, from {out['ocr_pages_and_images'][1]:,} files"),
    ("Chat windows", f"{ev.get('chat', 0):,}", "Telegram exports, Claude Code sessions"),
    ("Projects", f"{out['projects'][0]:,}", f"recognised, under {out['project_names'][0]:,} names"),
    ("Git commits", f"{out['commits_repos'][0]:,}", f"from {out['commits_repos'][1]} repos, on the timeline"),
    ("Opened times", f"{ev.get('opened', 0):,}", "from Windows Recent"),
    ("Private files", f"{out['private_files'][0]:,}", "Claude sees only a safe summary"),
]
w1 = max(len(r[0]) for r in rows)
w2 = max(len(r[1]) for r in rows)
print()
print("  POMEGRANATE  ·  what the index holds")
print("  " + "-" * (w1 + w2 + 48))
for a, b, c in rows:
    print(f"  {a:<{w1}}  {b:>{w2}}   {c}")
print("  " + "-" * (w1 + w2 + 48))
print(f"  {C.DB_PATH}")
print()
