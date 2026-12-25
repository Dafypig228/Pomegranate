"""
Step 2a: read text out of files, run private detection, fill the keyword index.
Only processes files that are new or changed since the last run.
"""

import json
import time

from . import extract as X
from .db import connect
from .private import analyze

try:
    import pymupdf as fitz
except ImportError:
    fitz = None

if fitz is not None:
    fitz.TOOLS.mupdf_display_errors(False)
    fitz.TOOLS.mupdf_display_warnings(False)

COMMIT_EVERY = 200
EXTRACT_VERSION = "3"      # bump when extraction rules change -> files get re-read
PRIVATE_SCAN_CHARS = 200_000


CHAT_VERSION = 2          # bump to re-read every Telegram export


def version(row):
    fp, size, mtime = row["fp"], row["size"], row["mtime_ns"]
    v = f"v{EXTRACT_VERSION}:" + (fp or f"{size}:{mtime}")
    from . import chats
    return f"chat{CHAT_VERSION}:" + v if (chats.is_export(row["path"]) or chats.is_claude_code(row["path"])) else v


def handled(ext):
    return ext in X.TEXT_EXTS or ext in X.OFFICE_EXTS or ext == ".pdf"


def extract_file(path, ext, size):
    page_info = []
    from . import chats
    if chats.is_export(path) or chats.is_claude_code(path):   # conversations; page = first message number
        return chats.pieces(path), page_info
    if ext == ".pdf":
        if fitz is None:
            raise RuntimeError("pymupdf not installed")
        pieces, page_info = X.pdf(path, fitz)
    elif ext in X.OFFICE_EXTS:
        pieces = X.office(path, ext)
    else:
        pieces = X.plain(path, size, ext)
    return pieces, page_info


def rebuild_names(con):
    con.execute("DELETE FROM names_fts")
    con.execute("INSERT INTO names_fts(rowid, name, folder) "
                "SELECT id, name, folder FROM files WHERE status != 'missing'")
    con.commit()


def rebuild(con):
    """Throw away the whole text index (fast) instead of deleting a million rows one by one."""
    print("Clearing the old text index ...", flush=True)
    con.execute("DELETE FROM chunks")
    con.execute("DROP TABLE IF EXISTS chunks_fts")
    con.execute("DELETE FROM pdf_pages")
    from . import vectors
    vectors.clear()                      # vectors point at piece numbers that are about to change
    con.execute("UPDATE files SET text_state=NULL, text_ver=NULL, private_type=NULL, private_summary=NULL")
    con.commit()
    con.close()
    con = connect()                      # recreates chunks_fts
    con.execute("VACUUM")                # gives the freed space back to the disk
    return con


def under(path, targets):
    p = path.lower()
    return not targets or any(p.startswith(t.lower().rstrip("\\/")) for t in targets)


def run(full_rebuild=False, targets=None):
    """targets: optional list of folders/files; only those get (re)read."""
    con = connect()
    if full_rebuild:
        con = rebuild(con)
    con.row_factory = __import__("sqlite3").Row
    rows = [r for r in con.execute(
        "SELECT id, path, ext, size, mtime_ns, fp, text_ver FROM files "
        "WHERE (level='full' OR (level='chat' AND ext='.jsonl')) AND status != 'missing' AND cloud_only=0")
        if handled(r["ext"] or "") and r["text_ver"] != version(r) and under(r["path"], targets)]
    print(f"{len(rows):,} files to read", flush=True)

    t0 = time.time()
    stats = {"done": 0, "empty": 0, "error": 0, "chunks": 0, "private": 0}
    for i, r in enumerate(rows, 1):
        fid = r["id"]
        old = [c[0] for c in con.execute("SELECT id FROM chunks WHERE file_id=?", (fid,))]
        if old:
            con.executemany("DELETE FROM chunks_fts WHERE rowid=?", [(c,) for c in old])
            con.execute("DELETE FROM chunks WHERE file_id=?", (fid,))
        con.execute("DELETE FROM pdf_pages WHERE file_id=?", (fid,))
        try:
            pieces, page_info = extract_file(r["path"], r["ext"], r["size"])
            all_text = []
            for page, text in pieces:
                for k, piece in enumerate(X.chunks(text)):
                    cid = con.execute("INSERT INTO chunks(file_id, page, ord) VALUES (?,?,?)",
                                      (fid, page, k)).lastrowid
                    con.execute("INSERT INTO chunks_fts(rowid, text) VALUES (?,?)", (cid, piece))
                    stats["chunks"] += 1
                if sum(map(len, all_text)) < PRIVATE_SCAN_CHARS:
                    all_text.append(text)
            con.executemany("INSERT OR REPLACE INTO pdf_pages VALUES (?,?,?,?)",
                            [(fid, p, q, n) for p, q, n in page_info])
            priv = analyze("\n".join(all_text))
            state = "done" if pieces and any(t.strip() for _, t in pieces) else "empty"
            con.execute("UPDATE files SET text_state=?, text_ver=?, private_type=?, private_summary=? WHERE id=?",
                        (state, version(r), priv and priv["type"],
                         priv and json.dumps(priv["summary"], ensure_ascii=False), fid))
            stats[state] += 1
            stats["private"] += bool(priv)
        except Exception as e:
            con.execute("UPDATE files SET text_state='error', text_ver=?, error=? WHERE id=?",
                        (version(r), f"{type(e).__name__}: {e}"[:300], fid))
            stats["error"] += 1
        if i % COMMIT_EVERY == 0:
            con.commit()
            rate = i / (time.time() - t0)
            print(f"  {i:,}/{len(rows):,} files  ({rate:.0f}/s, ~{(len(rows) - i) / rate / 60:.1f} min left)",
                  flush=True)
    con.commit()
    from .ocrindex import restore
    n = restore(con)                     # OCR text of files that were just re-read goes back in
    if n:
        print(f"restored OCR text of {n:,} pages")
    if not targets:
        rebuild_names(con)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min: {stats['done']:,} read, {stats['empty']:,} without text,"
          f" {stats['error']:,} errors, {stats['chunks']:,} text pieces, {stats['private']:,} private")
    need_ocr = con.execute("SELECT count(*) FROM pdf_pages WHERE quality != 'good'").fetchone()[0]
    print(f"PDF pages waiting for OCR (step 3): {need_ocr:,}")
