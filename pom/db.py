"""Pomegranate database (SQLite). One file: data/pomegranate.db"""

import sqlite3
from .config import DB_PATH

SCHEMA = """
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS scans (
    id          INTEGER PRIMARY KEY,
    started     REAL,
    finished    REAL,
    roots       TEXT,
    seen        INTEGER DEFAULT 0,
    added       INTEGER DEFAULT 0,
    changed     INTEGER DEFAULT 0,
    moved       INTEGER DEFAULT 0,
    missing     INTEGER DEFAULT 0
);

-- one row per file (full / names / chat levels; apps are in the apps table)
CREATE TABLE IF NOT EXISTS files (
    id          INTEGER PRIMARY KEY,
    path        TEXT UNIQUE NOT NULL,
    folder      TEXT NOT NULL,
    name        TEXT NOT NULL,        -- shown name (WhatsApp suffix removed)
    ext         TEXT,
    category    TEXT,
    level       TEXT NOT NULL,        -- full | names | chat
    size        INTEGER,
    mtime_ns    INTEGER,
    fp          TEXT,                 -- fingerprint: size + start/middle/end of the file
    cloud_only  INTEGER DEFAULT 0,    -- OneDrive/iCloud placeholder, never opened
    project     TEXT,                 -- project root this file belongs to, if any
    status      TEXT DEFAULT 'new',   -- new | changed | indexed | error | missing
    error       TEXT,
    first_seen  INTEGER,              -- scan id
    last_seen   INTEGER               -- scan id
);
CREATE INDEX IF NOT EXISTS files_fp     ON files(fp);
CREATE INDEX IF NOT EXISTS files_folder ON files(folder);
CREATE INDEX IF NOT EXISTS files_status ON files(status);

CREATE TABLE IF NOT EXISTS projects (
    path        TEXT PRIMARY KEY,
    marker      TEXT,
    last_seen   INTEGER
);

CREATE TABLE IF NOT EXISTS apps (
    path        TEXT PRIMARY KEY,
    files       INTEGER,
    size        INTEGER,
    last_seen   INTEGER
);

-- step 2: text pieces + keyword index
CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY,
    file_id     INTEGER NOT NULL,
    page        INTEGER,              -- PDF page / slide, 0 for plain files
    ord         INTEGER               -- piece number within the page
);
CREATE INDEX IF NOT EXISTS chunks_file ON chunks(file_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, tokenize='unicode61 remove_diacritics 2');
CREATE VIRTUAL TABLE IF NOT EXISTS names_fts USING fts5(name, folder, tokenize='trigram');

-- per-page info for PDFs: which pages need OCR (step 3) / image crops (step 4)
CREATE TABLE IF NOT EXISTS pdf_pages (
    file_id     INTEGER,
    page        INTEGER,
    quality     TEXT,                 -- good | broken | none
    images      INTEGER,
    PRIMARY KEY (file_id, page)
);

-- step 3: OCR results (source of truth; chunks are rebuilt from this)
CREATE TABLE IF NOT EXISTS ocr_text (
    file_id     INTEGER,
    page        INTEGER,              -- PDF page, 0 for images
    ver         TEXT,                 -- file version that was read
    text        TEXT,
    boxes       TEXT,                 -- JSON [[x0,y0,x1,y1], ...] as fractions of the page
    PRIMARY KEY (file_id, page)
);

-- history of detected moves / renames
CREATE TABLE IF NOT EXISTS moves (
    file_id     INTEGER,
    old_path    TEXT,
    new_path    TEXT,
    scan_id     INTEGER
);
"""


EXTRA_COLUMNS = {                     # added to `files` in step 2
    "text_state": "TEXT",             # done | empty | error | skipped
    "text_ver": "TEXT",               # which version of the file was read (fingerprint or size:date)
    "private_type": "TEXT",           # id_document | receipt | financial | personal_numbers
    "private_summary": "TEXT",        # JSON: safe fields Claude may see
}


CHUNK_EXTRA = {"source": "TEXT"}       # 'ocr' for pieces that came from OCR


def connect(path=DB_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    have = {r[1] for r in con.execute("PRAGMA table_info(files)")}
    for col, typ in EXTRA_COLUMNS.items():
        if col not in have:
            con.execute(f"ALTER TABLE files ADD COLUMN {col} {typ}")
    have = {r[1] for r in con.execute("PRAGMA table_info(chunks)")}
    for col, typ in CHUNK_EXTRA.items():
        if col not in have:
            con.execute(f"ALTER TABLE chunks ADD COLUMN {col} {typ}")
    _chunk_ids_never_reused(con)
    con.commit()
    return con


def _chunk_ids_never_reused(con):
    """Make chunks.id AUTOINCREMENT, so an id whose piece was deleted is never given to a new piece.
    (Otherwise an old meaning vector could point at a different, newer piece.) Runs once."""
    sql = con.execute("SELECT sql FROM sqlite_master WHERE name='chunks'").fetchone()[0]
    if "AUTOINCREMENT" in sql.upper():
        return
    info = con.execute("PRAGMA table_info(chunks)").fetchall()       # cid, name, type, notnull, ...
    cols = [r[1] for r in info]
    top = con.execute("SELECT COALESCE(MAX(id), 0) FROM chunks").fetchone()[0]
    try:
        from . import vectors
        import numpy as np
        for p in vectors.parts():
            ids = np.load(p.with_name(p.name.replace("part_", "ids_")))
            if len(ids):
                top = max(top, int(ids.max()))
    except Exception:
        pass
    defs = ", ".join("id INTEGER PRIMARY KEY AUTOINCREMENT" if r[1] == "id" else
                     f"{r[1]} {r[2]}{' NOT NULL' if r[3] else ''}" for r in info)
    con.executescript(f"""
        BEGIN;
        CREATE TABLE chunks_new ({defs});
        INSERT INTO chunks_new ({','.join(cols)}) SELECT {','.join(cols)} FROM chunks;
        DROP TABLE chunks;
        ALTER TABLE chunks_new RENAME TO chunks;
        CREATE INDEX IF NOT EXISTS chunks_file ON chunks(file_id);
        COMMIT;""")
    con.execute("DELETE FROM sqlite_sequence WHERE name='chunks'")
    con.execute("INSERT INTO sqlite_sequence(name, seq) VALUES ('chunks', ?)", (top,))
