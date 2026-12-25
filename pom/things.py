"""
Knowledge layer, part 1: things and all their names.

A "thing" is a project, app, person, handle, game, place, team or event. Each has names (with a strength:
strong = written together / taught, medium = same handle or link, weak = only seen in the same files) and,
for projects, a root folder. Search looks names up here first: "my SAT site" -> Tiramisu -> satwhiteboard\\.

Built from the files table (no rescan needed) plus the files themselves (README, package.json, <title>,
.git/config, .sln) and the taught names in data/names.json.
"""
import json
import os
import re
import sqlite3
import time
from collections import defaultdict

from . import config as C

SCHEMA = """
CREATE TABLE IF NOT EXISTS things (
    id          INTEGER PRIMARY KEY,
    kind        TEXT NOT NULL,          -- project | person | handle | app | game | place | team | event
    label       TEXT NOT NULL,          -- the best name
    root        TEXT,                   -- project folder (projects only)
    descr       TEXT,                   -- one line of what it is (README, package.json, <title>, taught)
    files       INTEGER DEFAULT 0,
    last_mtime  INTEGER,
    source      TEXT                    -- auto | taught
);
CREATE UNIQUE INDEX IF NOT EXISTS things_root ON things(root) WHERE root IS NOT NULL;
CREATE TABLE IF NOT EXISTS thing_names (
    thing_id    INTEGER NOT NULL,
    name        TEXT NOT NULL,
    strength    TEXT NOT NULL,          -- strong | medium | weak
    source      TEXT,                   -- folder | readme | package | title | git | sln | taught | memory
    evidence    TEXT,                   -- file the name was read from
    PRIMARY KEY (thing_id, name)
);
CREATE VIRTUAL TABLE IF NOT EXISTS things_fts USING fts5(names, descr, tokenize='unicode61 remove_diacritics 2');
CREATE VIRTUAL TABLE IF NOT EXISTS things_tri USING fts5(names, tokenize='trigram');
CREATE TABLE IF NOT EXISTS thing_vec (thing_id INTEGER PRIMARY KEY, vec BLOB);   -- bge-m3, float16
"""

# folders that collect unrelated stuff: never a project themselves
CATCH_ALL = {"загрузки", "downloads", "desktop", "рабочий стол", "documents", "документы", "telegram desktop",
             "onedrive", "tmp", "temp", "новая папка", "new folder", "pictures", "изображения", "видео", "videos",
             "music", "музыка", "f", "c", "d", "e", "users", "adila", "admin", "flyin", "public", "folders", "other",
             "desktop cleanup", "icloudrive", "iclouddrive", "_to_delete", "archive", "backup", "old"}
MARKER_FILES = {"package.json", "pyproject.toml", "requirements.txt", "cargo.toml", "go.mod", "pom.xml",
                "build.gradle", "cmakelists.txt", "project.godot", "index.html", "readme.md", "settings.gradle"}
MARKER_EXTS = {".sln", ".uproject", ".csproj", ".blend", ".ino"}
CODE_EXTS = {".py", ".js", ".ts", ".tsx", ".jsx", ".html", ".css", ".cs", ".java", ".kt", ".cpp", ".c", ".h",
             ".gd", ".rs", ".go", ".shader", ".hlsl", ".glsl", ".ino", ".blend", ".ipynb"}
JUNK_PARTS = ["\\node_modules\\", "\\site-packages\\", "\\.git\\", "\\library\\packagecache", "\\build\\",
              "\\packages\\", "\\.venv\\", "\\venv\\", "\\__pycache__\\", "\\appdata\\", "\\program files",
              "\\$recycle.bin\\", "\\windows\\", "\\_backup", "\\obj\\", "\\bin\\", "\\.vscode\\",
              "\\.cursor\\", "\\.claude\\plugins", "\\go\\pkg\\", "\\.nuget\\", "\\.gradle\\", "\\.m2\\",
              "\\.cache\\", "\\.npm\\", "\\anaconda", "\\miniconda"]


def connect_rw():
    con = sqlite3.connect(C.DB_PATH, timeout=60)
    con.executescript(SCHEMA)
    return con


def split_name(name):
    """'satwhiteboard' stays, 'lily-main' -> 'lily', 'FtcRobotController' -> 'Ftc Robot Controller'."""
    n = re.sub(r"[-_ ](main|master)$", "", name, flags=re.I)
    words = re.sub(r"([a-zа-я])([A-ZА-Я])", r"\1 \2", n)
    words = re.sub(r"[_\-.]+", " ", words).strip()
    return n, words


def _read(path, limit=20000):
    try:
        with open(path, "rb") as f:
            raw = f.read(limit)
        for enc in ("utf-8", "cp1251", "latin-1"):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                pass
    except OSError:
        return ""
    return ""


def readme_info(path):
    """First heading (and a name in brackets: '# Tiramisu (satwhiteboard)') + the first paragraph."""
    t = _read(path)
    names, descr = [], None
    m = re.search(r"^\s{0,3}#\s+(.+)$", t, re.M)
    if m:
        h = re.sub(r"[*`_\[\]]|<[^>]+>", "", m.group(1)).strip()
        inner = re.findall(r"\(([^)]{2,40})\)", h)
        main = re.sub(r"\([^)]*\)", "", h).strip(" -—:")
        if 2 <= len(main) <= 60:
            names.append(main)
        names += [x.strip() for x in inner]
    for para in re.split(r"\n\s*\n", t[m.end():] if m else t):
        p = re.sub(r"<[^>]+>|!\[[^\]]*\]\([^)]*\)|[#*`>]", "", para).strip()
        if len(p) > 25 and not p.startswith(("[", "|", "-", "http")):
            descr = " ".join(p.split())[:300]
            break
    return names, descr


def html_title(path):
    t = _read(path, 60000)
    names, descr = [], None
    m = re.search(r"<title[^>]*>([^<]{2,80})</title>", t, re.I)
    if m:
        names.append(" ".join(m.group(1).split()))
    m = re.search(r'<meta[^>]+name=["\']description["\'][^>]+content=["\']([^"\']{10,300})', t, re.I)
    if m:
        descr = m.group(1).strip()
    m = re.search(r"<h1[^>]*>(.{2,80}?)</h1>", t, re.I | re.S)
    if m:
        h1 = re.sub(r"<[^>]+>", "", m.group(1)).strip()
        if 2 <= len(h1) <= 60:
            names.append(h1)
    return names, descr


def package_info(path):
    try:
        d = json.loads(_read(path))
    except (ValueError, TypeError):
        return [], None
    names = [d[k] for k in ("productName", "name", "displayName") if isinstance(d.get(k), str)]
    return names, d.get("description") if isinstance(d.get("description"), str) else None


def git_name(root):
    t = _read(os.path.join(root, ".git", "config"), 4000)
    m = re.search(r"url\s*=\s*\S+?[/:]([^/\s]+?)(?:\.git)?\s*$", t, re.M)
    return [m.group(1)] if m else []


def find_projects(con):
    """Project roots from the file list: a folder with a marker file, a GitHub zip (-main/-master),
    a Unity project (Assets + ProjectSettings), or .blend files — never a catch-all folder like Downloads."""
    by_dir = defaultdict(set)          # folder -> file names directly in it (lowercase)
    subdirs = defaultdict(set)
    count = defaultdict(int)
    mtime = defaultdict(int)
    for path, folder, name, mt in con.execute(
            "SELECT path, folder, name, mtime_ns FROM files WHERE status != 'missing'"):
        lp = path.lower()
        if C.program_junk(path) or any(j in lp for j in JUNK_PARTS):
            continue
        by_dir[folder].add(name.lower())
        parent, child = os.path.split(folder.rstrip("\\"))
        if child:
            subdirs[parent].add(child.lower())
    cands = {}
    for d, names in by_dir.items():
        base = os.path.basename(d.rstrip("\\")).lower()
        if base in CATCH_ALL or len(d.rstrip("\\")) <= 3:
            continue
        why = None
        if names & MARKER_FILES:
            why = sorted(names & MARKER_FILES)[0]
        elif any(os.path.splitext(n)[1] in MARKER_EXTS for n in names):
            why = next(os.path.splitext(n)[1] for n in names if os.path.splitext(n)[1] in MARKER_EXTS)
        elif re.search(r"[-_](main|master)$", base):
            why = "github zip"
        if why == "index.html" and not any(os.path.splitext(n)[1] in (".js", ".css") for n in names) \
                and "js" not in subdirs[d] and "css" not in subdirs[d]:
            why = None                 # a lone saved web page is not a project
        if why == "readme.md" and not any(os.path.splitext(n)[1] in CODE_EXTS for n in names):
            why = None
        if why:
            cands[d] = why
    for d, subs in subdirs.items():   # Unity: Assets + ProjectSettings
        if "assets" in subs and "projectsettings" in subs:
            cands[d] = "unity"
    # outermost wins (a project inside a project is part of it)
    roots = {}
    for d in sorted(cands, key=len):
        p = d.rstrip("\\").lower() + "\\"
        if not any(p.startswith(r.lower() + "\\") for r in roots):
            roots[d.rstrip("\\")] = cands[d]
    for path, mt in con.execute("SELECT path, mtime_ns FROM files WHERE status != 'missing'"):
        lp = path.lower()
        r = _root_of(lp, roots)
        if r:
            count[r] += 1
            mtime[r] = max(mtime[r], mt or 0)
    return roots, count, mtime


_root_cache = {}


def _root_of(lp, roots):
    if not _root_cache:
        for r in roots:
            _root_cache[r.lower() + "\\"] = r
    d = lp
    while True:
        d = d.rsplit("\\", 1)[0] if "\\" in d else ""
        if not d:
            return None
        hit = _root_cache.get(d + "\\")
        if hit:
            return hit


def _collect(root):
    names = {}                         # name -> (strength, source, evidence)
    base = os.path.basename(root)
    n1, n2 = split_name(base)
    names[base] = ("strong", "folder", root)
    for n in (n1, n2):
        names.setdefault(n, ("strong", "folder", root))
    descr = None
    try:
        files = {f.lower(): f for f in os.listdir(root)}
    except OSError:
        files = {}
    for fn in ("readme.md", "readme.txt", "readme"):
        if fn in files:
            ns, descr = readme_info(os.path.join(root, files[fn]))
            for n in ns:
                names.setdefault(n, ("strong", "readme", os.path.join(root, files[fn])))
            break
    if "package.json" in files:
        ns, d = package_info(os.path.join(root, files["package.json"]))
        for n in ns:
            names.setdefault(n, ("strong", "package", os.path.join(root, "package.json")))
        descr = descr or d
    htmls = [f for f in files if f.endswith(".html")]
    for fn in (["index.html"] if "index.html" in files else []) + htmls[:2]:
        ns, d = html_title(os.path.join(root, files[fn]))
        for n in ns:
            names.setdefault(n, ("strong", "title", os.path.join(root, files[fn])))
        descr = descr or d
    for fn in files:
        if fn.endswith((".sln", ".uproject", ".csproj")):
            names.setdefault(os.path.splitext(files[fn])[0], ("strong", "sln", os.path.join(root, files[fn])))
    for n in git_name(root):
        names.setdefault(n, ("strong", "git", os.path.join(root, ".git", "config")))
    return names, descr


def build(verbose=True):
    t0 = time.time()
    con = connect_rw()
    roots, count, mtime = find_projects(con)
    con.execute("DELETE FROM thing_names WHERE thing_id IN (SELECT id FROM things WHERE source = 'auto')")
    con.execute("DELETE FROM things WHERE source = 'auto'")
    n_names = 0
    infos = {}
    title_roots = defaultdict(set)
    for root in roots:
        if count.get(root, 0) >= 2:
            infos[root] = _collect(root)
            for n, (st, src, ev) in infos[root][0].items():
                if src in ("readme", "title", "package"):
                    title_roots[n.lower()].add(root)
    for root, why in roots.items():
        if count.get(root, 0) < 2:
            continue
        names, descr = infos[root]
        for n, v in list(names.items()):
            if v[1] in ("readme", "title", "package") and len(title_roots[n.lower()]) >= 3:
                names[n] = ("weak", v[1] + " (template)", v[2])
                if v[1] == "readme":
                    descr = None           # the template's README says nothing about this project
        n1 = split_name(os.path.basename(root))[0]
        label = next((n for n, v in names.items() if v[1] in ("readme", "title", "package") and v[0] == "strong"), n1)
        cur = con.execute("INSERT INTO things(kind, label, root, descr, files, last_mtime, source) "
                          "VALUES ('project', ?, ?, ?, ?, ?, 'auto')",
                          (label[:80], root, descr, count[root], mtime[root]))
        tid = cur.lastrowid
        for n, (st, src, ev) in names.items():
            n = n.strip()
            if 2 <= len(n) <= 80:
                con.execute("INSERT OR IGNORE INTO thing_names VALUES (?, ?, ?, ?, ?)", (tid, n, st, src, ev))
                n_names += 1
    taught = apply_taught(con)
    rebuild_fts(con)
    embed_things(con)
    con.commit()
    if verbose:
        k = con.execute("SELECT count(*) FROM things").fetchone()[0]
        print(f"{k:,} things ({len(roots):,} project roots found), {n_names:,} auto names, {taught} taught; "
              f"{time.time() - t0:.0f} s")
    return con


def apply_taught(con):
    """data/names.json: [{"names": ["Tiramisu", "SAT site"], "root": "C:\\\\...\\\\satwhiteboard", "kind": "project",
    "descr": "..."}]  Names given by the user (in chat, via teach, or in their Claude memory)."""
    p = C.HOME / "data" / "names.json"
    if not p.exists():
        return 0
    n = 0
    for e in json.loads(p.read_text(encoding="utf-8")):
        root = e.get("root")
        if root and C.TEST:
            root = C.to_test_path(root)
        row = con.execute("SELECT id FROM things WHERE lower(root) = lower(?)", (root,)).fetchone() if root else None
        if row:
            tid = row[0]
            if e.get("descr"):
                cur = con.execute("SELECT descr FROM things WHERE id=?", (tid,)).fetchone()[0] or ""
                if e["descr"] not in cur:
                    con.execute("UPDATE things SET descr = ? WHERE id = ?",
                                ((cur + " | " if cur else "") + e["descr"], tid))
        else:
            con.execute("DELETE FROM things WHERE source = 'taught' AND label = ?", (e["names"][0],))
            tid = con.execute("INSERT INTO things(kind, label, root, descr, source) VALUES (?, ?, ?, ?, 'taught')",
                              (e.get("kind", "project"), e["names"][0], root, e.get("descr"))).lastrowid
        for name in e["names"]:
            con.execute("INSERT OR REPLACE INTO thing_names VALUES (?, ?, 'strong', ?, ?)",
                        (tid, name, e.get("source", "taught"), e.get("evidence")))
            n += 1
    return n


def rebuild_fts(con):
    con.execute("DELETE FROM things_fts")
    con.execute("DELETE FROM things_tri")
    for tid, descr in con.execute("SELECT id, descr FROM things").fetchall():
        names = " | ".join(r[0] for r in con.execute("SELECT name FROM thing_names WHERE thing_id = ? AND strength != 'weak'", (tid,)))
        con.execute("INSERT INTO things_fts(rowid, names, descr) VALUES (?, ?, ?)", (tid, names, descr or ""))
        con.execute("INSERT INTO things_tri(rowid, names) VALUES (?, ?)", (tid, names))


def thing_text(con, tid):
    label, descr, kind, root = con.execute("SELECT label, descr, kind, root FROM things WHERE id=?", (tid,)).fetchone()
    names = [r[0] for r in con.execute("SELECT name FROM thing_names WHERE thing_id=? AND strength != 'weak'", (tid,))]
    tail = " / ".join((root or "").split("\\")[-2:])
    return f"{kind}: {label}. Also called {', '.join(names)}. {descr or ''} ({tail})"


def embed_things(con):
    """One meaning vector per thing, so 'website with lots of flowers' can find a project titled 'Lily'."""
    import numpy as np
    from .embed import Embedder
    ids = [r[0] for r in con.execute("SELECT id FROM things")]
    if not ids:
        return
    emb = Embedder()
    vecs = emb([thing_text(con, t) for t in ids]).astype(np.float16)
    con.execute("DELETE FROM thing_vec")
    con.executemany("INSERT INTO thing_vec VALUES (?, ?)", [(t, v.tobytes()) for t, v in zip(ids, vecs)])
