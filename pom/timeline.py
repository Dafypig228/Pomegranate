"""
Knowledge layer, part 3: the timeline.

Everything with a time, on one clock (UTC seconds):
  file     - a file's modified time (from the files table, not copied here). For downloads this is when
             it arrived: Telegram and browsers set it then; creation time is not used (copying D: in
             2026-06 reset every creation time).
  commit   - git commits of every project root with a .git (branches and tags; stashes left out)
  opened   - Windows "Recent" shortcuts: the last time a file was opened
  chat     - each chat window's first message time (Telegram is local time, Claude Code is UTC)
  backup   - Claude Code's copies of a file before it edited it (.claude\\file-history)

Questions it answers:
  around(...)   what happened right after / before a moment or a found file ("right after the WRO rules")
  versions(f)   every version of one file, oldest first, with "has word X" ("lily.html before the wind")
  span(thing)   first and last dates of a project from commits, its own files and chats ("when did I start Tiramisu")
"""
import datetime as dt
import json
import ntpath
import os
import re
import sqlite3
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from . import config as C
from .things import JUNK_PARTS

SCHEMA = """
CREATE TABLE IF NOT EXISTS commits (
    repo TEXT, sha TEXT, t INTEGER, subject TEXT, author TEXT, PRIMARY KEY (repo, sha));
CREATE TABLE IF NOT EXISTS commit_files (repo TEXT, sha TEXT, path TEXT);
CREATE INDEX IF NOT EXISTS commit_files_path ON commit_files(path);
CREATE TABLE IF NOT EXISTS events (
    t INTEGER NOT NULL, kind TEXT NOT NULL, file_id INTEGER, ref TEXT, label TEXT);
CREATE INDEX IF NOT EXISTS events_t ON events(t);
CREATE INDEX IF NOT EXISTS events_file ON events(file_id);
"""

KZ_SWITCH = dt.datetime(2024, 3, 1)          # Kazakhstan moved from UTC+6 to UTC+5 on 1 March 2024
NOT_MINE = ["\\go\\pkg\\", "\\.vscode\\", "\\.cursor\\", "\\.claude\\plugins", "\\extensions\\",
            "\\everything-claude-code"]
CATCH_ALL = {"загрузки", "downloads", "telegram desktop", "desktop", "рабочий стол", "documents", "документы"}
OWN_CATS = {"pdf", "office", "image", "heic", "video", "audio", "archive", "3d", "cad", "code", "text"}
BURST_GAP = 600                               # files of one unpacked folder < 10 min apart are one item
SAME_BATCH = 90                               # loose downloads < 90 s apart came in one go
BACKUPS = Path.home() / ".claude" / "file-history"
RECENT = Path(os.environ.get("APPDATA", str(Path.home()))) / "Microsoft" / "Windows" / "Recent"
CC_PROJECTS = Path.home() / ".claude" / "projects"
if C.TEST:
    BACKUPS, RECENT, CC_PROJECTS = (Path(C.to_test_path(str(p))) for p in (BACKUPS, RECENT, CC_PROJECTS))


# ---- clocks -----------------------------------------------------------------------
def local_to_utc(s):
    """'2026-01-15 19:49' Kazakhstan local time -> UTC seconds."""
    d = dt.datetime.strptime(s[:16], "%Y-%m-%d %H:%M")
    off = 6 if d < KZ_SWITCH else 5
    return int((d - dt.timedelta(hours=off) - dt.datetime(1970, 1, 1)).total_seconds())


def utc_to_utc(s):
    d = dt.datetime.strptime(s[:16], "%Y-%m-%d %H:%M")
    return int((d - dt.datetime(1970, 1, 1)).total_seconds())


def show(t):
    """UTC seconds -> local time text (+6 before 2024-03-01, +5 after)."""
    d = dt.datetime(1970, 1, 1) + dt.timedelta(seconds=t)
    d += dt.timedelta(hours=6 if d < KZ_SWITCH - dt.timedelta(hours=6) else 5)
    return d.strftime("%Y-%m-%d %H:%M")


def parse_when(s):
    """A date the user typed: '2026-01-15', '2026-01-15 19:49', '15.01.2026' -> UTC seconds, or None."""
    s = s.strip()
    m = re.fullmatch(r"(\d{1,2})\.(\d{1,2})\.(\d{4})(.*)", s)
    if m:
        s = f"{m.group(3)}-{int(m.group(2)):02d}-{int(m.group(1)):02d}{m.group(4)}"
    m = re.fullmatch(r"(\d{4}-\d\d-\d\d)(?:[ T](\d\d:\d\d))?", s)
    if not m:
        return None
    return local_to_utc(f"{m.group(1)} {m.group(2) or '00:00'}")


# ---- building ---------------------------------------------------------------------
def connect_rw():
    con = sqlite3.connect(C.DB_PATH, timeout=60)
    con.executescript(SCHEMA)
    return con


def mine(path):
    p = path.lower()
    return not any(j in p for j in NOT_MINE) and not C.program_junk(path)


def git_repos(con):
    """Every project root (scan markers + things) that has a .git folder or worktree link, own ones only."""
    roots = {r[0] for r in con.execute("SELECT path FROM projects")}
    try:
        roots |= {r[0] for r in con.execute("SELECT root FROM things WHERE root IS NOT NULL")}
    except sqlite3.OperationalError:
        pass
    roots |= {r[0] for r in con.execute("SELECT folder FROM files WHERE name IN ('.gitignore', '.gitattributes') "
                                         "AND status != 'missing'")}
    home = str(Path.home())        # a stray `git init` in the home folder is not a project
    return sorted(r for r in roots if mine(r) and r.lower() != home.lower()
                  and os.path.exists(os.path.join(r, ".git")))


def _git(repo, *args):
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True, encoding="utf-8", errors="replace",
                       timeout=120)
    return r.stdout if r.returncode == 0 else ""


def read_commits(con, repo):
    out = _git(repo, "log", "--branches", "--tags", "--remotes", "--date=unix",
               "--format=%x1e%H%x1f%at%x1f%an%x1f%s", "--name-only")
    n = 0
    con.execute("DELETE FROM commit_files WHERE repo = ?", (repo,))
    con.execute("DELETE FROM commits WHERE repo = ?", (repo,))
    for rec in out.split("\x1e")[1:]:
        head, _, files = rec.partition("\n")
        sha, at, author, subject = (head.split("\x1f") + ["", "", "", ""])[:4]
        con.execute("INSERT OR IGNORE INTO commits VALUES (?, ?, ?, ?, ?)", (repo, sha, int(at), subject, author))
        for f in files.strip().splitlines():
            con.execute("INSERT INTO commit_files VALUES (?, ?, ?)", (repo, sha, f.replace("/", "\\")))
        n += 1
    return n


def read_recent():
    """[(utc seconds, file name)] from Windows Recent shortcuts. A shortcut's time = the last open."""
    if not RECENT.exists():
        return []
    return [(int(p.stat().st_mtime), p.name[:-4]) for p in RECENT.glob("*.lnk")]


def read_backups():
    """[(utc seconds, real path, backup file)] from Claude Code sessions' file-history snapshots."""
    out = []
    if not CC_PROJECTS.exists():
        return out
    for f in CC_PROJECTS.rglob("*.jsonl"):
        session = f.stem
        with open(f, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"trackedFileBackups"' not in line:
                    continue
                try:
                    tb = json.loads(line).get("snapshot", {}).get("trackedFileBackups") or {}
                except ValueError:
                    continue
                for key, v in tb.items():
                    name = v.get("backupFileName")
                    if not name:
                        continue
                    real = key if re.match(r"^[A-Za-z]:\\", key) else ntpath.join(
                        v.get("realParentDir") or "", ntpath.basename(key))
                    copy = BACKUPS / session / name
                    if copy.exists():
                        t = utc_to_utc((v.get("backupTime") or "").replace("T", " ")) if v.get("backupTime") \
                            else int(copy.stat().st_mtime)
                        out.append((t, real, str(copy)))
    return sorted(set(out))


def chat_events(con):
    """One event per chat window: (utc seconds, file_id, page, chat name)."""
    rows = con.execute("SELECT c.file_id, c.page, f.text, fl.path FROM chunks c "
                       "JOIN chunks_fts f ON f.rowid = c.id JOIN files fl ON fl.id = c.file_id "
                       "WHERE fl.level = 'chat' OR lower(fl.path) LIKE '%chatexport%'")
    out = []
    for fid, page, text, path in rows:
        head = text.split("\n", 1)[0]
        m = re.search(r"^(.*) · (\d{4}-\d\d-\d\d \d\d:\d\d)$", head)
        if not m:
            continue
        cc = path.lower().endswith(".jsonl")              # Claude Code: UTC; Telegram exports: local time
        t = utc_to_utc(m.group(2)) if cc else local_to_utc(m.group(2))
        out.append((t, fid, page, m.group(1)[:80]))
    return out


def build(verbose=True):
    t0 = time.time()
    con = connect_rw()
    repos = git_repos(con)
    n_commits = sum(read_commits(con, r) for r in repos)
    con.execute("DELETE FROM events")
    for repo, sha, t, subject in con.execute("SELECT repo, sha, t, subject FROM commits").fetchall():
        if not re.match(r"^(index on |untracked files on |On \S+: )", subject):
            con.execute("INSERT INTO events VALUES (?, 'commit', NULL, ?, ?)", (t, f"{repo}@{sha[:10]}", subject))
    by_name = defaultdict(list)
    for fid, name in con.execute("SELECT id, lower(name) FROM files WHERE status != 'missing'"):
        by_name[name].append(fid)
    exts = set().union(*C.CATEGORIES.values())
    rec = [(t, n) for t, n in read_recent() if os.path.splitext(n)[1].lower() in exts]   # files, not folders/URLs
    for t, name in rec:
        fids = by_name.get(name.lower(), [])
        con.execute("INSERT INTO events VALUES (?, 'opened', ?, ?, ?)", (t, fids[0] if len(fids) == 1 else None,
                                                                          name, f"opened {name}"))
    bk = read_backups()
    for t, real, copy in bk:
        row = con.execute("SELECT id FROM files WHERE lower(path) = lower(?)",
                          (C.to_test_path(real) if C.TEST else real,)).fetchone()
        con.execute("INSERT INTO events VALUES (?, 'backup', ?, ?, ?)", (t, row[0] if row else None, copy,
                                                                          f"backup of {ntpath.basename(real)}"))
    ch = chat_events(con)
    for t, fid, page, name in ch:
        con.execute("INSERT INTO events VALUES (?, 'chat', ?, ?, ?)", (t, fid, str(page), name))
    con.commit()
    if verbose:
        print(f"{len(repos)} git repos, {n_commits:,} commits; {len(rec)} opened; {len(bk)} backups; "
              f"{len(ch):,} chat windows; {time.time() - t0:.0f} s")
        for r in repos:
            k, a, b = con.execute("SELECT count(*), min(t), max(t) FROM commits WHERE repo = ?", (r,)).fetchone()
            print(f"   {k:>4} commits  {show(a) if a else '-'} .. {show(b) if b else '-'}  {r}")
    return con


# ---- asking -----------------------------------------------------------------------
def own_file(path, category, ext):
    p = path.lower()
    return (category in OWN_CATS and mine(path) and not any(j in p for j in JUNK_PARTS)
            and (ext or "") not in C.NAMES_ONLY_EXTS and "\\.claude\\" not in p)


def group_key(path):
    """Downloads group by the first folder under Загрузки/Downloads (an unpacked archive = one item)."""
    parts = path.split("\\")
    low = [x.lower() for x in parts]
    for i, x in enumerate(low[:-1]):
        if x in CATCH_ALL:
            j = i + 1
            while j < len(low) - 1 and low[j] in CATCH_ALL:     # Загрузки\Telegram Desktop\...
                j += 1
            return path if j == len(parts) - 1 else "\\".join(parts[:j + 1])    # loose file: itself
    return ntpath.dirname(path)


def file_events(con, t_from, t_to, root=None):
    """Own files modified in [t_from, t_to). Files inside one unpacked folder that arrived together
    (less than 10 min apart) are one item; loose files in a download folder stay one item each."""
    sql = ("SELECT id, path, category, ext, mtime_ns / 1000000000 FROM files WHERE status != 'missing' "
           "AND mtime_ns >= ? AND mtime_ns < ?")
    args = [int(t_from * 1e9), int(t_to * 1e9)]
    if root:
        sql += " AND path LIKE ?"
        args.append(root.rstrip("\\") + "\\%")
    items, open_ = [], {}
    for fid, path, cat, ext, t in con.execute(sql + " ORDER BY mtime_ns", args):
        if not own_file(path, cat, ext):
            continue
        g = group_key(path)
        loose = g == path
        it = None if loose else open_.get(g)
        if it and t - it["t_end"] <= BURST_GAP:
            it["count"] += 1
            it["t_end"] = t
            if len(it["sample"]) < 3:
                it["sample"].append(ntpath.basename(path))
            continue
        it = {"t": t, "t_end": t, "kind": "file", "path": path, "group": path if loose else g, "count": 1,
              "sample": [ntpath.basename(path)], "file_id": fid}
        if not loose:
            open_[g] = it
        items.append(it)
    return items


def other_events(con, t_from, t_to, kinds=("commit", "opened", "chat", "backup"), root=None):
    q = ",".join("?" * len(kinds))
    rows = con.execute(f"SELECT t, kind, file_id, ref, label FROM events WHERE t >= ? AND t < ? AND kind IN ({q}) "
                       "ORDER BY t", (t_from, t_to, *kinds)).fetchall()
    out = []
    for t, kind, fid, ref, label in rows:
        if root and kind == "commit" and not ref.lower().startswith(root.lower()):
            continue
        it = {"t": t, "kind": kind, "label": label, "ref": ref}
        if fid:
            row = con.execute("SELECT path FROM files WHERE id = ?", (fid,)).fetchone()
            it["path"] = row[0] if row else None
            it["file_id"] = fid
        out.append(it)
    return out


def anchor_time(con, file_id):
    """When a file 'happened': its last open if Windows remembers one, else when it arrived (modified time)."""
    row = con.execute("SELECT name, mtime_ns FROM files WHERE id = ?", (file_id,)).fetchone()
    if not row:
        return None, None
    op = con.execute("SELECT max(t) FROM events WHERE kind = 'opened' AND (file_id = ? OR lower(ref) = lower(?))",
                     (file_id, row[0])).fetchone()[0]
    if op:
        return op, "opened"
    return int(row[1] / 1e9), "arrived"


ONLY = {"downloads": ("file",), "files": ("file",), "commits": ("commit",), "chats": ("chat",),
        "opened": ("opened",)}


DOWNLOAD_DIRS = {"загрузки", "downloads", "telegram desktop"}


def is_download(path):
    p = path.lower()
    return (any(x in DOWNLOAD_DIRS for x in p.split("\\")[:-1]) and "chatexport" not in p
            and not any(s.lower() in p for s in C.MEANING_SKIP_PARTS))     # saved-page assets, build output


def neighbourhood(con, t0, direction="after", hours=72, limit=15, root=None, skip_group=None, only=""):
    if direction == "after":
        a, b = t0 + 1, t0 + hours * 3600
    elif direction == "before":
        a, b = t0 - hours * 3600, t0
    else:
        a, b = t0 - hours * 1800, t0 + hours * 1800
    kinds = ONLY.get(only, ("file", "commit", "opened", "chat", "backup"))
    items = (file_events(con, a, b, root) if "file" in kinds else []) + \
        [i for i in other_events(con, a, b, root=root) if i["kind"] in kinds]
    if only == "downloads":
        items = [i for i in items if is_download(i["path"])]
    if skip_group:
        items = [i for i in items if i.get("group") != skip_group]
    if not items and direction in ("after", "before") and hours < 24 * 60:
        # nothing that close: show the next things after the gap (up to 60 days away), marked as such
        far = neighbourhood(con, t0, direction, 24 * 60, 5, root, skip_group, only)
        return [dict(f, gap=f"nothing within {hours} h; this is the next thing") for f in far]
    items.sort(key=lambda i: i["t"], reverse=(direction == "before"))
    return [fmt(i) for i in items[:limit]]


def fmt(i):
    out = {"when": show(i["t"]), "kind": i["kind"]}
    if i["kind"] == "file":
        out["what"] = i["group"] if i["count"] > 1 else i["path"]
        if i["count"] > 1:
            out["files"] = i["count"]
            out["e.g."] = i["sample"]
    else:
        out["what"] = i.get("label")
        if i.get("path"):
            out["path"] = i["path"]
        if i["kind"] == "commit":
            out["repo"] = i["ref"].rsplit("@", 1)[0]
            out["sha"] = i["ref"].rsplit("@", 1)[1]
    return out


def file_burst(con, file_id):
    """The download burst a file belongs to (same group, < 10 min apart): its key and time span."""
    row = con.execute("SELECT path, mtime_ns / 1000000000 FROM files WHERE id = ?", (file_id,)).fetchone()
    if not row:
        return None, None
    g = group_key(row[0])
    if g == row[0]:
        # loose download: files saved in the same minute or two came in one go (10 WRO PDFs at 19:49)
        rows = con.execute("SELECT mtime_ns / 1000000000 FROM files WHERE folder = ? AND status != 'missing' "
                           "AND abs(mtime_ns / 1000000000 - ?) < 3600 ORDER BY mtime_ns",
                           (ntpath.dirname(row[0]), row[1])).fetchall()
        lo = hi = row[1]
        for (t,) in rows:
            if lo - SAME_BATCH <= t <= hi + SAME_BATCH:
                lo, hi = min(lo, t), max(hi, t)
        return row[0], (lo, hi)
    return g, (row[1], row[1])


# ---- versions of one file ------------------------------------------------------------
def repo_of(con, path):
    best = None
    for (repo,) in con.execute("SELECT DISTINCT repo FROM commits"):
        if path.lower().startswith(repo.lower().rstrip("\\") + "\\") and (not best or len(repo) > len(best)):
            best = repo
    return best


def versions(con, file_id, word=None, read_text=None):
    """Every version of one file, oldest first: other copies with the same name (different content),
    git commits that changed it, Claude Code backups. With word: says which versions contain it."""
    row = con.execute("SELECT path, name, fp, mtime_ns FROM files WHERE id = ?", (file_id,)).fetchone()
    if not row:
        return []
    path, name, fp, mt = row
    out = []
    seen_fp = set()
    for oid, opath, ofp, omt in con.execute(
            "SELECT id, path, fp, mtime_ns FROM files WHERE lower(name) = lower(?) AND status != 'missing'", (name,)):
        if ofp in seen_fp:
            continue
        seen_fp.add(ofp)
        out.append({"t": int(omt / 1e9), "source": "copy" if oid != file_id else "this file", "path": opath,
                    "file_id": oid, "_text": (lambda i=oid: read_text(i)) if read_text else None})
    repo = repo_of(con, path)
    if repo:
        rel = path[len(repo.rstrip("\\")) + 1:]
        for sha, t, subject in con.execute(
                "SELECT c.sha, c.t, c.subject FROM commit_files f JOIN commits c ON c.repo = f.repo AND c.sha = f.sha "
                "WHERE f.repo = ? AND lower(f.path) = lower(?) ORDER BY c.t", (repo, rel)):
            out.append({"t": t, "source": "git", "repo": repo, "sha": sha[:10], "commit": subject,
                        "_text": lambda s=sha, r=rel: _git(repo, "show", f"{s}:{r.replace(chr(92), '/')}")})
    for t, kind, ref in con.execute("SELECT t, kind, ref FROM events WHERE kind = 'backup' AND file_id = ?",
                                    (file_id,)):
        out.append({"t": t, "source": "Claude Code backup (before an edit)", "backup": ref,
                    "_text": lambda r=ref: Path(r).read_text(encoding="utf-8", errors="replace")})
    # the file on disk is the newest content whatever its modified time says (a checkout keeps old times)
    out.sort(key=lambda v: (v["source"] == "this file", v["t"]))
    for v in out:
        txt = None
        get = v.pop("_text")
        if word and get:
            try:
                txt = get() or ""
            except Exception:
                txt = None
            v["has_word"] = None if txt is None else (word.lower() in txt.lower())
        v["when"] = show(v.pop("t"))
    if word and out and all(v.get("has_word") for v in out):
        out.append({"note": f"every version on the laptop already has '{word}': no older copy exists here "
                            "(not in git, not as a copy, not in Claude Code backups)"})
    if word:
        # "before I added X": the last version without the word that comes before the first one with it
        first = next((i for i, v in enumerate(out) if v.get("has_word")), None)
        if first:
            for v in out[:first]:
                if v.get("has_word") is False:
                    v["before_word"] = True
            prev = [v for v in out[:first] if v.get("has_word") is False]
            if prev:
                prev[-1]["answer"] = f"last version before '{word}' appears"
    return out


def version_text(con, repo, sha, path):
    rel = path[len(repo.rstrip("\\")) + 1:].replace("\\", "/")
    return _git(repo, "show", f"{sha}:{rel}")


# ---- first and last dates of a project ---------------------------------------------
SOURCE_CATS = {"code", "text", "office", "pdf", "3d"}


def span(con, thing_ids):
    """First and last dates of a project, from each source separately (they disagree for good reasons:
    copied library files keep 2021 dates, a repo can be created after the first files)."""
    roots, names = [], []
    for tid in thing_ids:
        r = con.execute("SELECT root FROM things WHERE id = ?", (tid,)).fetchone()
        if r and r[0]:
            roots.append(r[0])
        names += [n for (n,) in con.execute("SELECT name FROM thing_names WHERE thing_id = ? AND strength = 'strong'",
                                            (tid,))]
    # clones, backups and worktrees of the same repo share commits: they are the same project
    for r in list(roots):
        for (other,) in con.execute("SELECT DISTINCT b.repo FROM commits a JOIN commits b ON a.sha = b.sha "
                                    "WHERE lower(a.repo) = lower(?) AND b.repo != a.repo", (r,)):
            if other.lower() not in (x.lower() for x in roots):
                roots.append(other)
    # worktrees and copies named after the project (.claude-worktrees\<project>\<branch>)
    strong = {n.lower() for n in names if len(n) >= 4}
    for (repo,) in con.execute("SELECT DISTINCT repo FROM commits").fetchall():
        parts = {x.lower() for x in repo.split("\\")}
        if parts & strong and repo.lower() not in (x.lower() for x in roots):
            roots.append(repo)
    out = {"roots": roots, "names": sorted(set(names))}
    cm = [con.execute("SELECT min(t), max(t), count(*) FROM commits WHERE lower(repo) = lower(?)", (r,)).fetchone()
          for r in roots]
    cm = [c for c in cm if c[2]]
    if cm:
        a = min(c[0] for c in cm)
        first = con.execute("SELECT subject, repo FROM commits WHERE t = ?", (a,)).fetchone()
        out["git"] = {"first": show(a), "first_commit": first[0], "last": show(max(c[1] for c in cm)),
                      "commits": sum(c[2] for c in cm)}
    own = []
    for r in roots:
        for path, cat, ext, mt, fp in con.execute(
                "SELECT path, category, ext, mtime_ns, fp FROM files WHERE path LIKE ? AND status != 'missing'",
                (r.rstrip("\\") + "\\%",)):
            if cat in SOURCE_CATS and own_file(path, cat, ext):
                own.append((mt, path, fp))
    if own:
        own.sort()
        # a file with exact copies in 3+ places is a library or template, not something he wrote then
        def common(fp):
            return fp and con.execute("SELECT count(*) FROM files WHERE fp = ? AND status != 'missing'",
                                      (fp,)).fetchone()[0] >= 3
        mine_ = [o for o in own if not common(o[2])] or own
        out["files"] = {"first": show(int(mine_[0][0] / 1e9)), "first_file": mine_[0][1],
                        "last": show(int(mine_[-1][0] / 1e9)), "own_files": len(mine_)}
    if names:
        fq = " OR ".join('"' + n.replace('"', "") + '"' for n in names)
        rows = con.execute("SELECT e.t, e.label FROM chunks_fts f JOIN chunks c ON c.id = f.rowid "
                           "JOIN events e ON e.kind = 'chat' AND e.file_id = c.file_id AND e.ref = CAST(c.page AS TEXT) "
                           "WHERE chunks_fts MATCH ? ORDER BY e.t LIMIT 1", (fq,)).fetchall()
        last = con.execute("SELECT max(e.t) FROM chunks_fts f JOIN chunks c ON c.id = f.rowid "
                           "JOIN events e ON e.kind = 'chat' AND e.file_id = c.file_id AND e.ref = CAST(c.page AS TEXT) "
                           "WHERE chunks_fts MATCH ?", (fq,)).fetchone()[0]
        if rows:
            out["chats"] = {"first": show(rows[0][0]), "first_chat": rows[0][1], "last": show(last)}
    return out


# ---- one call for the MCP tool -----------------------------------------------------------
def things_named(con, words):
    """Thing ids whose strong/medium names match the words (exact name first, then any word)."""
    rows = con.execute("SELECT DISTINCT thing_id FROM thing_names WHERE lower(name) = lower(?) AND strength != 'weak'",
                       (words.strip(),)).fetchall()
    if rows:
        return [r[0] for r in rows]
    toks = [t for t in re.findall(r"\w+", words) if len(t) > 1]
    if not toks:
        return []
    fq = " OR ".join(f'"{t}"' for t in toks)
    return [r[0] for r in con.execute("SELECT rowid FROM things_fts WHERE things_fts MATCH ? ORDER BY bm25(things_fts) "
                                      "LIMIT 3", (fq,))]


def ask(con, around="", direction="after", hours=72, project="", search_fn=None, limit=15, anchors=3, only=""):
    """around = a date ('2026-01-15', '15.01.2026 19:00') or words that find the moment ('reading the WRO rules').
    project = restrict to one project's files and commits; alone (no around) it gives the project's first/last dates."""
    from .private import mask
    out = {}
    root = None
    if project:
        tids = things_named(con, project)
        if not tids:
            return {"error": f"no project called '{project}' in the names table"}
        out["project"] = span(con, tids)
        root = (out["project"]["roots"] or [None])[0]
        if not around:
            return out
    t0 = parse_when(around) if around else None
    if t0 is not None:
        out["moments"] = [{"anchor": {"when": show(t0), "from": "the date you gave"},
                           direction: neighbourhood(con, t0, direction, hours, limit, root, only=only)}]
        return _mask(out, mask)
    if not search_fn:
        return {"error": "no search available to find that moment"}
    res = search_fn(around)
    moments, seen = [], set()
    files = [r for r in res if r.get("id")]
    good = [r for r in files if r.get("confidence") in ("high", "medium")] or files[:1]
    for r in good:
        g, span_ = file_burst(con, r["id"])
        loose = g == r.get("path") or g == con.execute("SELECT path FROM files WHERE id = ?", (r["id"],)).fetchone()[0]
        key = (ntpath.dirname(g) if loose else g, span_[0]) if g else None
        if g is None or key in seen:
            continue
        seen.add(key)               # files of one download batch are one moment
        t, how = anchor_time(con, r["id"])
        start = max(t, span_[1]) if direction == "after" else min(t, span_[0])
        moments.append({"anchor": {"when": show(start), "from": f"{how}: {r['path']}",
                                   "confidence": r.get("confidence")},
                        direction: neighbourhood(con, start, direction, hours, limit, root, skip_group=g,
                                                    only=only)})
        if len(moments) >= anchors:
            break
    if not moments:
        return {"error": "nothing found for that moment; give a date instead"}
    out["moments"] = moments
    if len(moments) > 1:
        out["note"] = ("several moments fit; each is listed with what came " + direction +
                       " it. Say which one if it matters.")
    return _mask(out, mask)


def _mask(o, mask):
    if isinstance(o, dict):
        return {k: _mask(v, mask) for k, v in o.items()}
    if isinstance(o, list):
        return [_mask(v, mask) for v in o]
    return mask(o) if isinstance(o, str) else o
