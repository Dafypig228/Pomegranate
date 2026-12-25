"""
Pomegranate step 1: scanner.

Walks the drives, sorts folders into levels, and keeps the database in sync:
  * new files                      -> added (status 'new')
  * same path, size/date changed   -> 'changed' (will be re-indexed)
  * file moved or renamed          -> same row, path updated, nothing re-indexed
  * file gone                      -> 'missing'
Moves are found by fingerprint (size + 64 KB from start, middle and end).
Online-only OneDrive/iCloud files are never opened: they're matched by
name + size + date instead.

Read-only on your files: it never moves, renames or deletes anything.

Run from D:\\Pomegranate:   python scan.py
"""

import hashlib
import os
import ntpath
import time
from collections import defaultdict

from . import config as C
from .db import connect

FILE_ATTRIBUTE_OFFLINE = 0x1000
FILE_ATTRIBUTE_RECALL_ON_OPEN = 0x40000
FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS = 0x400000
EXT_TO_CAT = {e: c for c, exts in C.CATEGORIES.items() for e in exts}


def norm(p):
    return os.path.normcase(os.path.normpath(p))


APPS_PATHS = {norm(p) for p in C.APPS_PATHS}
NAMES_PATHS = {norm(p) for p in C.NAMES_PATHS}
CHAT_PATHS = {norm(p) for p in C.CHAT_PATHS}
SKIP_PATHS = {norm(p) for p in C.SKIP_PATHS}


def is_cloud_only(st):
    a = getattr(st, "st_file_attributes", 0)
    return bool(a & (FILE_ATTRIBUTE_OFFLINE | FILE_ATTRIBUTE_RECALL_ON_OPEN | FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS))


def fingerprint(path, size):
    h = hashlib.blake2b(digest_size=16)
    h.update(size.to_bytes(8, "little"))
    with open(path, "rb") as f:
        h.update(f.read(C.FP_CHUNK))
        if size > 3 * C.FP_CHUNK:
            f.seek(size // 2)
            h.update(f.read(C.FP_CHUNK))
            f.seek(size - C.FP_CHUNK)
            h.update(f.read(C.FP_CHUNK))
        elif size > C.FP_CHUNK:
            h.update(f.read())
    return h.hexdigest()


def is_user_home(path):
    return os.path.basename(os.path.dirname(os.path.normpath(path))).lower() == "users"


def project_marker(d, entries):
    names = {e.name.lower() for e in entries}
    for m in C.PROJECT_MARKER_FILES:
        if m in names:
            return m
    for m in C.PROJECT_MARKER_DIRS:
        if m in names and not (m == ".git" and is_user_home(d)):
            return m
    for e in entries:
        x = os.path.splitext(e.name)[1].lower()
        if x in C.PROJECT_MARKER_EXTS:
            return x
    return None


def child_level(path, name, parent, engine_project):
    n, p = name.lower(), norm(path)
    if n in C.SKIP_NAMES or p in SKIP_PATHS or (engine_project and n in C.SKIP_IN_ENGINE_PROJECT):
        return "skip"
    if parent == "apps":
        return "apps"
    if n in C.APPS_NAMES or p in APPS_PATHS:
        return "apps"
    if any(p.endswith(os.path.normcase(x)) for x in C.CHAT_PATH_ENDINGS):
        return "chat"
    if parent in ("names", "chat"):
        return parent
    if n in C.CHAT_NAMES or p in CHAT_PATHS:
        return "chat"
    if n in C.NAMES_NAMES or p in NAMES_PATHS:
        return "names"
    return "full"


class Scan:
    def __init__(self, con, roots):
        self.con = con
        self.roots = roots
        cur = con.execute("INSERT INTO scans(started, roots) VALUES (?, ?)", (time.time(), ";".join(roots)))
        self.scan_id = cur.lastrowid
        # path -> (id, size, mtime_ns, fp, status, name)
        # only files under the roots scanned now: a partial scan, or a drive that is unplugged,
        # must not mark everything else as missing
        prefixes = tuple(ntpath.join(ntpath.normpath(r), "").lower() for r in roots)
        self.existing = {r[0]: r[1:] for r in con.execute(
            "SELECT path, id, size, mtime_ns, fp, status, name FROM files WHERE status != 'missing'")
            if r[0].lower().startswith(prefixes) or r[0].lower() in {p.rstrip("\\") for p in prefixes}}
        self.seen = set()
        self.new = []
        self.apps = defaultdict(lambda: [0, 0])
        self.projects = {}
        self.stats = defaultdict(int)
        self.pending = 0

    # ------------------------------------------------------------ walk
    def walk(self, root):
        stack = [(root, "full", None, None)]   # dir, level, app entry, project root
        while stack:
            d, level, app, project = stack.pop()
            try:
                with os.scandir(d) as it:
                    entries = list(it)
            except OSError:
                self.stats["dir_errors"] += 1
                continue

            engine = any(e.name.lower() == "projectsettings" or e.name.lower().endswith(".uproject")
                         for e in entries)
            if level == "full":
                m = project_marker(d, entries)
                if m and project is None:
                    project = d
                    self.projects[d] = m

            for e in entries:
                try:
                    if e.is_symlink() or (hasattr(e, "is_junction") and e.is_junction()):
                        continue
                    if e.is_dir(follow_symlinks=False):
                        lv = child_level(e.path, e.name, level, engine)
                        if lv == "skip":
                            continue
                        if lv == "apps":
                            if level != "apps":
                                a = e.path        # this folder is an app (or a container of apps)
                            elif app is not None and norm(d) == norm(app) and app_container(app):
                                a = e.path        # direct child of "Program Files" = one app
                            else:
                                a = app
                            stack.append((e.path, "apps", a, None))
                        else:
                            stack.append((e.path, lv, None, project))
                        continue
                    if not e.is_file(follow_symlinks=False) or e.name.lower() in C.SKIP_FILE_NAMES:
                        continue
                    st = e.stat(follow_symlinks=False)
                    if level == "apps":
                        self.apps[app][0] += 1
                        self.apps[app][1] += st.st_size
                        continue
                    self.file(e, st, d, level, project)
                except OSError:
                    self.stats["file_errors"] += 1

    def file(self, e, st, folder, level, project):
        self.stats["seen"] += 1
        if self.stats["seen"] % 50000 == 0:
            print(f"  ...{self.stats['seen']:,} files", flush=True)

        name = e.name
        for suf in C.JUNK_SUFFIXES:
            if name.lower().endswith(suf):
                name = name[: -len(suf)]
                break
        ext = os.path.splitext(name)[1].lower()
        if level == "full" and ext in C.NAMES_ONLY_EXTS:
            level = "names"
        cat = EXT_TO_CAT.get(ext, "unknown")
        size, mtime = st.st_size, st.st_mtime_ns
        cloud = is_cloud_only(st)
        path = e.path

        old = self.existing.get(path)
        if old and old[1] == size and old[2] == mtime:
            self.seen.add(old[0])
            fp = old[3]
            if fp is None and level == "full" and not cloud:
                try:                       # was locked last time: try again
                    fp = fingerprint(path, size)
                except OSError:
                    self.stats["fp_errors"] += 1
            self.con.execute("UPDATE files SET last_seen=?, level=?, category=?, project=?, fp=?, cloud_only=?"
                             " WHERE id=?", (self.scan_id, level, cat, project, fp, int(cloud), old[0]))
        else:
            fp = None
            if level == "full" and not cloud:
                try:
                    fp = fingerprint(path, size)
                except OSError:
                    self.stats["fp_errors"] += 1
            rec = dict(path=path, folder=folder, name=name, ext=ext, category=cat, level=level,
                       size=size, mtime_ns=mtime, fp=fp, cloud_only=int(cloud), project=project)
            if old:
                self.seen.add(old[0])
                status = "changed" if old[4] in ("indexed", "error") else old[4]
                self.con.execute(
                    "UPDATE files SET size=?, mtime_ns=?, fp=?, cloud_only=?, level=?, category=?, project=?,"
                    " status=?, last_seen=? WHERE id=?",
                    (size, mtime, fp, int(cloud), level, cat, project, status, self.scan_id, old[0]))
                self.stats["changed"] += 1
            else:
                self.new.append(rec)
        self.pending += 1
        if self.pending >= C.COMMIT_EVERY:
            self.con.commit()
            self.pending = 0

    # ------------------------------------------------------------ finish
    def finish(self):
        con, sid = self.con, self.scan_id
        missing = {pid: path for path, (pid, *_) in self.existing.items() if pid not in self.seen}
        # candidates for "this new file is that missing file, moved"
        by_fp, by_meta = {}, {}
        for pid, path in missing.items():
            _, size, mtime, fp, status, name = self.existing[path]
            if fp:
                by_fp.setdefault((fp, size), []).append(pid)
            by_meta.setdefault((name.lower(), size, mtime), []).append(pid)

        # pass 1: same content AND same file name (a moved file keeps its name)
        # pass 2: same content, new name (renamed)
        # pass 3: online-only files: same name + size + date
        def take(cands, name=None):
            """Remove and return the first candidate (optionally with the same name)."""
            for pid in cands:
                if name is None or self.existing[missing[pid]][5].lower() == name:
                    cands.remove(pid)
                    return pid
            return None

        matched = {}
        for rec in self.new:                                   # pass 1
            if rec["fp"]:
                pid = take(by_fp.get((rec["fp"], rec["size"]), []), rec["name"].lower())
                if pid is not None:
                    matched[id(rec)] = pid
        for rec in self.new:                                   # passes 2 and 3
            if id(rec) in matched:
                continue
            pid = take(by_fp.get((rec["fp"], rec["size"]), [])) if rec["fp"] else None
            if pid is None:
                pid = take(by_meta.get((rec["name"].lower(), rec["size"], rec["mtime_ns"]), []))
            if pid is not None:
                matched[id(rec)] = pid

        for rec in self.new:
            pid = matched.get(id(rec))
            if pid is not None:
                old_path = missing.pop(pid)
                con.execute(
                    "UPDATE files SET path=?, folder=?, name=?, ext=?, category=?, level=?, size=?, mtime_ns=?,"
                    " fp=COALESCE(?, fp), cloud_only=?, project=?, last_seen=? WHERE id=?",
                    (rec["path"], rec["folder"], rec["name"], rec["ext"], rec["category"], rec["level"],
                     rec["size"], rec["mtime_ns"], rec["fp"], rec["cloud_only"], rec["project"], sid, pid))
                con.execute("INSERT INTO moves VALUES (?, ?, ?, ?)", (pid, old_path, rec["path"], sid))
                self.stats["moved"] += 1
            else:
                con.execute(
                    "INSERT INTO files(path, folder, name, ext, category, level, size, mtime_ns, fp, cloud_only,"
                    " project, status, first_seen, last_seen) VALUES (?,?,?,?,?,?,?,?,?,?,?,'new',?,?)",
                    (rec["path"], rec["folder"], rec["name"], rec["ext"], rec["category"], rec["level"],
                     rec["size"], rec["mtime_ns"], rec["fp"], rec["cloud_only"], rec["project"], sid, sid))
                self.stats["added"] += 1

        for pid in missing:
            con.execute("UPDATE files SET status='missing' WHERE id=?", (pid,))
        self.stats["missing"] = len(missing)

        for path, (n, size) in self.apps.items():
            con.execute("INSERT INTO apps VALUES (?,?,?,?) ON CONFLICT(path) DO UPDATE SET"
                        " files=excluded.files, size=excluded.size, last_seen=excluded.last_seen",
                        (path, n, size, sid))
        for path, m in self.projects.items():
            con.execute("INSERT INTO projects VALUES (?,?,?) ON CONFLICT(path) DO UPDATE SET"
                        " marker=excluded.marker, last_seen=excluded.last_seen", (path, m, sid))

        s = self.stats
        con.execute("UPDATE scans SET finished=?, seen=?, added=?, changed=?, moved=?, missing=? WHERE id=?",
                    (time.time(), s["seen"], s["added"], s["changed"], s["moved"], s["missing"], sid))
        con.commit()
        return dict(s)


_containers = {n for n in C.APPS_NAMES}


def app_container(path):
    """'Program Files', 'steamapps' etc. hold many apps; each child = one app."""
    return os.path.basename(os.path.normpath(path)).lower() in _containers


def run(roots=None):
    roots = [r for r in (roots or C.ROOTS) if os.path.exists(r)]   # unplugged drives keep their files
    con = connect()
    t0 = time.time()
    scan = Scan(con, roots)
    for r in roots:
        if os.path.exists(r):
            print(f"Scanning {r} ...", flush=True)
            scan.walk(r)
        else:
            print(f"Skipping {r}: not found")
    s = scan.finish()
    print(f"\nScan #{scan.scan_id} done in {(time.time() - t0) / 60:.1f} min")
    print(f"  files seen {s.get('seen', 0):,} | new {s.get('added', 0):,} | changed {s.get('changed', 0):,}"
          f" | moved/renamed {s.get('moved', 0):,} | missing {s.get('missing', 0):,}")
    errs = s.get("dir_errors", 0) + s.get("file_errors", 0) + s.get("fp_errors", 0)
    if errs:
        print(f"  errors (no access, locked files): {errs:,}")
    return s
