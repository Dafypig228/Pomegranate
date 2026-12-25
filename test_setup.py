"""
Fill the test folder (D:\\Pomegranate\\testset) with copies of real files, so new methods are proven
there before they touch the real index. Copies keep their real path under a drive letter folder:
    C:\\Загрузки\\x.pdf -> testset\\C\\Загрузки\\x.pdf
What goes in: every answer file of the test sets, the Telegram exports, a few Claude Code sessions,
a few project folders, and ~600 random files of yours as distractors. Never private files, never program files.
    python test_setup.py            copy (skips files already there)
    python test_setup.py --list     only print what would be copied
    python test_setup.py --reset    delete the test database and test vectors (the copies stay)
    python test_setup.py --videos   add 8 small videos of yours (for the gallery test)
    python test_setup.py --history  add the "when" sources: git history of repos the test files belong to
                                    (a clone into testset\\...\\.git), Windows Recent shortcuts,
                                    Claude Code file backups and the sessions that list them
Then:  scan.py --test, index_text.py --test, ocr_index.py --test, embed_index.py --test,
       things_build.py --test, eval_run.py working hard --test --rerank
"""
import json
import os
import random
import shutil
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pom import config as C

MAX_FILE = 60 * 2**20
PER_PATTERN = 30
PROJECT_FILES = 400
DISTRACTORS = {"pdf": 150, "image": 150, "office": 80, "code": 120, "text": 100}
USER_PARTS = ["\\загрузки\\", "\\onedrive\\", "\\documents\\", "\\desktop\\", "\\рабочий стол\\", "\\source\\repos\\"]
JUNK = ["\\node_modules\\", "\\site-packages\\", "\\.git\\", "\\library\\", "\\build\\", "\\packages\\",
        "\\.venv\\", "\\venv\\", "\\pomegranate\\", "\\.vscode\\", "\\.cursor\\", "\\appdata\\"]


def main_db():
    return sqlite3.connect(f"file:{C.HOME / 'data' / 'pomegranate.db'}?mode=ro", uri=True)


def ok(path, size, priv):
    p = path.lower()
    return (not priv and (size or 0) <= MAX_FILE and not C.program_junk(path) and not any(j in p for j in JUNK))


def answers():
    out = []
    for name in ("working", "heldout", "hard"):
        f = C.HOME / "tests" / f"{name}.jsonl"
        if f.exists():
            for line in open(f, encoding="utf-8"):
                if line.strip():
                    out += json.loads(line)["answers"]
    return out


def reset():
    for p in (C.HOME / "data" / "test.db", C.HOME / "data" / "test.db-wal", C.HOME / "data" / "test.db-shm"):
        if p.exists():
            p.unlink()
    for d in ("test_vectors", "test_image_vectors"):
        if (C.HOME / "data" / d).exists():
            shutil.rmtree(C.HOME / "data" / d)
    print("test database and test vectors deleted")


def videos():
    con = main_db()
    pick = json.load(open(C.TEST_FILES / "_manifest.json", encoding="utf-8"))
    rows = [r for r in con.execute(
        "SELECT path, size, private_type FROM files WHERE status != 'missing' AND cloud_only = 0 "
        "AND category = 'video' AND size BETWEEN 1000000 AND 60000000 ORDER BY path").fetchall()
        if ok(*r) and os.path.exists(r[0])]
    random.seed(11)
    random.shuffle(rows)
    n = 0
    for path, size, priv in rows[:8]:
        dst = C.to_test_path(path)
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(path, dst)
        pick[path] = "video"
        n += 1
        print("video:", path, f"{size / 2**20:.0f} MB")
    with open(C.TEST_FILES / "_manifest.json", "w", encoding="utf-8") as f:
        json.dump(pick, f, ensure_ascii=False, indent=0)
    print(f"{n} videos in the test folder")


def history():
    import subprocess
    from pathlib import Path
    pick = json.load(open(C.TEST_FILES / "_manifest.json", encoding="utf-8"))
    repos = set()
    for path in pick:
        d = os.path.dirname(path)
        while len(d) > 3:
            if os.path.exists(os.path.join(d, ".git")):
                repos.add(d)
                break
            d = os.path.dirname(d)
    for r in sorted(repos):
        dst = os.path.join(C.to_test_path(r), ".git")
        if os.path.exists(dst):
            print("git: already there", dst)
            continue
        # a bare clone holds the full history (branches, tags) and none of the working files
        out = subprocess.run(["git", "clone", "--bare", "--quiet", r, dst], capture_output=True, text=True)
        if out.returncode == 0:
            subprocess.run(["git", "--git-dir", dst, "config", "core.bare", "false"])
        print("git:", r, "->", dst, "ok" if out.returncode == 0 else out.stderr.strip()[:200])
    recent = Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Recent"
    n = 0
    for lnk in recent.glob("*.lnk"):
        dst = C.to_test_path(str(lnk))
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(lnk, dst)
            n += 1
    print(f"recent: {n} shortcuts copied")
    home = Path.home() / ".claude"
    n_s = n_b = 0
    for f in (home / "projects").rglob("*.jsonl"):
        with open(f, encoding="utf-8", errors="replace") as fh:
            if not any('"trackedFileBackups"' in line and '"backupFileName"' in line for line in fh):
                continue
        dst = C.to_test_path(str(f))
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(f, dst)
            n_s += 1
        bdir = home / "file-history" / f.stem
        if bdir.exists():
            for b in bdir.iterdir():
                bd = C.to_test_path(str(b))
                if not os.path.exists(bd):
                    os.makedirs(os.path.dirname(bd), exist_ok=True)
                    shutil.copy2(b, bd)
                    n_b += 1
    print(f"claude code: {n_s} sessions with backups, {n_b} backup files copied")


def main():
    old = C.HOME / "test_files"
    if old.exists() and not C.TEST_FILES.exists():
        old.rename(C.TEST_FILES)             # first version used this name
        print(f"renamed {old} -> {C.TEST_FILES}")
    if "--reset" in sys.argv:
        return reset()
    if "--history" in sys.argv:
        return history()
    if "--videos" in sys.argv:
        return videos()
    only_list = "--list" in sys.argv
    con = main_db()
    pick = {}                                    # path -> reason

    def add(rows, why, limit=None):
        n = 0
        for path, size, priv in rows:
            if limit and n >= limit:
                break
            if ok(path, size, priv) and path not in pick:
                pick[path] = why
                n += 1

    q = "SELECT path, size, private_type FROM files WHERE status != 'missing' AND cloud_only = 0 AND "
    for a in answers():                          # 1. test answers (a folder answer brings the project)
        like = a.replace("*", "%")
        lim = PROJECT_FILES if a.endswith("\\*") else PER_PATTERN
        add(con.execute(q + "path LIKE ? ORDER BY path", (like,)).fetchall(), "answer", lim)
    add(con.execute(q + "lower(path) LIKE '%chatexport%' AND (lower(name) = 'result.json' OR lower(name) LIKE "
                        "'messages%.html')").fetchall(), "telegram")
    add(con.execute(q + "lower(path) LIKE '%\\.claude\\projects\\%.jsonl'").fetchall(), "claude code", 4)
    for root in ("C:\\Загрузки\\lily-main", "C:\\Загрузки\\cloud_shreds", "E:\\f\\Загрузки\\Building"):
        add(con.execute(q + "path LIKE ?", (root + "\\%",)).fetchall(), "project", PROJECT_FILES)
    random.seed(7)
    for cat, k in DISTRACTORS.items():           # 4. distractors: the files answers have to beat
        rows = [r for r in con.execute(q + "category = ? AND level = 'full'", (cat,)).fetchall()
                if any(u in r[0].lower() for u in USER_PARTS)]
        random.shuffle(rows)
        add(rows, "distractor", k)

    total = 0
    from collections import Counter
    for path, why in pick.items():
        total += os.path.getsize(path) if os.path.exists(path) else 0
    print(f"{len(pick):,} files, {total / 2**20:,.0f} MB:", dict(Counter(pick.values())))
    if only_list:
        return
    copied = 0
    for path in pick:
        dst = C.to_test_path(path)
        if os.path.exists(dst) or not os.path.exists(path):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(path, dst)                  # keeps the file's dates
        copied += 1
    with open(C.TEST_FILES / "_manifest.json", "w", encoding="utf-8") as f:
        json.dump(pick, f, ensure_ascii=False, indent=0)
    print(f"copied {copied:,} new files into {C.TEST_FILES}")


if __name__ == "__main__":
    main()
