"""
Read-only look at where "when" information lives on this laptop. Changes nothing.
    python timeline_probe.py git <repo folder> [file inside it]   git present? first/last commits, file history
    python timeline_probe.py recent [word]                        Windows "Recent" shortcuts (when files were opened)
    python timeline_probe.py backups                              Claude Code's file backups (.claude\\file-history)
    python timeline_probe.py born <file> [file ...]               created vs modified time
"""
import datetime as dt
import os
import shutil
import subprocess
import sys
from pathlib import Path


def t(sec):
    return dt.datetime.fromtimestamp(sec).strftime("%Y-%m-%d %H:%M")


def git(repo, *args):
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=60)
    return (r.stdout or r.stderr).strip()


def cmd_git(repo, file=None):
    exe = shutil.which("git")
    print("git on PATH:", exe)
    repo = Path(repo)
    print(".git here:", (repo / ".git").exists(), "| is file (worktree link):", (repo / ".git").is_file())
    if not exe:
        return
    print("commits:", git(repo, "rev-list", "--all", "--count"))
    print("first 5:")
    print("\n".join(git(repo, "log", "--all", "--reverse", "--date=format:%Y-%m-%d %H:%M",
                         "--format=%ad  %s").splitlines()[:5]))
    print("last 5:")
    print(git(repo, "log", "--all", "-n", "5", "--date=format:%Y-%m-%d %H:%M", "--format=%ad  %s"))
    if file:
        print(f"history of {file}:")
        print(git(repo, "log", "--all", "--follow", "--date=format:%Y-%m-%d %H:%M", "--format=%h %ad  %s",
                  "--", file)[:3000])


def cmd_recent(word=None):
    rec = Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Recent"
    items = sorted((p for p in rec.glob("*.lnk")), key=lambda p: p.stat().st_mtime)
    print(rec, "shortcuts:", len(items))
    if items:
        print("oldest:", t(items[0].stat().st_mtime), "| newest:", t(items[-1].stat().st_mtime))
    show = [p for p in items if word and word.lower() in p.name.lower()] if word else items[-15:]
    for p in show[:30]:
        print(" ", t(p.stat().st_mtime), p.name)
    if word and show:
        hit = show[-1].stat().st_mtime
        print("opened within 2 h after the last match:")
        for p in items:
            if hit < p.stat().st_mtime <= hit + 7200:
                print("  ", t(p.stat().st_mtime), p.name)


def cmd_backups():
    fh = Path.home() / ".claude" / "file-history"
    print(fh, "exists:", fh.exists())
    if not fh.exists():
        return
    for d in sorted(fh.iterdir()):
        files = list(d.iterdir()) if d.is_dir() else []
        print(" ", d.name, len(files), "files")
        for f in sorted(files, key=lambda f: f.stat().st_mtime)[:6]:
            head = f.read_bytes()[:80].decode("utf-8", "replace").replace("\n", " ")
            print("     ", t(f.stat().st_mtime), f.stat().st_size, f.name, "|", head)


def cmd_snapshots():
    """Which Claude Code sessions record file backups, and what a record looks like."""
    import json
    proj = Path.home() / ".claude" / "projects"
    for f in proj.rglob("*.jsonl"):
        n, shown = 0, False
        with open(f, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if "trackedFileBackups" not in line:
                    continue
                e = json.loads(line)
                tb = (e.get("snapshot") or {}).get("trackedFileBackups") or {}
                if tb:
                    n += 1
                    if not shown:
                        k, v = next(iter(tb.items()))
                        print(f, "\n   ", json.dumps(e)[:200], "\n    example:", k, v)
                        shown = True
        if n:
            print("    snapshots with files:", n)


def cmd_born(files):
    for f in files:
        st = os.stat(f)
        born = getattr(st, "st_birthtime", st.st_ctime)
        print(f"created {t(born)}  modified {t(st.st_mtime)}  {f}")


def main():
    mode = sys.argv[1]
    if mode == "git":
        cmd_git(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    elif mode == "recent":
        cmd_recent(sys.argv[2] if len(sys.argv) > 2 else None)
    elif mode == "backups":
        cmd_backups()
    elif mode == "snapshots":
        cmd_snapshots()
    elif mode == "born":
        cmd_born(sys.argv[2:])


if __name__ == "__main__":
    main()
