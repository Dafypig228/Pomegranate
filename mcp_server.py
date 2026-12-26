"""
Pomegranate MCP server (step 2c): lets Claude search this laptop.

Tools:
  search          keyword + meaning search; private files come back as a safe summary only
  timeline        what happened right after / before a moment; a project's first and last dates
  versions        every version of one file (copies, git, Claude Code backups), "before I added X"
  read            text of a normal file / PDF page (ИИН, card numbers masked)
  file_info       size, dates, project, identical copies
  open_on_screen  opens a file on this laptop for YOU to see; nothing is sent to Claude
  open_private    full text of a private file - set this tool to "always ask" in Claude
  run_script      run one of Pomegranate's own scripts on this laptop (whitelist only)
  job_status      progress of a script started in the background
  pip_install     install one of a few known packages Pomegranate needs

Register in Claude Desktop (Settings -> Developer -> Edit Config):
  "mcpServers": { "pomegranate": { "command": "python",
                                   "args": ["D:\\\\Pomegranate\\\\mcp_server.py"] } }
"""

import json
import os
import sqlite3
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastmcp import FastMCP

from pom import vectors
from pom.db import connect
from pom.private import mask
from pom.search import search as _search
from pom.worker import EmbedProxy, RerankProxy, SiglipProxy, Worker

MAX_READ = 6000
mcp = FastMCP("pomegranate", instructions=(
    "Search and read files on the user's laptop. Results marked 'private' (ID documents, receipts, "
    "card numbers) only carry a safe summary: never guess their contents. To show such a file, prefer "
    "open_on_screen (the user sees it, nothing is sent). Use open_private only when the user clearly "
    "wants you to read it. Use the 'id' from search results when calling other tools."))

_state = {"vindex": None, "vparts": 0, "iindex": None, "iparts": 0}
# the models live in worker processes (pom/worker.py): they quit after 10 min without a search and give
# all their memory back; this server keeps only the vectors (~0.5 GB)
_cpu = Worker("cpu")      # bge-m3 for questions, SigLIP 2 for find_picture
_gpu = Worker("gpu")      # the reranker on the card
_lock = threading.Lock()
_ilock = threading.Lock()


def _db():
    con = connect()
    con.row_factory = sqlite3.Row
    return con


def _meaning():
    """bge-m3 (in the cpu worker; on the CPU one query is fast, and the GPU stays free for indexing jobs)
    + text vectors, reloaded when an indexing run added new parts."""
    with _lock:
        n = len(vectors.parts())
        if n and n != _state["vparts"]:
            _state["vindex"] = vectors.Index()
            _state["vparts"] = n
    return (EmbedProxy(_cpu) if n else None), _state["vindex"]


def _pictures():
    """SigLIP 2 (CPU) + picture vectors, same idea as _meaning()."""
    from pom import config as C
    with _ilock:
        n = len(vectors.parts(C.IMAGE_VEC_DIR))
        if n and n != _state["iparts"]:
            _state["iindex"] = vectors.Index(C.IMAGE_VEC_DIR, dim=768)
            _state["iparts"] = n
    return (SiglipProxy(_cpu) if n else None), _state["iindex"]


def _file(con, file_id):
    f = con.execute("SELECT * FROM files WHERE id=?", (file_id,)).fetchone()
    if f is None:
        raise ValueError(f"no file with id {file_id}")
    return f


# scripts that use the GPU: while one runs, search skips the reranker so the job keeps the card
GPU_SCRIPTS = {"embed_index", "embed_test", "ocr_index", "ocr_test", "image_index", "vlm_test", "ws_ask",
               "gpu_soak", "gpu_check", "gpu_check2", "eval_run", "things_build", "name_index"}
_rlock = threading.Lock()


def _gpu_busy() -> bool:
    if not JOBS.exists():
        return False
    for pf in JOBS.glob("*.pid"):
        if pf.stem.rsplit("_", 2)[0] in GPU_SCRIPTS:
            if _job_alive(pf):
                return True
    return False


def _job_alive(pid_file) -> bool | None:
    """Is the job of this .pid file still running? Windows reuses process numbers, so an old .pid file can
    point at an unrelated process (for example a search worker): it only counts if that process started
    when the file was written."""
    try:
        pid = int(pid_file.read_text())
    except (ValueError, OSError):
        return False
    alive = _pid_alive(pid)
    if not alive:
        return alive
    try:
        import psutil
        return abs(psutil.Process(pid).create_time() - pid_file.stat().st_mtime) < 30
    except Exception:
        return alive


def _unload_reranker():
    """Ends the gpu worker: the card and all the memory it held are free again."""
    _gpu.stop()


def _reranker():
    """bge-reranker-v2-m3 on the GPU, in the gpu worker (12 s per search on the CPU: too slow). None while a
    GPU job runs or when the card has no room; search then falls back to the fused keyword + meaning order."""
    if _gpu_busy():
        _unload_reranker()
        return None
    with _rlock:
        try:
            return RerankProxy(_gpu) if _gpu.call("load", "rr") == [True] else None
        except Exception:
            return None


def _warm_cpu():
    try:
        _cpu.call("load", "emb")
    except Exception:
        pass


def search(query: str, limit: int = 10, deep: bool = False) -> list[dict]:
    """Search the laptop's files by content, file name and meaning (Russian, Kazakh, English, code).
    Describe what you're looking for in natural words; exact names and numbers also work.
    Results carry `score` (0..1) and `confidence` (high / medium / low) when the reranker ran.
    If every result is "low", the thing is probably not on the laptop: say so instead of guessing.
    Results come sorted by how well they fit. When several score close to the top, several files fit the
    request: list them in that order (with what tells them apart) instead of picking one.
    deep=True reads 2.5x more candidates (slower, ~5 s): use it when the first try missed."""
    con = _db()
    emb, vindex = _meaning()
    if emb is not None and not _cpu.alive():        # after a pause: both workers start at the same time
        threading.Thread(target=_warm_cpu, daemon=True).start()
    rr = _reranker()
    res = _search(query, limit=min(limit, 25), safe=True, con=con, embedder=emb, vindex=vindex,
                  reranker=rr, deep=deep)
    for r in res:                                   # add ids so other tools can refer to files
        r["id"] = r.pop("_id", None)
    return res


def teach(names: list[str], folder: str = "", kind: str = "project", about: str = "") -> dict:
    """Teach Pomegranate other names for a thing, from the user's own words in chat
    (e.g. names=["Пекин", "Beijing"], folder="C:\\...\\CAVESAT.pdf" or a project folder; about = one line).
    Only use names the user said or confirmed. Rebuilds the names table in the background (~40 s)."""
    import json as _json
    p = HERE / "data" / "names.json"
    data = _json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    root = folder.rstrip("\\") or None
    for e in data:
        if root and (e.get("root") or "").lower() == root.lower():
            e["names"] = sorted(set(e["names"]) | set(names), key=str.lower)
            if about:
                e["descr"] = about
            break
    else:
        data.append({"names": names, "root": root, "kind": kind, "descr": about or None, "source": "taught"})
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(_json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    job = run_script("things_build", background=True) if "things_build" in _allow("scripts") else {}
    return {"saved": names, "folder": root, "rebuild": job.get("job")}


def _timeline_ready(con):
    return con.execute("SELECT 1 FROM sqlite_master WHERE name = 'events'").fetchone() is not None


def timeline(around: str = "", direction: str = "after", hours: int = 72, project: str = "",
             only: str = "") -> dict:
    """What happened right after / before a moment, or a project's first and last dates.
    around: a date ("2026-01-15", "15.01.2026 19:00") or words that find the moment ("the WRO rules"):
      it is searched, and each fitting file's time (when it was last opened, else when it arrived) is a moment.
    direction: "after", "before" or "around". hours: how far to look (empty -> the next things after the gap).
    project: limit to one project's files and commits; given alone it returns the project's first and last
      dates from git, its own files and chats ("when did I start Tiramisu"): say which source each date is from.
    only: "downloads", "files", "commits", "chats" or "opened" ("what I downloaded right after X" -> downloads).
    Several moments can fit (two WRO rule sets): list each with what followed, don't pick one silently."""
    from pom import timeline as T
    con = _db()
    if not _timeline_ready(con):
        return {"error": "the timeline is not built yet: run_script('timeline_build')"}

    def find(q):
        return search(q, limit=6)
    return T.ask(con, around=around, direction=direction, hours=min(hours, 24 * 60), project=project,
                 search_fn=find, only=only)


def versions(file_id: int, word: str = "", show: str = "") -> list[dict] | dict:
    """Every version of one file, oldest first: copies with the same name, git commits that changed it,
    Claude Code backups taken before an edit. word="wind": each version says whether it contains the word, and
    the last version before the word appears is marked "answer" ("lily.html before I added the wind").
    show="<sha>": the text of that git version (masked, first 6000 characters)."""
    from pom import timeline as T
    con = _db()
    if not _timeline_ready(con):
        return {"error": "the timeline is not built yet: run_script('timeline_build')"}
    row = con.execute("SELECT path, private_type FROM files WHERE id = ?", (file_id,)).fetchone()
    if not row:
        return {"error": "no such file id"}
    if row["private_type"]:
        return {"error": "private file: versions are not read"}
    if show:
        repo = T.repo_of(con, row["path"])
        if not repo:
            return {"error": "this file is not in a git repo"}
        return {"sha": show, "text": mask(T.version_text(con, repo, show, row["path"])[:MAX_READ])}

    def read_text(fid):
        r = con.execute("SELECT path, private_type FROM files WHERE id = ?", (fid,)).fetchone()
        if not r or r["private_type"]:
            return None
        with open(r["path"], encoding="utf-8", errors="replace") as f:
            return f.read(2_000_000)
    out = T.versions(con, file_id, word=word or None, read_text=read_text)
    for v in out:
        for k in ("path", "backup", "repo"):
            if k in v:
                v[k] = mask(v[k])
    return out


def find_picture(query: str, limit: int = 8) -> list[dict]:
    """Find photos, screenshots, scans and pictures/diagrams inside PDF pages by describing what
    they show (e.g. "foggy forest scene", "photo of a robot on a table", "graph with red bars").
    Returns files with the page and the spot where the match is. Use show_picture(visual) to look."""
    from pom.imagesearch import find
    sig, index = _pictures()
    if index is None:
        return [{"error": "the picture index is empty: run image_index first"}]
    return find(query, _db(), sig, index, limit=min(limit, 25))


def show_picture(visual: int):
    """Show the matched picture / page region from find_picture (a small JPEG), so you can check it.
    Private files (ID documents, receipts) are never sent: use open_on_screen for those."""
    from fastmcp.utilities.types import Image
    from pom.imagesearch import render
    data = render(_db(), visual)
    if data is None:
        return "private file: not sent. Use open_on_screen so the user sees it."
    return Image(data=data, format="jpeg")


def read(file_id: int, page: int | None = None) -> dict:
    """Read the text of a file found by search (for PDFs pass the page number).
    Not for private files: use open_on_screen or open_private for those."""
    con = _db()
    f = _file(con, file_id)
    if f["private_type"]:
        return {"error": "private file", "summary": json.loads(f["private_summary"] or "{}"),
                "hint": "use open_on_screen, or open_private if the user asked you to read it"}
    q = "SELECT t.text FROM chunks c JOIN chunks_fts t ON t.rowid = c.id WHERE c.file_id=?"
    args = [file_id]
    if page is not None:
        q += " AND c.page=?"
        args.append(page)
    text = "\n".join(r[0] for r in con.execute(q + " ORDER BY c.page, c.ord", args))
    more = len(text) > MAX_READ
    return {"path": mask(f["path"]), "page": page, "text": mask(text[:MAX_READ]), "truncated": more}


def file_info(file_id: int) -> dict:
    """Size, modified date, project folder and identical copies of a file."""
    import datetime
    con = _db()
    f = _file(con, file_id)
    copies = [mask(r[0]) for r in con.execute(
        "SELECT path FROM files WHERE fp=? AND size=? AND id!=? AND status!='missing'",
        (f["fp"], f["size"], file_id))] if f["fp"] else []
    return {"path": mask(f["path"]), "size_mb": round(f["size"] / 1e6, 2),
            "modified": datetime.datetime.fromtimestamp(f["mtime_ns"] / 1e9).isoformat(timespec="minutes"),
            "category": f["category"], "project": f["project"] and mask(f["project"]),
            "online_only": bool(f["cloud_only"]), "identical_copies": copies,
            "private": json.loads(f["private_summary"]) if f["private_type"] else None}


def open_on_screen(file_id: int) -> str:
    """Open a file on the user's laptop in its normal app, so the USER can see it.
    Nothing about its contents is sent back. Good for private files."""
    f = _file(_db(), file_id)
    os.startfile(f["path"])          # Windows only
    return "opened on the laptop screen"


def open_private(file_id: int, page: int | None = None) -> dict:
    """Read the FULL text of a private file (ID document, receipt). Only when the user clearly
    asked you to read it. The user approves every call."""
    con = _db()
    f = _file(con, file_id)
    q = "SELECT t.text FROM chunks c JOIN chunks_fts t ON t.rowid = c.id WHERE c.file_id=?"
    args = [file_id]
    if page is not None:
        q += " AND c.page=?"
        args.append(page)
    text = "\n".join(r[0] for r in con.execute(q + " ORDER BY c.page, c.ord", args))
    return {"path": f["path"], "text": text[:MAX_READ], "truncated": len(text) > MAX_READ}


# ---------------------------------------------------------------- running Pomegranate's own scripts
import subprocess
import time as _time

HERE = Path(__file__).resolve().parent
JOBS = HERE / "reports" / "jobs"
ALLOW_FILE = HERE / "allowlist.json"      # edited without restarting Claude Desktop
DEFAULT_ALLOW = {
    "scripts": ["scan", "index_text", "embed_index", "ocr_test", "embed_test", "crop_check", "scan_report",
                "speed_test", "gpu_check", "gpu_check2", "gpu_soak", "search"],
    "packages": ["rapidocr", "onnxruntime-gpu", "onnxruntime", "pytesseract", "fastmcp", "hf_xet",
                 "pillow-heif", "rawpy", "psutil"],
}


def _allow(kind):
    try:
        return set(json.loads(ALLOW_FILE.read_text(encoding="utf-8"))[kind])
    except Exception:
        return set(DEFAULT_ALLOW[kind])
FOREGROUND_TIMEOUT = 150
_jobs = {}


def _tail(text, n=4000):
    return text if len(text) <= n else "…" + text[-n:]


def _clean(text: str) -> str:
    text = text.replace("\x00", "").replace("\r", "\n")       # some libraries write UTF-16
    return "\n".join(l for l in text.splitlines() if "onnxruntime::" not in l and "\x1b[" not in l)


def run_script(name: str, args: list[str] | None = None, background: bool = False) -> dict:
    """Run a Pomegranate script (e.g. "scan", "index_text", "ocr_test") with the laptop's own
    Python and GPU. Short tasks: background=False (waits up to 150 s, returns the output).
    Long tasks (indexing, embedding, OCR): background=True, then check with job_status."""
    scripts = _allow("scripts")
    if name not in scripts:
        return {"error": f"not allowed: {name}", "allowed": sorted(scripts)}
    if name in GPU_SCRIPTS:
        _unload_reranker()                          # give the job the whole card
    cmd = [sys.executable, str(HERE / f"{name}.py"), *(args or [])]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    if background:
        JOBS.mkdir(parents=True, exist_ok=True)
        job = f"{name}_{_time.strftime('%m%d_%H%M%S')}"
        log = open(JOBS / f"{job}.log", "w", encoding="utf-8")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        try:   # leave Claude Desktop's job object, so a restart of the app doesn't kill the job
            proc = subprocess.Popen(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, env=env,
                                    creationflags=flags | getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0))
        except OSError:
            proc = subprocess.Popen(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, env=env,
                                    creationflags=flags)
        _jobs[job] = proc
        (JOBS / f"{job}.pid").write_text(str(proc.pid))
        return {"job": job, "log": str(JOBS / f"{job}.log")}
    try:
        r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=FOREGROUND_TIMEOUT, env=env,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return {"exit_code": r.returncode, "output": _tail(_clean(r.stdout + r.stderr))}
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        return {"error": f"still running after {FOREGROUND_TIMEOUT}s and was stopped; use background=True",
                "output": _tail(out)}


def _pid_alive(pid: int) -> bool | None:
    if os.name != "nt":
        return None
    import ctypes
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    ok = k.GetExitCodeProcess(h, ctypes.byref(code))
    k.CloseHandle(h)
    return bool(ok) and code.value == 259          # STILL_ACTIVE


def job_status(job: str = "") -> dict:
    """Progress of background jobs: running or finished, exit code, last lines of the log.
    Without a job name: lists all jobs."""
    if not job:
        return {"jobs": sorted(p.stem for p in JOBS.glob("*.log"))} if JOBS.exists() else {"jobs": []}
    log = JOBS / f"{job}.log"
    if not log.exists():
        return {"error": f"no job {job}"}
    proc = _jobs.get(job)
    if proc is not None:
        state = "running" if proc.poll() is None else f"finished, exit code {proc.returncode}"
    else:
        pid_file = JOBS / f"{job}.pid"
        alive = _job_alive(pid_file) if pid_file.exists() else None
        idle = int(_time.time() - log.stat().st_mtime)
        state = {True: "running", False: "stopped"}.get(alive, "unknown") + f" (log last written {idle} s ago)"
    text = _clean(log.read_bytes().replace(b"\x00", b"").decode("utf-8", "replace"))
    return {"job": job, "state": state, "log_tail": _tail(text, 3000)}


def stop_job(job: str) -> dict:
    """Stop a running background job (and its worker processes). It can be resumed later by
    running the same script again: finished work is kept."""
    pid_file = JOBS / f"{job}.pid"
    if not pid_file.exists():
        return {"error": f"no job {job}"}
    if _job_alive(pid_file) is False:
        return {"job": job, "output": "not running (nothing was stopped)"}
    pid = int(pid_file.read_text())
    r = subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace",
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return {"job": job, "output": (r.stdout + r.stderr).strip()[-500:]}


def pip_install(package: str) -> dict:
    """Install one package Pomegranate needs (only a fixed list is allowed)."""
    packages = _allow("packages")
    if package not in packages:
        return {"error": f"not allowed: {package}", "allowed": sorted(packages)}
    r = subprocess.run([sys.executable, "-m", "pip", "install", package], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=600,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return {"exit_code": r.returncode, "output": _tail(r.stdout + r.stderr, 2000)}


for fn in (search, teach, timeline, versions, find_picture, show_picture, read, file_info, open_on_screen, open_private, run_script, job_status, stop_job, pip_install):
    mcp.tool(fn)

if __name__ == "__main__":
    # only the vectors are loaded at start. The model workers start with the first search (~20 s once):
    # Claude Desktop can run two copies of this server, and a copy nobody searches with should cost ~0.5 GB, not 9
    threading.Thread(target=lambda: (_meaning(), _pictures()), daemon=True).start()
    mcp.run()
