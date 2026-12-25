"""
A gallery of your own videos and photos on this laptop, to look through (e.g. for stories). No AI, read-only:
it only reads frames and makes small previews into reports\\gallery (reports\\gallery_test with --test).
    python gallery_build.py                 videos + photos
    python gallery_build.py videos          videos only
    python gallery_build.py photos          photos only
    --limit=N   only the first N of each (for a quick check)
Videos: one sheet of 9 frames from across the video, with length, date, folder. Click opens the video.
Photos: a thumbnail per photo, newest month first. Screenshots and photos of documents go in their own
section at the end. Left out: private files, program/engine/game files, icons and textures, exact copies,
iCloud online-only files (they are on your phone).
Open reports\\gallery\\index.html in a browser.
"""
import datetime as dt
import html
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pom import config as C          # noqa: E402  (reads --test)

OUT = C.HOME / "reports" / ("gallery_test" if C.TEST else "gallery")
THUMBS = OUT / "t"
JUNK = ["\\unity\\", "\\program files", "\\adobe ", "blender-2.", "\\addons\\", "\\lib\\", "\\go\\",
        "\\packagemanager\\", "\\curseforge\\", "\\windows\\", "\\appdata\\", "meshroom", "\\node_modules\\",
        "\\library\\", "\\packages\\", "\\icons", "\\textures", "\\$sysreset", "\\site-packages\\",
        "\\.thumbnails\\", "\\bin\\", "\\obj\\", "\\samples~", "\\resources\\", "\\steamapps\\", "\\games\\",
        "\\assets\\", "\\.git\\", "\\build\\", "\\dist\\", "\\public\\", "\\static\\", "\\sprites",
        "\\materials\\", "\\6000.", "\\editor\\", "\\.claude\\", "_files\\", "\\docs\\", "\\doc\\",
        "\\explorer\\", "\\temp\\", "\\cache"]
SCREENSHOT_WORDS = ("скриншот", "screenshot", "снимок экрана", "screen shot", "ms-screenclip")
import re  # noqa: E402
PHONE_NAME = re.compile(r"^(img_|dsc|pxl_|whatsapp (image|video)|vid[-_]|mvimg|\d{8}_\d{6}|photo_\d{4}|video_\d{4})", re.I)
OBS_NAME = re.compile(r"^\d{4}-\d\d-\d\d \d\d-\d\d-\d\d")
SAVED_NAME = re.compile(r"(snapinsta|savefrom|ssstik|^download|y2mate|tiktok|reel|ig_|instagram)", re.I)
TEXTURE_NAME = re.compile(r"(_|\b)(normal|albedo|rough(ness)?|metal(lic)?|diffuse|height|ao|disp|spec(ular)?|"
                          r"basecolor|opacity|emissive|_n|_d)\.(png|jpe?g|tga|tiff?)$", re.I)
DOC_NAME = re.compile(r"^(page[_-]?\d+|scan|скан)", re.I)
SHEET_W, SHEET_H = 213, 120           # one frame on a video sheet
THUMB = 260


def own(path):
    p = path.lower()
    return not C.program_junk(path) and not any(j in p for j in JUNK)


def when(ns):
    return dt.datetime.fromtimestamp(ns / 1e9)


def rows(con, cats):
    q = ",".join("?" * len(cats))
    seen = set()
    for fid, path, name, size, mt, fp in con.execute(
            f"SELECT id, path, name, size, mtime_ns, fp FROM files WHERE status != 'missing' AND cloud_only = 0 "
            f"AND category IN ({q}) AND private_type IS NULL ORDER BY mtime_ns DESC", cats):
        if not own(path) or (fp and fp in seen) or not os.path.exists(path):
            continue
        if fp:
            seen.add(fp)
        yield fid, path, name, size, mt


# ---- videos -------------------------------------------------------------------------------
def video_sheet(path, dst):
    """9 frames from 5%..95% of the video in a 3x3 sheet. Returns length in seconds (or None)."""
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(path)
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    frames = []
    if cap.isOpened() and n > 0 and fps > 0:
        for k in range(9):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * (0.05 + 0.1125 * k)))
            ok, fr = cap.read()
            if ok:
                frames.append(fr)
    cap.release()
    length = n / fps if fps else None
    if len(frames) < 3 and shutil.which("ffmpeg"):
        frames, length = ffmpeg_frames(path)
    if not frames:
        return None, False
    tiles = []
    for fr in frames:
        h, w = fr.shape[:2]
        s = min(SHEET_W / w, SHEET_H / h)
        small = cv2.resize(fr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        tile = np.zeros((SHEET_H, SHEET_W, 3), np.uint8)
        y, x = (SHEET_H - small.shape[0]) // 2, (SHEET_W - small.shape[1]) // 2
        tile[y:y + small.shape[0], x:x + small.shape[1]] = small
        tiles.append(tile)
    while len(tiles) < 9:
        tiles.append(np.zeros((SHEET_H, SHEET_W, 3), np.uint8))
    sheet = np.vstack([np.hstack(tiles[r * 3:r * 3 + 3]) for r in range(3)])
    cv2.imwrite(str(dst), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return length, True


def ffmpeg_frames(path):
    """For videos OpenCV can't open: ask ffmpeg for the length, then 9 frames."""
    import cv2
    import numpy as np
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                           capture_output=True, text=True, timeout=30)
        length = float(r.stdout.strip())
    except Exception:
        return [], None
    frames = []
    for k in range(9):
        t = length * (0.05 + 0.1125 * k)
        r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1",
                            "-vf", "scale=426:-2", "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
                           capture_output=True, timeout=60)
        if r.stdout:
            fr = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR)
            if fr is not None:
                frames.append(fr)
    return frames, length


def do_videos(con, limit):
    out, t0, no_prev = [], time.time(), 0
    for i, (fid, path, name, size, mt) in enumerate(rows(con, ("video",))):
        if limit and i >= limit:
            break
        dst = THUMBS / f"v{fid}.jpg"
        length, ok = None, dst.exists()
        if not ok:
            try:
                length, ok = video_sheet(path, dst)
            except Exception as e:
                print("  could not read", name, type(e).__name__, flush=True)
        else:
            length = video_length(path)
        no_prev += not ok
        kind = ("screen" if OBS_NAME.match(name) else "saved" if SAVED_NAME.search(name) else "phone")
        out.append({"id": fid, "path": path, "name": name, "size": size, "t": when(mt), "len": length, "ok": ok,
                    "kind": kind})
        if (i + 1) % 25 == 0:
            print(f"  videos: {i + 1} done, {time.time() - t0:.0f} s", flush=True)
    print(f"videos: {len(out)} ({no_prev} without a preview), {time.time() - t0:.0f} s", flush=True)
    return out


def video_length(path):
    import cv2
    cap = cv2.VideoCapture(path)
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0, cap.get(cv2.CAP_PROP_FPS) or 0
    cap.release()
    return n / fps if fps else None


# ---- photos -------------------------------------------------------------------------------
def do_photos(con, limit):
    from PIL import Image, ImageOps
    try:
        from pillow_heif import register_heif_opener
        register_heif_opener()
    except ImportError:
        pass
    ocr_len = dict(con.execute("SELECT file_id, sum(length(text)) FROM ocr_text WHERE page = 0 GROUP BY file_id"))
    roots = [r[0].lower().rstrip("\\") + "\\" for r in con.execute(
        "SELECT root FROM things WHERE root IS NOT NULL AND kind = 'project'")]
    camera = {}
    out, t0, n = [], time.time(), 0
    for fid, path, name, size, mt in rows(con, ("image", "heic")):
        if limit and n >= limit:
            break
        if (size or 0) < 40_000 or name.lower().endswith((".svg", ".ico", ".gif", ".exr", ".hdr", ".tga", ".dds")):
            continue
        dst = THUMBS / f"p{fid}.jpg"
        cam = PHONE_NAME.match(name) is not None or name.lower().endswith((".heic", ".heif"))
        if not dst.exists() or not cam:
            try:
                with Image.open(path) as im:
                    if min(im.size) < 400:
                        continue                         # icons, sprites, small UI pieces
                    ex = im.getexif()
                    cam = cam or bool(ex.get(271) or ex.get(272) or ex.get_ifd(0x8769).get(36867))
                    if dst.exists():
                        raise StopIteration
                    im.draft("RGB", (THUMB * 2, THUMB * 2))
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    im.thumbnail((THUMB, THUMB))
                    im.save(dst, "JPEG", quality=78)
            except StopIteration:
                pass
            except Exception:
                continue
        low, lp = name.lower(), path.lower()
        if any(w in low for w in SCREENSHOT_WORDS) or "\\screenshots\\" in lp:
            kind = "screenshot"
        elif DOC_NAME.match(name) or ocr_len.get(fid, 0) > 250:
            kind = "document"
        elif cam:
            kind = "photo"
        elif TEXTURE_NAME.search(name) or any(lp.startswith(r) for r in roots):
            kind = "project"
        else:
            kind = "picture"
        out.append({"id": fid, "path": path, "name": name, "t": when(mt), "kind": kind})
        n += 1
        if n % 500 == 0:
            print(f"  photos: {n} done, {time.time() - t0:.0f} s", flush=True)
    from collections import Counter
    print(f"pictures: {len(out)} {dict(Counter(p['kind'] for p in out))}, {time.time() - t0:.0f} s", flush=True)
    return out


# ---- page ---------------------------------------------------------------------------------
CSS = """
body{background:#111;color:#ddd;font:14px system-ui,sans-serif;margin:24px}
h1{font-weight:600}h2{margin:32px 0 8px;font-weight:600;border-bottom:1px solid #333;padding-bottom:4px}
.grid{display:flex;flex-wrap:wrap;gap:10px}
.tile{position:relative}.v{width:320px}.v img{width:320px;border-radius:6px;display:block}
.fav{position:absolute;top:6px;right:6px;background:#000a;color:#bbb;border:0;border-radius:50%;width:30px;
height:30px;font-size:16px;cursor:pointer;opacity:.55}.tile:hover .fav{opacity:1}
.fav.on{color:#ff4d6d;opacity:1}.tile.on img{outline:3px solid #ff4d6d}
#bar{position:fixed;top:12px;right:16px;display:flex;gap:8px;z-index:5}
#bar button{background:#2a2a2a;color:#eee;border:1px solid #444;border-radius:16px;padding:7px 14px;cursor:pointer}
body.only .tile:not(.on){display:none}
.p img{height:180px;border-radius:4px;display:block}
a{color:#ddd;text-decoration:none}.cap{font-size:12px;color:#999;margin-top:3px;max-width:320px;
overflow:hidden;white-space:nowrap;text-overflow:ellipsis}.p .cap{max-width:240px}
details summary{cursor:pointer;font-size:18px;margin:28px 0 10px;font-weight:600}h3{font-weight:500;color:#aaa;margin:14px 0 6px}.none{width:320px;height:180px;background:#222;
display:flex;align-items:center;justify-content:center;color:#666;border-radius:6px}
"""


def link(path):
    return "file:///" + quote(path.replace("\\", "/"), safe="/:")


def mmss(s):
    if not s:
        return "?"
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


# ♥ picks: kept in this browser (localStorage) and saved as pomegranate_picks.json into Downloads
BAR = """<div id='bar'><button id='only'>Show only ♥</button><button id='save'>Save my picks (0)</button></div>
<script>
const KEY = 'pomegranate_picks';
let picks = new Set();
try { picks = new Set(JSON.parse(localStorage.getItem(KEY) || '[]')); } catch (e) {}
const keep = () => { try { localStorage.setItem(KEY, JSON.stringify([...picks])); } catch (e) {}
  document.getElementById('save').textContent = 'Save my picks (' + picks.size + ')'; };
document.querySelectorAll('.tile').forEach(t => {
  const b = t.querySelector('.fav');
  const on = v => { t.classList.toggle('on', v); b.classList.toggle('on', v); };
  on(picks.has(t.dataset.p));
  b.onclick = () => { const v = !picks.has(t.dataset.p); v ? picks.add(t.dataset.p) : picks.delete(t.dataset.p);
    on(v); keep(); };
});
keep();
document.getElementById('only').onclick = e => { document.body.classList.toggle('only');
  document.querySelectorAll('details').forEach(d => d.open = true);
  e.target.textContent = document.body.classList.contains('only') ? 'Show all' : 'Show only ♥'; };
document.getElementById('save').onclick = () => {
  const blob = new Blob([JSON.stringify({saved: new Date().toISOString(), picks: [...picks]}, null, 1)],
                        {type: 'application/json'});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
  a.download = 'pomegranate_picks.json'; a.click(); };
</script>"""


def tiles_v(h, vids):
    h.append("<div class='grid'>")
    for v in vids:
        img = (f"<img loading='lazy' src='t/v{v['id']}.jpg'>" if v["ok"] else "<div class='none'>no preview</div>")
        cap = f"{v['t']:%Y-%m-%d} · {mmss(v['len'])} · {html.escape(v['name'])}"
        h.append(f"<div class='tile v' data-p='{html.escape(v['path'])}'><a href='{link(v['path'])}' "
                 f"title='{html.escape(v['path'])}'>{img}<div class='cap'>{cap}</div></a>"
                 f"<button class='fav' title='I like this'>♥</button></div>")
    h.append("</div>")


def tiles_p(h, pics, by_month=False):
    month = None
    if not by_month:
        h.append("<div class='grid'>")
    for p in pics:
        m = f"{p['t']:%Y-%m}"
        if by_month and m != month:
            h.append(("</div>" if month else "") + f"<h3>{m}</h3><div class='grid'>")
            month = m
        h.append(f"<div class='tile p' data-p='{html.escape(p['path'])}'><a href='{link(p['path'])}' "
                 f"title='{html.escape(p['path'])}'><img loading='lazy' src='t/p{p['id']}.jpg'><div class='cap'>"
                 f"{p['t']:%Y-%m-%d} · {html.escape(p['name'])}</div></a>"
                 f"<button class='fav' title='I like this'>♥</button></div>")
    h.append("</div>")


def section(h, title, items, fn, open_=True, **kw):
    if not items:
        return
    h.append(f"<details{' open' if open_ else ''}><summary>{title} ({len(items)})</summary>")
    fn(h, items, **kw)
    h.append("</details>")


def page(videos, photos):
    h = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>Pomegranate gallery</title>",
         f"<style>{CSS}</style></head><body><h1>Your videos and photos</h1>",
         "<p>Newest first. Click one to open it. Sections fold.</p>"]
    V = lambda k: [v for v in videos if v["kind"] == k]       # noqa: E731
    P = lambda k: [p for p in photos if p["kind"] == k]       # noqa: E731
    section(h, "Phone and camera videos", V("phone"), tiles_v)
    section(h, "Photos", P("photo"), tiles_p, by_month=True)
    section(h, "Screen recordings", V("screen"), tiles_v)
    section(h, "Other pictures (made or saved)", P("picture"), tiles_p)
    section(h, "Videos saved from the internet", V("saved"), tiles_v, open_=False)
    section(h, "Pictures inside your projects (renders, debug, question banks)", P("project"), tiles_p, open_=False)
    section(h, "Screenshots and photos of documents", P("screenshot") + P("document"), tiles_p, open_=False)
    h.append(BAR)
    h.append("</body></html>")
    (OUT / "index.html").write_text("\n".join(h), encoding="utf-8")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    limit = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--limit=")), 0))
    what = args[0] if args else "all"
    THUMBS.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{C.DB_PATH}?mode=ro", uri=True)
    videos = do_videos(con, limit) if what in ("all", "videos") else []
    photos = do_photos(con, limit) if what in ("all", "photos") else []
    page(videos, photos)
    print("open:", OUT / "index.html")


if __name__ == "__main__":
    main()
