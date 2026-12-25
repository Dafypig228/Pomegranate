"""
Telegram exports (Telegram Desktop -> Export chat history, JSON or HTML) read as messages, not as raw files.

Each export becomes "windows" of about 10 consecutive messages: one searchable piece each, written as
    chat name · 2026-11-28 13:14
    Sender: text
so search reads conversations instead of JSON noise. The piece's page number is the first message's id,
so a result points at the exact place in the chat.
"""
import html as _html
import json
import os
import re

WINDOW = 10            # messages per piece
OVERLAP = 3            # messages shared with the next piece, so a moment on the border is not cut in two
MAX_CHARS = 1300


def is_claude_code(path):
    p = path.lower()
    return "\\.claude\\projects\\" in p and p.endswith(".jsonl")


def read_claude_code(path):
    """Claude Code session transcript (.jsonl): user turns and Claude's text replies; tool calls shortened."""
    proj = os.path.basename(os.path.dirname(path))
    proj = re.sub(r"^[A-Za-z]--", "", proj).replace("-", " ")
    msgs, n = [], 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("type") not in ("user", "assistant") or e.get("isMeta"):
                continue
            m = e.get("message") or {}
            c = m.get("content")
            parts = []
            if isinstance(c, str):
                parts.append(c)
            elif isinstance(c, list):
                for b in c:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "text":
                        parts.append(b.get("text", ""))
                    elif b.get("type") == "tool_use":
                        inp = b.get("input") or {}
                        hint = inp.get("description") or inp.get("command") or inp.get("file_path") or ""
                        parts.append(f"[{b.get('name')}: {str(hint)[:120]}]")
            text = " ".join(p.strip() for p in parts if p and p.strip())
            if not text or text.startswith("<command-") or text.startswith("Caveat:"):
                continue
            n += 1
            who = "User" if e["type"] == "user" else "Claude"
            msgs.append({"id": n, "date": (e.get("timestamp") or "")[:16].replace("T", " "), "from": who,
                         "text": text[:1500], "reply_to": None})
    return f"Claude Code ({proj})", msgs


def is_export(path):
    p = path.lower()
    if "chatexport" not in p:
        return False
    name = os.path.basename(p)
    return name == "result.json" or bool(re.fullmatch(r"messages\d*\.html", name))


def _text(t):
    if isinstance(t, list):
        return "".join(x if isinstance(x, str) else x.get("text", "") for x in t)
    return t or ""


def read_json(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    name = data.get("name") or os.path.basename(os.path.dirname(path))
    msgs = []
    for m in data.get("messages", []):
        if m.get("type") != "message":
            continue
        text = _text(m.get("text"))
        att = m.get("file") or m.get("photo")
        if att:
            kind = "photo" if m.get("photo") else (m.get("media_type") or "file")
            text = (text + f" [{kind}: {os.path.basename(str(att))}]").strip()
        if m.get("forwarded_from"):
            text = f"(forwarded from {m['forwarded_from']}) {text}"
        if text:
            msgs.append({"id": m.get("id"), "date": (m.get("date") or "")[:16].replace("T", " "),
                         "from": m.get("from") or "?", "text": text, "reply_to": m.get("reply_to_message_id")})
    return name, msgs


MSG_RE = re.compile(r'<div class="message default clearfix( joined)?" id="message(-?\d+)">(.*?)(?=<div class="message |\Z)',
                    re.S)
DATE_RE = re.compile(r'class="pull_right date details" title="(\d\d)\.(\d\d)\.(\d{4}) (\d\d:\d\d)')
FROM_RE = re.compile(r'<div class="from_name">\s*(.*?)\s*</div>', re.S)
TEXT_RE = re.compile(r'<div class="text">\s*(.*?)\s*</div>', re.S)
TITLE_RE = re.compile(r'<div class="text bold">\s*(.*?)\s*</div>', re.S)


def _clean(s):
    return _html.unescape(re.sub(r"<br\s*/?>", "\n", re.sub(r"<(?!br)[^>]+>", "", s))).strip()


def read_html(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        t = f.read()
    m = TITLE_RE.search(t)
    name = _clean(m.group(1)) if m else os.path.basename(os.path.dirname(path))
    msgs, sender = [], "?"
    for mm in MSG_RE.finditer(t):
        body = mm.group(3)
        f = FROM_RE.search(body)
        if f:
            sender = _clean(f.group(1)).split("\n")[0]
        d = DATE_RE.search(body)
        date = f"{d.group(3)}-{d.group(2)}-{d.group(1)} {d.group(4)}" if d else ""
        tx = TEXT_RE.search(body)
        text = _clean(tx.group(1)) if tx else ""
        if 'class="media_wrap' in body or 'class="photo_wrap' in body:
            text = (text + " [attachment]").strip()
        if text:
            msgs.append({"id": int(mm.group(2)), "date": date, "from": sender, "text": text, "reply_to": None})
    return name, msgs


def read(path):
    if is_claude_code(path):
        return read_claude_code(path)
    return read_json(path) if path.lower().endswith(".json") else read_html(path)


def windows(name, msgs):
    """[(first message id, piece text)] for the text index."""
    out, i = [], 0
    while i < len(msgs):
        part, size = [], 0
        for m in msgs[i:i + WINDOW]:
            line = f"{m['from']}: {m['text']}"
            if part and size + len(line) > MAX_CHARS:
                break
            part.append((m, line[:MAX_CHARS]))
            size += len(line)
        head = f"{name} · {part[0][0]['date']}"
        out.append((part[0][0]["id"] or 0, head + "\n" + "\n".join(l for _, l in part)))
        if i + len(part) >= len(msgs):
            break
        i += max(1, len(part) - OVERLAP)
    return out


def pieces(path):
    """For textindex: one piece per window. Page = first message id."""
    name, msgs = read(path)
    return windows(name, msgs)
