"""
Working set, pass 2: a local model that sees ONLY the vague memory line writes the search request, so no
words from the answer file can leak into the question. Runs llama.cpp + Qwen3-VL (text only) on the GPU.
    python ws_ask.py            reports/ws/memories.jsonl -> reports/ws/questions.jsonl
memories.jsonl lines: {"n": 1, "lang": "en"|"ru", "memory": "..."}
"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE / "tools" / "llama"
MODELS = HERE / "models"
WS = HERE / "reports" / "ws"
PORT = 8093

PROMPT = """You turn a person's fuzzy memory of a file into the short request they would type into a search box on
their own laptop. They are a 17-year-old who types fast and casually. Rules:
- one request, 3 to 14 words, no quotes, no explanation
- use only what the memory says; never add names, titles or details that are not in it
- keep it vague the way the memory is vague; it is fine to start with "the", "that", "my", "where is"
- write in {lang}

Examples:
memory: a dark blue slide deck, robotics, something about sensors and a filter, made for judges
request: robotics presentation about sensor filtering for the judges
memory: a photo of a paper with a stamp, Russian, some school form about being enrolled
request: справка из школы с печатью

memory: {memory}
request:"""


def server():
    exe = next(TOOLS.rglob("llama-server.exe"))
    gg = [p for p in MODELS.rglob("*.gguf") if "mmproj" not in p.name.lower()]
    gg.sort(key=lambda p: ("2b" not in p.name.lower(), p.stat().st_size))
    log = open(WS / "llama_server.log", "w")
    srv = subprocess.Popen([str(exe), "-m", str(gg[0]), "-ngl", "99", "-c", "2048", "--host", "127.0.0.1",
                            "--port", str(PORT), "--jinja"], stdout=log, stderr=subprocess.STDOUT)
    for _ in range(180):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            return srv, gg[0].name
        except Exception:
            if srv.poll() is not None:
                sys.exit("llama-server did not start: see reports\\ws\\llama_server.log")
            time.sleep(1)
    srv.kill()
    sys.exit("llama-server timed out")


def ask(memory, lang):
    body = {"messages": [{"role": "user", "content": PROMPT.format(memory=memory, lang="Russian" if lang == "ru" else "English")}],
            "max_tokens": 60, "temperature": 0.7, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.load(r)["choices"][0]["message"]["content"]
    out = out.split("</think>")[-1].strip().splitlines()[0].strip().strip('"«»').strip()
    return out.removeprefix("request:").strip()


def main():
    mems = [json.loads(l) for l in open(WS / "memories.jsonl", encoding="utf-8") if l.strip()]
    srv, model = server()
    print(f"model {model}, {len(mems)} memories", flush=True)
    try:
        with open(WS / "questions.jsonl", "w", encoding="utf-8") as f:
            for m in mems:
                q = ask(m["memory"], m.get("lang", "en"))
                f.write(json.dumps({"n": m["n"], "q": q}, ensure_ascii=False) + "\n")
                print(f"{m['n']:>3}  {q}", flush=True)
    finally:
        srv.kill()


if __name__ == "__main__":
    main()
