"""
Adds Pomegranate to Claude Desktop's config file (keeps everything else in it).

    python setup_mcp.py

Then fully quit Claude Desktop (tray icon -> Quit) and start it again.
A backup of the old config is saved next to it as claude_desktop_config.backup.json.
"""

import glob
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENTRY = {"command": sys.executable, "args": [str(HERE / "mcp_server.py")]}

candidates = [Path(os.environ["APPDATA"]) / "Claude" / "claude_desktop_config.json"]
# Microsoft Store / MSIX installs read a redirected copy of AppData
for pkg in glob.glob(os.path.join(os.environ.get("LOCALAPPDATA", ""), "Packages", "Claude_*")):
    candidates.append(Path(pkg) / "LocalCache" / "Roaming" / "Claude" / "claude_desktop_config.json")

written = 0
for cfg in candidates:
    if not cfg.parent.exists():
        continue
    data = {}
    if cfg.exists():
        text = cfg.read_text(encoding="utf-8").strip()
        data = json.loads(text) if text else {}
        shutil.copy(cfg, cfg.with_name("claude_desktop_config.backup.json"))
    data.setdefault("mcpServers", {})["pomegranate"] = ENTRY
    cfg.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"written: {cfg}")
    written += 1

if not written:
    print("Claude Desktop config folder not found. Is Claude Desktop installed and opened at least once?")
else:
    print("\nNow quit Claude Desktop completely (tray icon -> Quit) and open it again.")
    print(f"Server command: {ENTRY['command']} {ENTRY['args'][0]}")
