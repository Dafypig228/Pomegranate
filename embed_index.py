"""
Pomegranate step 2b - meaning search index (bge-m3).

    python embed_index.py                         # everything (~11 h the first time)
    python embed_index.py "C:\\Загрузки\\x" f.pdf   # only these folders/files (quick test)

Safe to stop (Ctrl+C) and restart: it continues where it stopped, and pieces
embedded in a test aren't done twice. Pauses automatically on battery.
"""
import sys
from pom.embedindex import run

if __name__ == "__main__":
    run(targets=sys.argv[1:] or None)
