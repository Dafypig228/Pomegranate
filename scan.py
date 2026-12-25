"""
Pomegranate step 1 - run the scanner.

    python scan.py                 # scans C:\\ and D:\\ (see pom/config.py)
    python scan.py D:\\Загрузки     # only these folders (handy for testing)

Database: data\\pomegranate.db. Safe to run as often as you like; each run
only updates what changed.
"""

import sys
from pom.scanner import run

if __name__ == "__main__":
    run(sys.argv[1:] or None)
