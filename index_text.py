"""
Pomegranate step 2a - read text from files and build the keyword index.

    python index_text.py                     # all new/changed files
    python index_text.py "C:\\Загрузки\\x" f.pdf  # only these folders/files (quick test)
    python index_text.py --rebuild           # start the text index from scratch
"""
import sys
from pom.textindex import run

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--rebuild"]
    run(full_rebuild="--rebuild" in sys.argv, targets=args or None)
