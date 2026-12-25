"""
Pomegranate step 4 - image search index (SigLIP 2).

    python image_index.py                          # everything
    python image_index.py "C:\\Загрузки\\x" a.pdf    # only these folders/files (quick test)

Safe to stop and restart: finished files are not done twice. Pauses on battery.
"""
import sys
from pom.imageindex import run

if __name__ == "__main__":
    run(targets=sys.argv[1:] or None)
