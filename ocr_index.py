"""
Pomegranate step 3 - OCR scanned PDF pages and images.

    python ocr_index.py                    # everything (~2.6 h for PDF pages, plus images)
    python ocr_index.py "C:\\Загрузки\\x"    # only these folders/files

Resumable (Ctrl+C and run again), pauses on battery.
"""
import sys
from pom.ocrindex import run

if __name__ == "__main__":
    run(targets=sys.argv[1:] or None)
