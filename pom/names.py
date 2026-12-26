"""Meaning search over file NAMES (bge-m3), for files whose content doesn't say what they are.

Example (26 Dec 2026): "schedule of practice exams for next school year" missed
Карта_пробных_экзаменов_на_2026_2027_учебный_год.xlsx: its only piece is a bare table
(cosine 0.52, rank 127), but its name alone scores 0.60, above every piece on the laptop.
Keyword name search can't help across languages; this can.

Only names that say something are embedded: documents and media, 2+ real words, outside skipped folders.
Stored in data/name_vectors.npz (test: data/test_name_vectors.npz), ~2 KB per name.
"""

import os
import re

import numpy as np

from . import config as C

DOC_EXT = {".pdf", ".docx", ".doc", ".xlsx", ".xls", ".pptx", ".ppt", ".odt", ".rtf", ".csv", ".txt", ".md",
           ".jpg", ".jpeg", ".png", ".webp", ".heic", ".mp4", ".mov", ".mkv", ".avi", ".mp3", ".wav", ".m4a",
           ".ogg", ".zip", ".rar", ".7z", ".psd", ".blend", ".epub", ".djvu", ".gif"}
WORD_RE = re.compile(r"[^\W\d_]{3,}")
SPLIT_RE = re.compile(r"[\s_\-.()\[\],+]+")
NAME_MIN = 0.5          # weaker names are not candidates
NAME_TOP = 8            # how many names go to the reranker (5 was too few: the exam map above came 6th)
PATH = C.HOME / "data" / ("test_name_vectors.npz" if C.TEST else "name_vectors.npz")


def name_text(path):
    """'Карта_пробных_экзаменов_на_2026.xlsx' -> 'Карта пробных экзаменов на 2026', or None if it says nothing."""
    stem, ext = os.path.splitext(os.path.basename(path))
    if ext.lower() not in DOC_EXT:
        return None
    words = [w for w in SPLIT_RE.split(stem) if w]
    if sum(1 for w in words if WORD_RE.fullmatch(w)) < 2:
        return None
    return " ".join(words)


def wanted(path, drives=None):
    pl = path.lower()
    if any(s.lower() in pl for s in C.MEANING_SKIP_PARTS + C.OCR_SKIP_PARTS):
        return False
    if drives and not C.TEST and path[:1].upper() not in drives:
        return False
    return name_text(path) is not None


_cache = {"mtime": None, "ids": None, "mat": None}


def load():
    if not PATH.exists():
        return None, None
    m = PATH.stat().st_mtime
    if _cache["mtime"] != m:
        d = np.load(PATH)
        _cache.update(mtime=m, ids=d["ids"], mat=d["vecs"])
    return _cache["ids"], _cache["mat"]


def hits(qvec):
    """file_id -> (rank, cosine) for the best NAME_TOP names above NAME_MIN."""
    ids, mat = load()
    if ids is None or not len(ids):
        return {}
    sc = mat.astype(np.float32) @ np.asarray(qvec, np.float32).ravel()
    out, seen = {}, set()
    for i in np.argsort(-sc)[:NAME_TOP * 4]:
        if sc[i] < NAME_MIN or len(out) >= NAME_TOP:
            break
        key = round(float(sc[i]), 5)          # the same name twice (copies) has the same vector: count it once
        if key in seen:
            continue
        seen.add(key)
        out[int(ids[i])] = (len(out) + 1, float(sc[i]))
    return out
