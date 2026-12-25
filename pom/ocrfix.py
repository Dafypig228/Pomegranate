"""
OCR clean-up: words that mix Latin and Cyrillic look-alike letters
("INТО" with a Cyrillic Т, "СEБETTEР") are made single-script, so keyword
search and word matching work.
"""

import re

LAT2CYR = dict(zip("AaBCcEeHKMOoPpTXxYy", "АаВСсЕеНКМОоРрТХхУу"))
CYR2LAT = {v: k for k, v in LAT2CYR.items()}
WORD = re.compile(r"[^\W\d_]+", re.U)


def _fix(m):
    w = m.group(0)
    cyr = sum("\u0400" <= ch <= "\u04ff" for ch in w)
    lat = sum("a" <= ch.lower() <= "z" for ch in w)
    if cyr and lat:
        only_lat = any("a" <= ch.lower() <= "z" and ch not in LAT2CYR for ch in w)   # D, S, I, N...
        only_cyr = any("\u0400" <= ch <= "\u04ff" and ch not in CYR2LAT for ch in w)  # Б, Г, Қ...
        if only_cyr and not only_lat:
            table = LAT2CYR
        elif only_lat and not only_cyr:
            table = CYR2LAT
        else:
            table = LAT2CYR if cyr >= lat else CYR2LAT
        return "".join(table.get(ch, ch) for ch in w)
    return w


def fix_mixed_scripts(text):
    return WORD.sub(_fix, text)


# ---------------------------------------------------------------- Kazakh letters
# OCR often reads Kazakh-only letters as their Russian look-alikes (Ғ->Ф/Г, І->И/I,
# Ұ/Ү->У, Қ->К, Ң->Н, Ө->О, Ә->А/Э, Һ->h). A word list built from YOUR own PDFs that
# have a correct text layer decides which spelling is a real word.

KAZ_LETTERS = set("әғқңөұүһі")
CONFUSE = {"ф": "ғ", "г": "ғ", "и": "і", "i": "і", "у": "ұү", "y": "ү", "к": "қ", "н": "ң",
           "о": "ө", "а": "ә", "э": "ә", "h": "һ"}
KWORD = re.compile(r"[а-яёәғқңөұүһіi]+", re.I)


def build_lexicon(texts, min_count=2):
    """Word -> count, from Kazakh text (pieces with several Kazakh-only letters)."""
    import collections
    c = collections.Counter()
    for t in texts:
        if sum(ch in KAZ_LETTERS for ch in t.lower()) < 5:
            continue
        c.update(w.lower() for w in KWORD.findall(t) if len(w) >= 3)
    return {w: n for w, n in c.items() if n >= min_count}


def _variants(w, max_subs=2):
    out = {w}
    for _ in range(max_subs):
        new = set()
        for v in out:
            for i, ch in enumerate(v):
                for rep in CONFUSE.get(ch, ""):
                    new.add(v[:i] + rep + v[i + 1:])
        out |= new
    return out


def kazakh_fix(text, lex):
    """Replace OCR words that aren't real words with the most common real word that
    differs only in Kazakh look-alike letters. Words already in the list stay."""
    if not lex:
        return text

    def fix(m):
        w = m.group(0)
        low = w.lower()
        if len(low) < 3 or low in lex:
            return w
        best = max((v for v in _variants(low) if v in lex), key=lambda v: lex[v], default=None)
        if not best:
            return w
        return "".join(b.upper() if a.isupper() else b for a, b in zip(w, best))
    return KWORD.sub(fix, text)
