"""
Private-document detection and masking. Runs on the laptop only.

Detects:
  * ИИН (12 digits, valid birth date + check digit)
  * passport / ID machine-readable lines (the '<<<<' rows)
  * card numbers (13-19 digits, Luhn check)
  * KZ IBANs
  * Kaspi receipts
and builds a safe summary (type, date, amount, shortened name) that may be
shown to Claude instead of the content.
"""

import re

IIN_RE = re.compile(r"(?<!\d)(\d{12})(?!\d)")
CARD_RE = re.compile(r"(?<![\d-])((?:\d[ -]?){12,18}\d)(?![\d-])")
IBAN_RE = re.compile(r"\bKZ\d{2}[0-9A-Z]{16}\b")
MRZ_RE = re.compile(r"^[A-Z0-9<]{25,44}$", re.M)
DATE_RE = re.compile(r"\b(\d{2})\.(\d{2})\.(\d{4})\b")
AMOUNT_RE = re.compile(r"(\d{1,3}(?:[  ]\d{3})*(?:[.,]\d{1,2})?)\s*₸")
SHORT_NAME_RE = re.compile(r"\b([А-ЯЁӘҒҚҢӨҰҮҺІA-Z][а-яёәғқңөұүһіa-z]+ [А-ЯЁӘҒҚҢӨҰҮҺІA-Z]\.)")
ID_WORDS = ("паспорт", "passport", "удостоверение личности", "жеке куәлік", "id card", "identity card")


def iin_valid(s):
    if len(s) != 12 or not s.isdigit():
        return False
    mm, dd, c = int(s[2:4]), int(s[4:6]), int(s[6])
    if not (1 <= mm <= 12 and 1 <= dd <= 31 and 1 <= c <= 6):
        return False
    d = [int(x) for x in s]
    k = sum(d[i] * (i + 1) for i in range(11)) % 11
    if k == 10:
        w = [3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2]
        k = sum(d[i] * w[i] for i in range(11)) % 11
        if k == 10:
            return False
    return k == d[11]


def luhn_ok(digits):
    total, alt = 0, False
    for ch in reversed(digits):
        n = int(ch)
        if alt:
            n *= 2
            if n > 9:
                n -= 9
        total += n
        alt = not alt
    return total % 10 == 0


CARD_WORDS = ("card", "карт", "visa", "mastercard", "kaspi gold", "мир ", "cvv", "cvc", "expiry", "срок действия")
GROUPED_RE = re.compile(r"^\d{4}([ -])\d{4}\1\d{4}\1\d{4}$")
# file names from cameras, OBS and phones: 2025-09-08 17-09-10, 20251124_160915, 2026-01-15T19:49:00
DATETIME_RE = re.compile(r"^(19|20)\d\d[-_.]?[01]\d[-_.]?[0-3]\d([ _T-]?[0-2]\d[-_.:]?[0-5]\d([-_.:]?[0-5]\d)?)?$")


def find_cards(text, need_context=True):
    """Luhn-valid 13-19 digit numbers. Random digit runs in CAD/JSON files pass Luhn
    1 time in 10, so a number only counts if it is written in 4-digit groups or a
    card word ("карта", "card", "visa"...) is within 60 characters."""
    out = []
    low = text.lower()
    for m in CARD_RE.finditer(text):
        raw = m.group(1).strip()
        digits = re.sub(r"\D", "", raw)
        if not (13 <= len(digits) <= 19 and digits[0] in "2456" and luhn_ok(digits)):
            continue
        if DATETIME_RE.match(raw):          # a date and time, not a card
            continue
        if need_context:
            near = low[max(0, m.start() - 60): m.end() + 60]
            if not (GROUPED_RE.match(raw) or any(w in near for w in CARD_WORDS)):
                continue
        out.append(m)
    return out


def analyze(text):
    """Returns None (not private) or a dict: {type, flags, summary}."""
    if not text:
        return None
    low = text.lower()
    flags = set()
    if any(iin_valid(m.group(1)) for m in IIN_RE.finditer(text)):
        flags.add("iin")
    if any("<<" in m.group(0) for m in MRZ_RE.finditer(text)):
        flags.add("mrz")
    if find_cards(text):
        flags.add("card")
    if IBAN_RE.search(text):
        flags.add("iban")
    receipt = "kaspi" in low and ("квитанц" in low or "перевод" in low)
    if receipt:
        flags.add("receipt")
    if not flags:
        return None

    if "mrz" in flags or (("iin" in flags) and any(w in low for w in ID_WORDS)):
        kind = "id_document"
    elif receipt:
        kind = "receipt"
    elif flags & {"card", "iban"}:
        kind = "financial"
    else:
        kind = "personal_numbers"     # e.g. an application form with an ИИН in it

    summary = {"type": kind}
    d = DATE_RE.search(text)
    if d:
        summary["date"] = f"{d.group(3)}-{d.group(2)}-{d.group(1)}"
    if kind == "receipt":
        a = AMOUNT_RE.search(text)
        if a:
            summary["amount"] = a.group(1).replace(" ", " ") + " ₸"
        n = SHORT_NAME_RE.search(text)
        if n:
            summary["name"] = n.group(1)
    return {"type": kind, "flags": sorted(flags), "summary": summary}


SECRET_ASSIGN_RE = re.compile(
    r"""(?i)((?:api[_-]?hash|api[_-]?key|apikey|secret|client[_-]?secret|token|bot[_-]?token|access[_-]?key|"""
    r"""password|passwd|pwd)["']?\s*[:=]\s*["']?)([A-Za-z0-9_\-.:/+=]{8,})""")
SECRET_FORMAT_RE = re.compile(
    r"(sk-ant-[A-Za-z0-9_\-]{20,}|sk-[A-Za-z0-9_\-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|AIza[0-9A-Za-z_\-]{35}"
    r"|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9\-]{10,}|\b\d{8,10}:[A-Za-z0-9_\-]{35}\b"
    r"|eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,})")


def mask_secrets(text):
    """Hide API keys, tokens and passwords in a snippet (keeps the first 4 characters)."""
    text = SECRET_ASSIGN_RE.sub(lambda m: m.group(1) + m.group(2)[:4] + "••••", text)
    return SECRET_FORMAT_RE.sub(lambda m: m.group(0)[:4] + "••••", text)


def mask(text):
    """Hide ИИН, card numbers, IBANs and API keys/tokens in a snippet (keeps the last digits)."""
    text = mask_secrets(text)
    def keep_last(s, n):
        digits = [i for i, ch in enumerate(s) if ch.isdigit()]
        hide = set(digits[:-n]) if len(digits) > n else set()
        return "".join("•" if i in hide else ch for i, ch in enumerate(s))

    text = IIN_RE.sub(lambda m: keep_last(m.group(1), 2) if iin_valid(m.group(1)) else m.group(1), text)
    for m in reversed(find_cards(text, need_context=False)):
        text = text[:m.start(1)] + keep_last(m.group(1), 4) + text[m.end(1):]
    text = IBAN_RE.sub(lambda m: m.group(0)[:4] + "•" * 12 + m.group(0)[-4:], text)
    text = MRZ_RE.sub(lambda m: "<MRZ line hidden>" if "<<" in m.group(0) else m.group(0), text)
    return text
