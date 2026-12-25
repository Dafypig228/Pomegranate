"""
Read a request before searching: type words become a file-kind filter, time words become a date range
(English, Russian, Kazakh). The rest is what the file is about.
    parse("фото с олимпиады в октябре")  -> kinds {"image","heic"}, after 2026-10-01, before 2026-11-01
Dates are in local time (Kazakhstan); file times in the index are UTC and compared with a day of slack.
"""
import datetime as dt
import re

KIND_WORDS = {
    ("image", "heic"): r"photos?|pictures?|pics?|images?|фот\w*|картинк\w*|изображени\w*|сурет\w*|фотосурет\w*",
    ("screenshot",): r"screenshots?|скрин\w*|скриншот\w*",
    ("video",): r"videos?|clips?|recordings? of|filmed|recorded|видео\w*|ролик\w*|клип\w*|бейне\w*",
    ("pdf",): r"pdfs?|пдф",
    ("office", "pdf"): r"presentations?|slides?|decks?|презентаци\w*|слайд\w*|документ\w*|documents?|docs?|word files?",
    ("code",): r"code|scripts?|код\w*|скрипт\w*|программ\w*",
    ("chat",): r"chats?|messages?|conversations?|переписк\w*|сообщени\w*|чат\w*|хабарлам\w*|телеграм\w*|telegram",
    ("audio",): r"audio|songs?|voice notes?|аудио\w*|песн\w*|голосов\w*|запис\w* голоса|ән\w*",
    ("3d",): r"blender|\.blend|3d models?|3д модел\w*|рендер\w*|renders?",
}

MONTHS = {
    1: r"january|jan|январ\w*|қаңтар\w*", 2: r"february|feb|феврал\w*|ақпан\w*", 3: r"march|mar|март\w*|наурыз\w*",
    4: r"april|apr|апрел\w*|сәуір\w*", 5: r"may|ма[йяе]\b|мамыр\w*", 6: r"june|jun|июн\w*|маусым\w*",
    7: r"july|jul|июл\w*|шілде\w*", 8: r"august|aug|август\w*|тамыз\w*", 9: r"september|sept?|сентябр\w*|қыркүйек\w*",
    10: r"october|oct|октябр\w*|қазан\w*", 11: r"november|nov|ноябр\w*|қараша\w*", 12: r"december|dec|декабр\w*|желтоқсан\w*",
}
SEASONS = {"spring": (3, 5, r"spring|весн\w*|весной|көктем\w*"), "summer": (6, 8, r"summer|лет[оме]\w*|жаз\w*"),
           "autumn": (9, 11, r"autumn|fall|осен\w*|осенью|күз\w*"), "winter": (12, 2, r"winter|зим\w*|қыс\w*")}
LAST = r"last|past|previous|прошл\w*|прошедш\w*|өткен|былтырғы"


def _month_range(y, m):
    a = dt.date(y, m, 1)
    b = dt.date(y + (m == 12), m % 12 + 1, 1)
    return a, b


def parse(q, today=None):
    today = today or dt.date.today()
    text = " " + q.lower() + " "
    out = {"kinds": set(), "after": None, "before": None, "rest": q, "words": []}

    def cut(m):
        out["words"].append(m.group(0).strip())
        return " "

    for kinds, pat in KIND_WORDS.items():
        new = re.sub(rf"(?<!\w)(?:{pat})(?!\w)", cut, text)
        if new != text:
            out["kinds"].update(kinds)
            text = new

    a = b = None
    yr = re.search(r"(?<!\d)(20[12]\d)(?!\d)", text)
    year = int(yr.group(1)) if yr else None
    rel = [(r"(?<!\w)(yesterday|вчера|кеше)(?!\w)", lambda: (today - dt.timedelta(days=1), today)),
           (r"(?<!\w)(today|сегодня|бүгін)(?!\w)", lambda: (today, today + dt.timedelta(days=1))),
           (rf"(?<!\w)(?:{LAST})\s+(week|недел\w*|апта\w*)", lambda: (
               today - dt.timedelta(days=today.weekday() + 7), today - dt.timedelta(days=today.weekday()))),
           (rf"(?<!\w)(?:{LAST})\s+(month|месяц\w*|ай\w*)", lambda: _month_range(
               *((today.year, today.month - 1) if today.month > 1 else (today.year - 1, 12)))),
           (rf"(?<!\w)((?:{LAST})\s+(year|год\w*|жыл\w*)|былтыр)", lambda: (
               dt.date(today.year - 1, 1, 1), dt.date(today.year, 1, 1)))]
    for pat, rng in rel:
        mr = re.search(pat, text)
        if mr:
            a, b = rng()
            out["words"].append(mr.group(0).strip())
            text = text.replace(mr.group(0), " ")
            break
    if a is None:
        for m, pat in MONTHS.items():
            mm = re.search(rf"(?<!\w)(?:{pat})(?!\w)", text)
            if mm and not (m == 5 and re.search(r"(?<!\w)may\s+(be|i|have)(?!\w)", text)):
                y = year or (today.year if (today.year, m) <= (today.year, today.month) else today.year - 1)
                a, b = _month_range(y, m)
                text = text.replace(mm.group(0), " ")
                out["words"].append(mm.group(0))
                break
        if a is None:
            for name, (m1, m2, pat) in SEASONS.items():
                ms = re.search(rf"(?<!\w)(?:(?:{LAST})\s+)?(?:{pat})(?!\w)", text)
                if ms:
                    last = bool(re.match(rf"(?:{LAST})", ms.group(0)))
                    y = year or today.year
                    start = dt.date(y, m1, 1)
                    if name == "winter":
                        start = dt.date(y - (today.month <= 2), 12, 1)
                    if start > today or last:
                        start = start.replace(year=start.year - 1)
                    end_m = m2 + 1 if m2 < 12 else 1
                    end = dt.date(start.year + (m2 < m1 or end_m == 1 and m2 == 12), end_m, 1)
                    a, b = start, end
                    out["words"].append(ms.group(0))
                    text = text.replace(ms.group(0), " ")
                    break
        if a is None and year:
            a, b = dt.date(year, 1, 1), dt.date(year + 1, 1, 1)
    if "screenshot" in out["kinds"]:      # "screenshot of a chat" is a picture
        out["kinds"] = {"screenshot"}
    if a:
        out["after"], out["before"] = a, b
    out["rest"] = " ".join(text.split())
    return out


def in_range(ts_ns, after, before, slack_days=1):
    """File times are UTC; the range is local dates. A day of slack covers the 5-6 h offset."""
    if ts_ns is None:
        return False
    d = dt.datetime.utcfromtimestamp(ts_ns / 1e9).date()
    return after - dt.timedelta(days=slack_days) <= d < before + dt.timedelta(days=slack_days)


SCREENSHOT_NAME = re.compile(r"(скриншот|screenshot|снимок экрана|screen ?shot|скрин)", re.I)
KIND_CATS = {"image": {"image"}, "heic": {"heic"}, "video": {"video"}, "pdf": {"pdf"}, "office": {"office"},
             "code": {"code"}, "audio": {"audio"}, "3d": {"3d"}, "screenshot": {"image", "heic"}, "chat": set()}


def kind_ok(kinds, category, path):
    """Does a file match the type words of the request?"""
    if not kinds:
        return True
    from .chats import is_export
    name = path.rsplit("\\", 1)[-1]
    for k in kinds:
        if k == "chat" and is_export(path):
            return True
        if k == "screenshot":
            if category in ("image", "heic") and SCREENSHOT_NAME.search(name):
                return True
            continue
        if category in KIND_CATS.get(k, set()):
            return True
    return False


CHAT_DATE = re.compile(r"· (\d{4})-(\d\d)-(\d\d)")


def chat_date(text):
    m = CHAT_DATE.search(text or "")
    return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
