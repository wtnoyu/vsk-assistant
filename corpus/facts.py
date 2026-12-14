import re
from dataclasses import asdict, dataclass

MONTHS = {
    "январ": 1, "феврал": 2, "март": 3, "апрел": 4, "ма": 5, "июн": 6,
    "июл": 7, "август": 8, "сентябр": 9, "октябр": 10, "ноябр": 11, "декабр": 12,
}
MONTH_RE = r"(января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)"
NUMBER = r"\d{1,3}(?:[  ]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d+)?"
WORDS = r"(?:\s*\([^()\d]{1,80}\))?"
SCALE = r"(?:\s*(тыс\.?|тысяч[а-я]*|млн\.?|миллион[а-я]*|млрд\.?|миллиард[а-я]*))?"
CURRENCY = r"\s*(руб(?:лей|ля|ль|\.)?|₽|р\.|евро|EUR|€|долл[а-я.]*|USD|\$)(?![а-я])"
SCALES = {"тыс": 1_000, "млн": 1_000_000, "мил": 1_000_000, "млр": 1_000_000_000}

DATE_TEXT_RE = re.compile(r"«?(\d{1,2})»?\s+" + MONTH_RE + r"\s+(\d{4})(?:\s*(?:года|г\.|г\b))?")
DATE_NUM_RE = re.compile(r"(?<![\d.])(\d{1,2})\.(\d{1,2})\.(\d{4})(?![\d.]\d)(?:\s*(?:года|г\.|г\b))?")
ACT_AFTER_DATE_RE = re.compile(r"\s*(?:года|г\.)?\s*(?:№|N)\s*\d")
RANGE_RE = re.compile(r"от\s+(" + NUMBER + r")" + WORDS + SCALE + r"(?:\s*руб[а-я.]*)?\s+до\s+(" + NUMBER + r")" + WORDS + SCALE + CURRENCY)
MONEY_RE = re.compile(r"(?<![\d.,])(" + NUMBER + r")" + WORDS + SCALE + CURRENCY)
PERCENT_RE = re.compile(r"(?<![\d.,])(" + NUMBER + r")" + WORDS + r"\s*(%|процент[а-я]*)")
DURATION_RE = re.compile(
    r"(?<![\d.,-])(\d{1,4})" + WORDS + r"\s*(?:(рабоч[а-я]+|календарн[а-я]+|банковск[а-я]+)\s+)?"
    r"(дн(?:ей|я)|день|месяц[а-я]*|мес\.|лет|года?|час(?:ов|а)?|минут[а-я]*|недел[а-я]*)(?![а-я])"
)
NUMBER_WORDS = {
    "одного": 1, "одной": 1, "один": 1, "одну": 1, "двух": 2, "два": 2, "две": 2, "трех": 3, "трёх": 3, "три": 3,
    "четырех": 4, "четырёх": 4, "пяти": 5, "пять": 5, "шести": 6, "семи": 7, "семь": 7, "десяти": 10, "десять": 10,
    "пятнадцати": 15, "пятнадцать": 15, "двадцати": 20, "двадцать": 20, "тридцати": 30, "тридцать": 30,
    "шестидесяти": 60, "шестьдесят": 60, "девяноста": 90, "девяносто": 90, "ста восьмидесяти": 180, "сто восемьдесят": 180,
}
DURATION_WORDS_RE = re.compile(
    r"(?<![а-яё(])(" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)) + r")\s+(?:(рабоч[а-я]+|календарн[а-я]+|банковск[а-я]+)\s+)?"
    r"(дн(?:ей|я)|день|месяц[а-я]*|лет|года?|час(?:ов|а)?|недел[а-я]*)(?![а-я])", re.I
)
LENGTH_RE = re.compile(r"(?<![\d.,])(" + NUMBER + r")" + WORDS + r"\s*(мм|см|км|кв\.?\s*см)(?![а-я])")
LENGTH_UNITS = {"мм": "mm", "см": "cm", "км": "km", "кв": "sq_cm"}
UNITS = {"дн": "day", "де": "day", "ме": "month", "ле": "year", "го": "year", "ча": "hour", "ми": "minute", "не": "week"}
DAY_KINDS = {"раб": "working", "кал": "calendar", "бан": "banking"}
MAX_RE = re.compile(r"не более|(?<!не )менее|не превыша|не выше|максимальн|не позднее|предельн|в пределах|\bдо\s*$|\bв течение\s")
MIN_RE = re.compile(r"не менее|не ниже|свыше|(?<!не )более|минимальн|\bот\s*$|старше|не ранее")
QUALIFIER_WINDOW = 30
CONTEXT_CHARS = 300


@dataclass
class Fact:
    kind: str
    value: float | int | str
    unit: str | None
    raw: str
    start: int
    end: int
    qualifier: str | None = None
    context: str = ""
    doc_id: str = ""
    clause_id: str = ""
    id: str = ""
    key: str = ""
    page: int | None = None
    row: str | None = None
    column: str | None = None

    def to_dict(self):
        return {k: v for k, v in asdict(self).items() if v is not None and v != ""}


def to_number(text):
    text = text.replace(" ", "").replace(" ", "").replace(",", ".")
    value = float(text)
    return int(value) if value.is_integer() else value


def scaled(number, scale):
    if not scale:
        return number
    value = number * SCALES[scale[:3].lower()]
    return int(value) if float(value).is_integer() else value


def currency_code(text):
    text = text.lower()
    if text.startswith(("руб", "р.", "₽")):
        return "RUB"
    if text.startswith(("евро", "eur", "€")):
        return "EUR"
    return "USD"


def month_number(name):
    return next(n for stem, n in MONTHS.items() if name.startswith(stem))


def iso_date(day, month, year):
    year = int(year)
    year = year + 2000 if year < 100 else year
    day, month = int(day), int(month)
    if not (1 <= day <= 31 and 1 <= month <= 12 and 1900 <= year <= 2100):
        return None
    return f"{year:04d}-{month:02d}-{day:02d}"


def find_dates(text):
    """Даты; дата документа («Указание … от 20.11.2015 № 3854-У», «приказ от … № …») помечается qualifier=act."""
    found = []
    for pattern in (DATE_TEXT_RE, DATE_NUM_RE):
        for m in pattern.finditer(text):
            day, month, year = m.groups() if pattern is DATE_NUM_RE else (m.group(1), month_number(m.group(2)), m.group(3))
            value = iso_date(day, month, year)
            if value:
                act = "act" if ACT_AFTER_DATE_RE.match(text, m.end()) else None
                found.append(Fact("date", value, None, m.group(0), m.start(), m.end(), act))
    return found


def qualifier(text, start):
    before = text[max(0, start - QUALIFIER_WINDOW):start].lower()
    before = re.split(r"[;.,:]\s", before)[-1]
    max_at = max((m.end() for m in MAX_RE.finditer(before)), default=-1)
    min_at = max((m.end() for m in MIN_RE.finditer(before)), default=-1)
    if max_at < 0 and min_at < 0:
        return None
    return "max" if max_at > min_at else "min"


def overlaps(span, taken):
    return any(span[0] < end and start < span[1] for start, end in taken)


def find_facts(text):
    """Суммы, проценты, даты, сроки (цифрами и словами) и размеры в тексте пункта с позициями: по ним значение можно заменить в тексте."""
    facts = []
    taken = []

    def add(fact):
        if not overlaps((fact.start, fact.end), taken):
            taken.append((fact.start, fact.end))
            facts.append(fact)

    for fact in find_dates(text):
        add(fact)
    for m in RANGE_RE.finditer(text):
        currency = currency_code(m.group(5))
        low, high = scaled(to_number(m.group(1)), m.group(2)), scaled(to_number(m.group(3)), m.group(4))
        add(Fact("money", low, currency, m.group(0), m.start(), m.end(), "min"))
        facts.append(Fact("money", high, currency, m.group(0), m.start(), m.end(), "max"))
    for m in MONEY_RE.finditer(text):
        value = scaled(to_number(m.group(1)), m.group(2))
        add(Fact("money", value, currency_code(m.group(3)), m.group(0), m.start(), m.end(), qualifier(text, m.start())))
    for m in PERCENT_RE.finditer(text):
        add(Fact("percent", to_number(m.group(1)), "%", m.group(0), m.start(), m.end(), qualifier(text, m.start())))
    for m in DURATION_RE.finditer(text):
        number = int(m.group(1))
        if number == 0 or (m.group(3).startswith("год") and number >= 1900):
            continue
        unit = UNITS[m.group(3)[:2]]
        if unit == "day" and m.group(2):
            unit = f"{DAY_KINDS[m.group(2)[:3]]}_day"
        add(Fact("duration", number, unit, m.group(0), m.start(), m.end(), qualifier(text, m.start())))
    for m in DURATION_WORDS_RE.finditer(text):
        unit = UNITS[m.group(3)[:2].lower()]
        if unit == "day" and m.group(2):
            unit = f"{DAY_KINDS[m.group(2)[:3].lower()]}_day"
        add(Fact("duration", NUMBER_WORDS[m.group(1).lower()], unit, m.group(0), m.start(), m.end(), qualifier(text, m.start())))
    for m in LENGTH_RE.finditer(text):
        add(Fact("length", to_number(m.group(1)), LENGTH_UNITS[m.group(2)[:2]], m.group(0), m.start(), m.end(), qualifier(text, m.start())))
    for fact in facts:
        fact.context = sentence_around(text, fact.start, fact.end)
    return sorted(facts, key=lambda f: f.start)


def sentence_around(text, start, end):
    left = max(text.rfind(". ", 0, start), text.rfind("\n", 0, start), text.rfind("; ", 0, start))
    right_candidates = [i for i in (text.find(". ", end), text.find("\n", end), text.find("; ", end)) if i >= 0]
    right = min(right_candidates) if right_candidates else len(text)
    sentence = text[left + 1:right + 1].strip()
    if len(sentence) <= CONTEXT_CHARS:
        return sentence
    middle = (start + end) // 2 - (left + 1)
    half = CONTEXT_CHARS // 2
    return "…" + sentence[max(0, middle - half):middle + half].strip() + "…"


def substitute(text, facts, new_values):
    """Подставить новые формулировки значений в текст пункта: facts — записи facts.jsonl, new_values = {id факта: новый текст}."""
    for fact in sorted((f for f in facts if f["id"] in new_values), key=lambda f: f["start"], reverse=True):
        text = text[:fact["start"]] + new_values[fact["id"]] + text[fact["end"]:]
    return text
