import re

from corpus.facts import find_dates
from corpus.pack import rule_numbers

DOC_TYPES = [
    ("kid", r"^Ключевой информационный документ"),
    ("law", r"Федеральный закон"),
    ("regulation", r"^Положение|Базовый стандарт|^Правила ОСАГО$"),
    ("tariff", r"тарифн\w+ став|тарифов"),
    ("promo", r"^Правила проведения акции"),
    ("rules", r"^(?:Правила|Правилах|Привала|Комплексные правила)\b"),
    ("list", r"^(?:Перечень|Сведения об утраченных)"),
    ("form", r"Заявлени|Извещени|Образец|Протокол|Справка|Акт\b|Определение|Постановление|Квитанция|Талон|бланке|Accident statement"),
    ("info", r""),
]
KID_PROGRAM_RE = re.compile(r"(?:страхования|продукту)\s+(?!.*(?:страхования|продукту)\s)(.+)$")
BASED_ON_RE = re.compile(
    r"Правил[^№]{0,200}?№\s*(\d{1,3}(?:\s*[./]\s*\d{1,2})?)\s*от\s*(\d{2}\.\d{2}\.\d{4})(?:\s*(?:г\.|года))?"
    r"(?:\s*\(далее\s*[–—-]\s*([^)]{3,40})\))?"
)
ALIAS_MARK_RE = re.compile(r"[Пп]о\s+[Пп]равилам\s+([A-Za-zА-ЯЁ][A-Za-zА-ЯЁа-яё]{1,5}(?:\s*\d)?)\s*:")
CLAUSE_REF_RE = re.compile(
    r"(пункт\w*|подпункт\w*|п\.|пп\.|раздел\w*)\s+((?:\d{1,2}(?:\.\d{1,3}){0,4}(?:\s*(?:,|и|–|—|-)\s*(?:п\.\s*)?)?)+)"
    r"(?:\s*настоящих)?(?:\s+Правил\s+([A-Za-zА-ЯЁ][A-Za-zА-ЯЁа-яё]{1,5}))?"
)
MENTION_RE = re.compile(r"Правил\w*[^№.;]{0,160}№\s*(\d{1,3}(?:\s*[./]\s*\d{1,2})?)(?![\d.]\d)")
APPROVED_RE = re.compile(r"(?:УТВЕРЖД\w+|[Уу]твержд\w+|[Пп]риказ\w*)[^№]{0,120}?от\s*")
EFFECTIVE_RE = re.compile(r"(?:[Вв]веден\w*\s+в\s+действие|[Вв]ступа\w*\s+в\s+силу|[Дд]ейству\w*)\s*(?:с\s*)?")
PREVIOUS_RE = re.compile(r"предыдущ\w+\s+редакци\w+\s+от\s*")
ORDER_RE = re.compile(r"№\s*([\d]{2}\s*-\s*[\d]{2,3}\s*/\s*[\d]{1,4}\s*-\s*ОД)")
REGULATION_RE = re.compile(r"ПОЛОЖЕНИЕ\s+от\s+(\d{1,2}\s+\w+\s+\d{4})\s*г?\.?\s*N\s*(\d+-П)")
REPEALS_RE = re.compile(r"[Пп]ризнать\s+утратившим[и]?\s+силу[^.]{0,80}?Положение[^.]{0,60}?N\s*(\d+-П)")


def doc_type(title):
    return next(name for name, pattern in DOC_TYPES if re.search(pattern, title, re.I))


def kid_program(title):
    found = KID_PROGRAM_RE.search(title)
    return found.group(1).strip(" «»\"") if found else title


def normalize_number(number):
    return re.sub(r"\s*[./]\s*", ".", number)


def kid_based_on(text):
    """Правила, на основании которых составлен КИД: номер, дата редакции и сокращение («Правила КАСКО»)."""
    result = []
    for number, day, alias in BASED_ON_RE.findall(text[:3000]):
        entry = {"number": normalize_number(number), "date": find_dates(day)[0].value}
        if alias:
            entry["alias"] = " ".join(alias.split())
        if entry not in result:
            result.append(entry)
    return result


def alias_key(alias):
    """«Правила КАСКО» -> «КАСКО»: сокращение, по которому КИД ссылается на правила."""
    return alias.replace("Правила", "").strip()


def expand_numbers(text):
    numbers = []
    for part in re.split(r"\s*(?:,|\bи\b)\s*", text):
        bounds = [n.strip() for n in re.split(r"\s*[–—-]\s*", part) if re.fullmatch(r"\d{1,2}(?:\.\d{1,3}){0,4}", n.strip())]
        numbers.extend(bounds)
    return numbers


def clause_refs(text, aliases):
    """Ссылки КИД на пункты правил: «пунктах 4.2, 4.3.3 Правил КАСКО» -> {alias, number, clauses}.
    Без явного сокращения ссылка относится к правилам из последней пометки «По Правилам X:»."""
    marks = [(m.start(), m.group(1).strip()) for m in ALIAS_MARK_RE.finditer(text)]
    refs = []
    for m in CLAUSE_REF_RE.finditer(text):
        alias = m.group(3) or next((a for pos, a in reversed(marks) if pos < m.start()), None)
        if alias not in aliases:
            continue
        clauses = expand_numbers(m.group(2))
        if clauses:
            refs.append({"alias": alias, "number": aliases[alias], "clauses": clauses, "raw": " ".join(m.group(0).split())})
    return refs


def mentioned_rules(text):
    return {normalize_number(n) for n in MENTION_RE.findall(text)}


def first_date_after(pattern, text):
    for m in pattern.finditer(text):
        dates = [d for d in find_dates(text[m.end():m.end() + 40]) if d.start < 6]
        if dates:
            return dates[0].value
    return None


def rules_meta(head):
    """Даты редакции правил с титульной страницы: утверждены, введены в действие, предыдущая редакция, номер приказа."""
    meta = {
        "approved_at": first_date_after(APPROVED_RE, head),
        "effective_from": first_date_after(EFFECTIVE_RE, head),
        "previous_edition": first_date_after(PREVIOUS_RE, head),
    }
    order = ORDER_RE.search(head)
    if order:
        meta["order"] = re.sub(r"\s+", "", order.group(1))
    return {k: v for k, v in meta.items() if v}


def regulation_meta(head):
    meta = {}
    found = REGULATION_RE.search(head)
    if found:
        meta["number"] = found.group(2)
        meta["approved_at"] = find_dates(found.group(1))[0].value if find_dates(found.group(1)) else None
    repeals = REPEALS_RE.findall(head)
    if repeals:
        meta["repeals"] = sorted(set(repeals))
    return {k: v for k, v in meta.items() if v}


def rules_version(title, text):
    numbers = rule_numbers(title) or rule_numbers(" ".join(re.findall(r"ПРАВИЛА[^№]{0,80}№\s*\d{1,3}(?:[./]\d{1,2})?", text[:3000])))
    numbers = [normalize_number(n) for n in numbers]
    return [n for n in dict.fromkeys(numbers) if not any(m != n and m.startswith(n + ".") for m in numbers)]
