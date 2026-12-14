import re
from dataclasses import asdict, dataclass

from corpus.pdf import LETTER_NUMBER, NOT_A_REFERENCE, UPPER_START, is_heading

CLAUSE_RE = re.compile(
    r"^(?:(\d{1,2}(?:\.\d{1,3}){1,4})\.\s*|(\d{1,2}(?:\.\d{1,3}){1,4})\s+" + UPPER_START + r"|(\d{1,2})\.\s+)"
    + NOT_A_REFERENCE + r"(?=[^\d\s])"
)
LETTER_CLAUSE_RE = re.compile(r"^(" + LETTER_NUMBER + r")\.\s+" + NOT_A_REFERENCE + r"(?=[^\d\s])")
ARTICLE_RE = re.compile(r"^(?:Статья|СТАТЬЯ)\s+(\d{1,3}(?:\.\d{1,2})?)\b\.?")
ARTICLE_HEADING_RE = re.compile(r"^Статья\s+\d{1,3}(?:\.\d{1,2})?\.\s+[А-ЯЁ]")
CHAPTER_RE = re.compile(r"^(?:Глава|ГЛАВА)\s+([IVXLC]+|\d{1,2})\b\.?")
SECTION_RE = re.compile(r"^(?:Раздел|РАЗДЕЛ)\s+([IVXLC]+|\d{1,2})\b\.?")
APPENDIX_RE = re.compile(r"^(?:Приложение|ПРИЛОЖЕНИЕ)\s*№?\s*(\d{1,2})\b(?!\.?\s*к\s+(?:Таблиц|Договор|Заявлени|Полис|Приложени))")
MAX_SKIP = 2
MAX_REPEATED_HEADING = 200


@dataclass
class Clause:
    id: str
    scope: str
    number: str
    kind: str
    title: str | None
    text: str
    page_start: int
    page_end: int
    parent: str | None = None

    def to_dict(self):
        return asdict(self)


def plausible_next(current, new):
    """Номер new может идти после current: следующий подпункт, следующий пункт любого уровня (с пропуском до MAX_SKIP)."""
    if not current:
        return new[0] == 1
    if new[: len(current)] == current and len(new) > len(current) and all(x == 1 for x in new[len(current):]):
        return True
    for level in range(len(current)):
        if len(new) > level and new[:level] == current[:level] and 1 <= new[level] - current[level] <= MAX_SKIP:
            if all(x == 1 for x in new[level + 1:]):
                return True
    return False


def late_clause(path, scope, known_ids, text):
    """Пункт, оказавшийся не на своём месте из-за вёрстки колонок (4.3.3 после 4.4.1): номера ещё не было,
    а его родитель уже есть — или это заголовок раздела («11. СРОКИ …»)."""
    local_id = ".".join(map(str, path))
    if scoped(scope, local_id) in known_ids:
        return False
    if len(path) >= 2:
        return scoped(scope, ".".join(map(str, path[:-1]))) in known_ids
    return is_heading(text.split(".", 1)[1].strip()) and any(i.startswith(scoped(scope, f"{local_id}.")) for i in known_ids)


def letter_clause(number, scope, known_ids, current):
    """Пункт с буквой в номере («4.1.А.», «4.1.5.А.1.»): принимается внутри своего родителя — родитель уже открыт,
    а числовая часть номера продолжает текущую ветку нумерации. Сам номер нумерацию не сдвигает."""
    parent = number.rsplit(".", 1)[0]
    digits = tuple(int(x) for x in re.match(r"\d+(?:\.\d+)*", number).group().split("."))
    return (
        scoped(scope, number) not in known_ids and scoped(scope, parent) in known_ids
        and current[: len(digits)] == digits
    )


def scoped(scope, local_id):
    return f"{scope}/{local_id}" if scope else local_id


def title_of(text, number):
    body = text[len(number):].lstrip(" .") if number else text
    if is_heading(body) or (len(body) < 100 and not body.endswith((".", ":", ";"))):
        return body
    return None


HEADER_RULES_RE = re.compile(r"Правил[^№]{0,150}№\s*(\d{1,3}(?:[./]\d{1,2})?)(?!\d)", re.I)
RULES_TITLE_RE = re.compile(r"^ПРАВИЛА\s*№\s*(\d{1,3}(?:[./]\d{1,2})?)")


def segment(paragraphs):
    """Абзацы [(текст, страница, вид)] -> пункты; таблица (вид "table", уже в markdown) приклеивается к текущему пункту. Номер пункта принимается, только если он продолжает нумерацию,
    поэтому суммы и даты в начале абзаца («10 рабочих дней») не становятся пунктами.
    Сборник из нескольких правил делится на части по перезапуску нумерации («1. ОБЩИЕ ПОЛОЖЕНИЯ» после п. 14),
    имя части — номер правил из колонтитула (r172.3)."""
    clauses = []
    part, inner, current = "", "", ()
    parts = [""]
    header_rules = None
    first_rules = None
    known_ids = set()
    by_id = {}

    def scope():
        return "/".join(x for x in (part, inner) if x)

    def open_clause(local_id, number, kind, text, page, title):
        clause_id = scoped(scope(), local_id)
        while clause_id in known_ids:
            clause_id += "'"
        known_ids.add(clause_id)
        clauses.append(Clause(clause_id, scope(), number, kind, title, text, page, page))
        by_id[clause_id] = clauses[-1]

    for text, page, kind in paragraphs:
        found = HEADER_RULES_RE.search(text) if kind == "header" else RULES_TITLE_RE.match(text)
        if found:
            header_rules = found.group(1).replace("/", ".")
            first_rules = first_rules or header_rules
        if kind == "header":
            continue
        if kind == "table":
            if not clauses:
                open_clause("0", "", "preamble", text, page, None)
            else:
                clauses[-1].text += "\n" + text
                clauses[-1].page_end = page
            continue
        appendix = APPENDIX_RE.match(text)
        article = ARTICLE_RE.match(text)
        chapter = CHAPTER_RE.match(text)
        section = SECTION_RE.match(text)
        lettered = LETTER_CLAUSE_RE.match(text)
        clause = None if lettered else CLAUSE_RE.match(text)
        if appendix and len(text) < 250 and clauses:
            if inner != f"app{appendix.group(1)}":
                inner, current = f"app{appendix.group(1)}", ()
                open_clause("title", "", "appendix", text, page, text)
                continue
        if article and (len(text) < 300 or ARTICLE_HEADING_RE.match(text)):
            inner, current = f"st{article.group(1)}", ()
            open_clause("title", "", "article", text, page, text)
            continue
        if (chapter or section) and len(text) < 300:
            match = chapter or section
            if chapter and inner.startswith("st"):
                inner = ""
            open_clause(("гл" if chapter else "") + match.group(1), match.group(1), "section", text, page, text)
            continue
        if lettered and letter_clause(lettered.group(1), scope(), known_ids, current):
            number = lettered.group(1)
            open_clause(number, number, "clause", text, page, title_of(text, number))
            continue
        if clause:
            number = clause.group(1) or clause.group(2) or clause.group(3)
            path = tuple(int(x) for x in number.split("."))
            used = set(parts) | {f"r{first_rules}"}
            new_rules = header_rules and f"r{header_rules}" not in used
            if path == (1,) and current and is_heading(text[2:]) and (new_rules or (not inner and current[0] >= 5)):
                part = f"r{header_rules}" if new_rules else f"part{len(parts) + 1}"
                parts.append(part)
                inner, current = "", ()
            if plausible_next(current, path):
                current = path
                open_clause(number, number, "clause", text, page, title_of(text, number))
                continue
            if late_clause(path, scope(), known_ids, text):
                open_clause(number, number, "clause", text, page, title_of(text, number))
                continue
        if not clauses:
            open_clause("0", "", "preamble", text, page, None)
            continue
        last = clauses[-1]
        if clause and repeated_heading(by_id.get(scoped(scope(), number)), last, text, page):
            continue
        last.text += "\n" + text
        last.page_end = page
    if len(parts) > 1:
        name_first_part(clauses, paragraphs)
    link_parents(clauses)
    return clauses


def repeated_heading(owner, last, text, page):
    """Заголовок пункта или его родителя, повторённый на следующей странице внутри текущего пункта: левая ячейка таблицы рисков
    переносится вместе со строкой («4.1.4. «Природные и техногенные факторы» («ПТФ»).» посреди перечня п. 4.1.4)."""
    return (
        owner is not None and (last.number + ".").startswith(owner.number + ".") and page > owner.page_start
        and len(text) < MAX_REPEATED_HEADING and text == owner.text.split("\n", 1)[0]
    )


def name_first_part(clauses, paragraphs):
    first = next((HEADER_RULES_RE.search(t) for t, _, kind in paragraphs if kind == "header" and HEADER_RULES_RE.search(t)), None)
    name = "r" + first.group(1).replace("/", ".") if first else "part1"
    for clause in clauses:
        if not clause.scope.startswith(("r", "part")):
            clause.scope = f"{name}/{clause.scope}" if clause.scope else name
            clause.id = f"{name}/{clause.id}"


def link_parents(clauses):
    by_id = {c.id: c for c in clauses}
    last_section = {}
    for clause in clauses:
        if clause.kind in ("section", "part", "appendix", "article"):
            if clause.kind == "section":
                clause.parent = last_section.get(("title", clause.scope))
            last_section[clause.scope] = clause.id
            if clause.kind != "section":
                last_section[("title", clause.scope)] = clause.id
            continue
        if clause.kind != "clause":
            continue
        parts = clause.number.split(".")
        parent = None
        for cut in range(len(parts) - 1, 0, -1):
            candidate = scoped(clause.scope, ".".join(parts[:cut]))
            if candidate in by_id:
                parent = candidate
                break
        clause.parent = parent or last_section.get(clause.scope)
