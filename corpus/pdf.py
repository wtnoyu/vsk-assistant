import re
import subprocess
from collections import Counter

import pdfplumber
import pymupdf

HYPHENS = ("-", "‑", "­")
NOT_A_REFERENCE = r"(?!(?:Закон|Правил|Положени|Указани|стать|ст\.|ГК|ФЗ|НК|КоАП)\w*)"
UPPER_START = r"(?=[А-ЯЁA-Z«\"(“])"
LETTER_NUMBER = r"\d{1,2}(?:\.\d{1,3}){0,4}\.[А-ЯЁ](?:\.\d{1,3}){0,2}"
CLAUSE_START = (
    r"(?:" + LETTER_NUMBER + r"\.\s+|\d{1,2}(?:\.\d{1,3}){1,4}\.\s*|\d{1,2}(?:\.\d{1,3}){1,4}\s+" + UPPER_START + r"|\d{1,2}\.\s+)"
    + NOT_A_REFERENCE + r"(?=[^\d\s])"
)
NEW_PARAGRAPH_RE = re.compile(
    r"^(?:" + CLAUSE_START + r"|[-–—•▪]\s?|[а-яa-z]\)\s|\d{1,2}\)\s"
    r"|(?:Раздел|РАЗДЕЛ|Глава|ГЛАВА|Статья|СТАТЬЯ|Приложение|ПРИЛОЖЕНИЕ)\b)"
)
CLAUSE_NUMBER_RE = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,3}){0,4})\.?\s+\S", re.M)
PAGE_NUMBER_RE = re.compile(r"^(?:стр\.?\s*|страница\s*)?\d{1,3}(?:\s*(?:из|/)\s*\d{1,3})?$", re.I)
TOC_LINE_RE = re.compile(r"(?:\.{5,}|…{2,})\s*\d+\s*$")
EDGE_LINES = 3
MIN_HEADER_LETTERS = 5
PAGE_MARK_RE = re.compile(r"стр\.\s*#|страниц\w*\s*#|#\s*из\s*#", re.I)
DENOMINATOR_RE = re.compile(r"\d{1,3}")
COMPOUND_RE = re.compile(r"([^\W\d_]+)-([^\W\d_]+)")
WORD_END_RE = re.compile(r"([^\W\d_]+)[-‑­]$")
WORD_RE = re.compile(r"[^\W\d_]+")
COMPOUND_KEY = 4
EDITORIAL_RE = re.compile(
    r"[ \t]*\((?:(?:п|пп|абз|абзац|ч|часть|пункт|подпункт)\.?[ \t]+[^()\s;]{1,12}[ \t]+)?"
    r"(?:в ред\.|введен|утратил|абзац введен)[^()]*(?:\([^()]*\)[^()]*)*\)",
    re.I,
)
CONSULTANT_RE = re.compile(r"КонсультантПлюс: примечание\..{0,600}?\.[ \t]*(?:\n|$)", re.S)
SECTION_ROW_RE = re.compile(r"^(?:([IVXL]+)\s+)?(?:\S\s+)?Раздел\s*([IVXL]+)?\s*\.")


def normalize(text):
    text = re.sub("\u00ad(?=\n|$)", "-", text)
    return text.replace("‑", "-").replace("­", "").replace("\xa0", " ").replace(" ", " ").replace("\t", " ")


def strip_editorial(text):
    """Редакционные вставки КонсультантПлюс в законе и положениях: «(в ред. Федерального закона …)», «(п. 5 введен …)»,
    «КонсультантПлюс: примечание.» с текстом примечания — до первой строки, которая кончается точкой, не дальше 600 знаков
    (не нашлось — примечание остаётся, текст закона не теряется). Строки, от которых ничего не осталось, убираются."""
    text = EDITORIAL_RE.sub("", CONSULTANT_RE.sub("", text))
    return "\n".join(line.strip() for line in text.split("\n") if line.strip())


def join_fractions(lines):
    """Дробь в формуле, набранная в две строки («ДП = (П2 − П1) × М ,» и знаменатель «12» под ней), -> «… × М / 12,»;
    иначе знаменатель выглядит как номер страницы и теряется."""
    result = []
    for line in lines:
        if result and DENOMINATOR_RE.fullmatch(line) and "=" in result[-1] and result[-1].endswith(","):
            result[-1] = f"{result[-1][:-1].rstrip()} / {line},"
        else:
            result.append(line)
    return result


def line_key(line):
    return re.sub(r"\d+", "#", " ".join(line.split()))


def read_pages(path, sort):
    with pymupdf.open(path) as doc:
        return [
            [join_fractions([line.strip() for line in normalize(block[4]).splitlines() if line.strip()]) for block in page.get_text("blocks", sort=sort) if block[6] == 0]
            for page in doc
        ]


def order_score(pages):
    """Доля соседних номеров пунктов, идущих по порядку (4.1 -> 4.2, 4.1 -> 4.1.1): меряем, правильно ли собраны колонки."""
    text = "\n".join(line for page in pages for block in page for line in block)
    numbers = [tuple(int(x) for x in n.split(".")) for n in CLAUSE_NUMBER_RE.findall(text)]
    good = 0
    for a, b in zip(numbers, numbers[1:]):
        child = len(b) == len(a) + 1 and b[: len(a)] == a and b[-1] == 1
        sibling = len(b) <= len(a) and b[:-1] == a[: len(b) - 1] and b[-1] == a[len(b) - 1] + 1
        good += child or sibling
    return good / max(1, len(numbers) - 1), len(numbers)


def read_ordered(path):
    """Порядок чтения: родной порядок блоков PDF или сортировка сверху вниз — что даёт более связную нумерацию."""
    native, ordered = read_pages(path, sort=False), read_pages(path, sort=True)
    native_score, count = order_score(native)
    sorted_score, _ = order_score(ordered)
    if count < 15 or sorted_score > native_score:
        return ordered, "sorted"
    return native, "native"


def repeated_edge_lines(pages):
    """Колонтитулы: строки у верхнего или нижнего края, повторяющиеся на многих страницах."""
    if len(pages) < 3:
        return set()
    counts = Counter()
    for page in pages:
        lines = [line for block in page for line in block]
        counts.update({line_key(line) for line in lines[:EDGE_LINES] + lines[-EDGE_LINES:]})
    limit = max(3, 0.3 * len(pages))
    return {
        key for key, n in counts.items()
        if len(key) < 200 and sum(c.isalpha() for c in key) >= MIN_HEADER_LETTERS and (n >= limit or (n >= 3 and PAGE_MARK_RE.search(key)))
    }


def is_heading(text):
    letters = [c for c in text if c.isalpha()]
    return len(text) < 160 and len(letters) > 8 and sum(c.isupper() for c in letters) / len(letters) > 0.8


def vocabulary(lines):
    """Слова документа внутри строк: составные через дефис («дорожно-транспортного» — ключ из левой части и начала правой)
    и обычные слова — по ним решается, оставить ли дефис на переносе."""
    compounds, words = set(), set()
    for line in lines:
        compounds.update((left.lower(), right[:COMPOUND_KEY].lower()) for left, right in COMPOUND_RE.findall(line))
        words.update(word.lower() for word in WORD_RE.findall(line))
    return compounds, words


def join_lines(previous, line, known=(frozenset(), frozenset())):
    """Склейка строк абзаца. Перенос внутри слова убирается («страхо-» + «вания»), а дефис составного слова остаётся,
    если в документе это слово встречается внутри строки через дефис и ни разу слитно («дорожно-» + «транспортном»)."""
    if previous.endswith(HYPHENS) and len(previous) > 1 and previous[-2].isalpha():
        if not line[:1].islower():
            return previous + line
        compounds, words = known
        left, right = WORD_END_RE.search(previous), WORD_RE.match(line)
        if left and right:
            key = (left.group(1).lower(), right.group(0)[:COMPOUND_KEY].lower())
            if key in compounds and (left.group(1) + right.group(0)).lower() not in words:
                return previous + line
        return previous[:-1] + line
    return previous + " " + line


def starts_paragraph(previous, line, first_in_block):
    if NEW_PARAGRAPH_RE.match(line) or previous.endswith((":", "?", ";")) or is_heading(previous) != is_heading(line):
        return True
    if previous.endswith(".") and line[:1].isupper():
        return True
    return first_in_block and not line[:1].islower()


def paragraphs(pages):
    """[(текст, номер страницы, вид)] — абзацы со склеенными переносами, без номеров страниц и оглавления.
    Колонтитул страницы идёт отдельной записью вида "header": по нему видно, к каким правилам относится часть сборника."""
    drop = repeated_edge_lines(pages)
    known = vocabulary(line for page in pages for block in page for line in block)
    result = []
    last_text = None
    for page_number, page in enumerate(pages, 1):
        header_seen = False
        for block in page:
            lines = []
            for line in block:
                if line_key(line) in drop:
                    if not header_seen:
                        result.append((" ".join(line.split()), page_number, "header"))
                        header_seen = True
                elif not PAGE_NUMBER_RE.match(line) and not TOC_LINE_RE.search(line):
                    lines.append(" ".join(line.split()))
            for i, line in enumerate(lines):
                if last_text is not None and not starts_paragraph(result[last_text][0], line, i == 0):
                    text, page_start, kind = result[last_text]
                    result[last_text] = (join_lines(text, line, known), page_start, kind)
                else:
                    result.append((line, page_number, "text"))
                    last_text = len(result) - 1
    return result


def fill_merged(table):
    """pdfplumber отдаёт объединённые ячейки как None. Число, объединённое по вертикали (одна ставка на несколько строк),
    повторяем вниз; горизонтальные объединения и пустые заголовки оставляем пустыми."""
    original = [list(row) for row in table]
    rows = [[" ".join((cell or "").split()) for cell in row] for row in original]
    for r in range(1, len(rows)):
        for c, cell in enumerate(original[r]):
            above = rows[r - 1][c] if c < len(rows[r - 1]) else ""
            if cell is None and re.fullmatch(r"-?\d+(?:[.,]\d+)?", above):
                rows[r][c] = above
    return rows


def table_rows(table, repeat=True):
    """Строки таблицы pdfplumber текстом ячеек. Ячейка, объединённая по вертикали, повторяется в каждой своей строке
    (repeat=False — только в первой); объединённая по горизонтали даёт одну ячейку на строку."""
    texts = table.extract()
    last = {}
    rows = []
    for r, row in enumerate(table.rows):
        cells = []
        for c, cell in enumerate(row.cells):
            if cell is not None:
                last[c] = (cell, cell_text(texts[r][c]))
                cells.append(last[c][1])
            elif repeat and c in last and last[c][0][3] >= row.bbox[3] - 1:
                cells.append(last[c][1])
        rows.append(cells)
    return rows


def cell_text(cell):
    lines = [" ".join(line.split()) for line in normalize(cell or "").split("\n") if line.strip()]
    text = lines[0] if lines else ""
    for line in lines[1:]:
        text = join_lines(text, line)
    return text


def section_rows(path, number, repeat=True):
    """Строки таблиц от строки «Раздел <number>. …» до следующего раздела (КИД свёрстан таблицей): [ячейки]; [] — раздела в таблицах нет."""
    result, inside = [], False
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            for table in page.find_tables():
                for cells in table_rows(table, repeat):
                    found = SECTION_ROW_RE.match(cells[0]) if cells else None
                    if found:
                        inside = (found.group(1) or found.group(2)) == number
                    elif inside and any(cells):
                        result.append(cells)
    return result


def read_tables(path):
    """Страницы тарифов в порядке сверху вниз: [[("text", строка) | ("table", строки ячеек)]]."""
    pages = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            found = page.find_tables()
            outside = page
            for table in found:
                outside = outside.outside_bbox(table.bbox)
            items = [(line["top"], "text", normalize(line["text"])) for line in outside.extract_text_lines()]
            items += [(table.bbox[1], "table", fill_merged(table.extract())) for table in found]
            pages.append([(kind, value) for _, kind, value in sorted(items, key=lambda item: item[0])])
    return pages


def table_paragraphs(pages):
    """Абзацы тарифа: текст склеивается как обычно, таблица идёт отдельной записью вида "table" на своём месте."""
    result = []
    for page_number, items in enumerate(pages, 1):
        lines = []
        for kind, value in items + [("end", None)]:
            if kind == "text":
                lines.append(value)
                continue
            if lines:
                result += [(text, page_number, "text") for text, _, _ in paragraphs([[lines]])]
                lines = []
            if kind == "table" and value:
                result.append((value, page_number, "table"))
    return result


OCR_DPI = 300
MIN_TEXT_PER_PAGE = 150


def needs_ocr(pages):
    chars = sum(len(line) for page in pages for block in page for line in block)
    return not pages or chars / len(pages) < MIN_TEXT_PER_PAGE


def ocr_image(png_bytes):
    result = subprocess.run(["tesseract", "stdin", "stdout", "-l", "rus+eng", "--psm", "4"], input=png_bytes, capture_output=True, check=True)
    return normalize(result.stdout.decode("utf-8"))


def ocr_pages(path):
    """Текст сканов: каждая страница рендерится в 300 dpi и распознаётся tesseract (rus+eng)."""
    if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".gif"):
        with pymupdf.open(path) as image:
            return [ocr_image(image[0].get_pixmap(dpi=96).tobytes("png"))]
    with pymupdf.open(path) as doc:
        return [ocr_image(page.get_pixmap(dpi=OCR_DPI).tobytes("png")) for page in doc]


def pages_from_text(texts):
    """Страницы распознанного текста в формате read_pages: абзацы tesseract разделены пустыми строками."""
    return [[[l.strip() for l in block.splitlines() if l.strip()] for block in re.split(r"\n\s*\n", text) if block.strip()] for text in texts]
