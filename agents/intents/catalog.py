"""Каталог версии 2: интенты, карточки, фиксированные тексты, программы, реестр противоречий, словарь.

Проверки данных (plans/v2-data.md, «Проверки») и командная строка для подготовки карточек:

    python -m agents.intents.catalog check [--intent ID]     проверить каталог целиком или одну карточку
    python -m agents.intents.catalog draft ID                черновик карточки из пунктов-источников интента
    python -m agents.intents.catalog source REF              текст исходного файла, по которому сверяется цитата пункта
    python -m agents.intents.catalog approve ID [--by NAME]  проверить карточку и поставить отметку об утверждении
    python -m agents.intents.catalog pages                   записать снимки страниц исходных PDF в data/kb/pages (нужны data/files)
"""
import argparse
import hashlib
import json
import re
import sys
from datetime import date
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agents.clients import Contract
from corpus.pdf import CONSULTANT_RE, EDITORIAL_RE

ROOT = Path(__file__).resolve().parents[2]
KB_DIR = ROOT / "data" / "kb"
CORPUS_DIR = ROOT / "data" / "corpus"
PAGES_DIR = KB_DIR / "pages"
CARD_ANSWERS = {"excerpt", "card", "matrix"}
MODEL_SLOTS = {"risk", "event"}
PRODUCTS = ("kasko", "osago", "kkm")
OUTCOMES = ("answer", "confirm", "clarify", "expert", "need_login", "refuse", "not_handled", "error")
DEFAULT_RULES = "171.6"
SHA_CHARS = 8
SENTENCE_DOCS = ("rules", "law", "regulation", "kid")
BULLET_RE = re.compile(r"(?m)^[ \t]*(?:[•▪●◦]|-(?=\s)|#{1,6}(?=\s))")
THOUSANDS_RE = re.compile(r"(?<=\d)[   ](?=\d{3}(?!\d))")
LINE_HYPHEN_RE = re.compile(r"(?<=[^\W\d_])[-‑­][ \t]*\n[ \t]*(?=[^\W\d_])")
SOFT = "­"


def numbers(text):
    """Числа текста без разделителей разрядов: «2 300 000 ₽» → 2300000, «8 800 775-15-75» → 8800, 775, 15, 75."""
    return re.findall(r"\d+", THOUSANDS_RE.sub("", str(text or "")))


def strip_editorial(text):
    """Редакционные вставки закона, одно правило для цитаты и источника: «(в ред. Федерального закона …)», примечания КонсультантПлюс."""
    return EDITORIAL_RE.sub(" ", CONSULTANT_RE.sub("", text))


def plain(text):
    """Текст для сверки: без вставок, маркеров списков и разметки, кавычки и тире одного вида, пробелы схлопнуты.
    Перенос слова в конце строки помечается мягким дефисом: «страхо-\\nвания» и «дорожно-\\nтранспортном» сверяются по-разному."""
    text = str(text).replace("\r", "").replace("\xa0", " ").replace(" ", " ").replace("‑", "-").replace(SOFT, "-")
    text = strip_editorial(text)
    text = BULLET_RE.sub(" ", text).replace("**", "")
    text = LINE_HYPHEN_RE.sub(SOFT, text)
    text = re.sub(r"[«»“”„\"]", '"', text)
    text = re.sub(r"[–—]", "—", text)
    return re.sub(r"\s+", " ", text).strip()


def quote_pattern(quote):
    """Шаблон цитаты по тексту источника: пробел может отсутствовать, дефис может стоять на месте переноса, перенос — внутри слова."""
    q = plain(quote).replace(SOFT, "-")
    parts = []
    for i, ch in enumerate(q):
        if ch == " ":
            parts.append(" ?")
        elif ch == "-":
            parts.append(f"[-{SOFT}] ?")
        else:
            parts.append(re.escape(ch))
            if ch.isalpha() and i + 1 < len(q) and q[i + 1].isalpha():
                parts.append(f"{SOFT}?")
    return "".join(parts)


def quote_problem(quote, source):
    """None — цитата дословно стоит в тексте источника; иначе — что не так."""
    if not quote or not quote.strip():
        return "пустая цитата"
    if source is None:
        return "нет текста источника"
    if not re.search(quote_pattern(quote), source):
        return "цитаты нет в тексте источника"
    joined = source.replace(SOFT, "")
    glued = [w for w in re.findall(r"[^\W\d_]{2,}", plain(quote)) if w not in joined]
    if glued:
        return f"слов нет в источнике (слитые или искажённые): {', '.join(glued[:5])}"
    return None


def contains_phrase(text, phrase):
    """Оспариваемая фраза (куски между «…» по порядку) входит в текст."""
    haystack = plain(text).replace(SOFT, "").lower()
    pieces = [p.strip(" .,;:") for p in re.split(r"…|\.\.\.", plain(phrase).replace(SOFT, "").lower())]
    pieces = [p for p in pieces if len(p) >= 3]
    if not pieces:
        return False
    position = 0
    for piece in pieces:
        found = haystack.find(piece, position)
        if found < 0:
            return False
        position = found + len(piece)
    return True


class Block(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ref: str
    quote: str
    lead: str | None = None
    scope: str | None = None


class Value(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    value: float
    unit: str
    block: int


class Calc(BaseModel):
    """Вычисление рядом с цитатой порога: days_since_concluded — дни с даты заключения договора клиента; compare — величина из сообщения."""
    model_config = ConfigDict(extra="forbid")
    kind: Literal["days_since_concluded", "compare"]
    value: str
    quantity: Literal["money", "days"] | None = None


class Variant(BaseModel):
    model_config = ConfigDict(extra="forbid")
    blocks: list[Block]
    values: list[Value] = []


class Approval(BaseModel):
    model_config = ConfigDict(extra="forbid")
    by: str
    at: date
    sources: dict[str, str]


class Applies(BaseModel):
    model_config = ConfigDict(extra="forbid")
    product: Literal["kasko", "osago", "kkm", "any"]
    rules: str | None = None


class Card(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent: str
    applies: Applies
    blocks: list[Block] = []
    variants: dict[str, Variant] = {}
    values: list[Value] = []
    calc: list[Calc] = []
    personal: list[str] = []
    policy_note: bool = False
    omit: list[str] = []
    omit_when: dict[str, str] = {}
    approved: Approval | None = None
    checked: dict[str, str] = {}

    def all_blocks(self):
        return list(self.blocks) + [b for v in self.variants.values() for b in v.blocks]

    def all_values(self):
        return list(self.values) + [v for variant in self.variants.values() for v in variant.values]

    def value(self, value_id):
        return next(v for v in self.all_values() if v.id == value_id)

    def refs(self):
        return list(dict.fromkeys(b.ref for b in self.all_blocks()))

    def docs(self):
        return list(dict.fromkeys(ref.split("#")[0] for ref in self.refs()))


class Side(BaseModel):
    model_config = ConfigDict(extra="forbid")
    refs: list[str]
    quote: str


class Contradiction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    kind: Literal["value", "reference"]
    title: str
    sides: list[Side]
    replacement: str


class Risk(BaseModel):
    model_config = ConfigDict(extra="forbid")
    clause: str
    title: str
    kid_names: list[str]
    partly_in: list[str] = []
    related: list[str] = []


class Program(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    kid: str
    names: list[str]
    rules: dict[str, str]
    risks: list[str]
    risks_quote: str
    territory_quote: str | None = None
    narrowed: dict[str, list[str]] = {}
    source: str
    main: bool = False


class Programs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    risks: dict[str, Risk]
    programs: list[Program]
    unparsed: list[dict] = []

    def by_id(self, program_id):
        return next((p for p in self.programs if p.id == program_id), None)


class Corpus:
    """Документы и пункты data/corpus без поискового индекса: адреса, страницы, контрольные суммы, тексты исходных файлов.
    Текст страниц PDF читается из снимков в репозитории: исходные файлы (data/files) в git не попадают, ответу и сверке цитат они не нужны."""

    def __init__(self, corpus_dir=CORPUS_DIR, pages_dir=PAGES_DIR):
        corpus_dir = Path(corpus_dir)
        catalog = json.loads((corpus_dir / "catalog.json").read_text(encoding="utf-8"))
        self.docs = {d["id"]: d for d in catalog["documents"]}
        self.by_key, self.children = {}, {}
        with open(corpus_dir / "clauses.jsonl", encoding="utf-8") as f:
            for line in f:
                clause = json.loads(line)
                ref = f"{clause['doc_id']}#{clause['id']}"
                self.by_key[ref] = clause
                if clause.get("parent"):
                    self.children.setdefault(f"{clause['doc_id']}#{clause['parent']}", []).append(ref)
        self.ocr_dir = corpus_dir / "ocr"
        self.pages_dir = Path(pages_dir)

    def descendants(self, ref):
        result = []
        for child in self.children.get(ref, []):
            result += [child, *self.descendants(child)]
        return result

    def source_path(self, doc_id):
        """Путь к исходному файлу документа: в catalog.json он записан с разделителем Windows, на других системах это имя одного файла."""
        return ROOT / self.docs[doc_id]["source"]["file"].replace("\\", "/")

    def doc_sha(self, doc_id):
        """Контрольная сумма источника: sha256 файла из catalog.json, у страницы сайта — sha256 её markdown-файла
        с переводами строк LF (git на Windows выдаёт тот же файл с CRLF)."""
        doc = self.docs[doc_id]
        if doc["source"].get("sha256"):
            return doc["source"]["sha256"][:SHA_CHARS]
        return hashlib.sha256(self.source_path(doc_id).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:SHA_CHARS]

    def source(self, ref):
        """Первоисточник пункта для строки «Источники»: документ, дата утверждения, место, страница файла, адрес на vsk.ru."""
        from agents.corpus_store import place_label

        clause = self.by_key.get(ref)
        if clause is None:
            return None
        doc = self.docs[clause["doc_id"]]
        page = None
        if doc["source"].get("pages"):
            page = f"{clause['page_start']}–{clause['page_end']}" if clause.get("page_end", 0) > clause["page_start"] else clause["page_start"]
        return {
            "ref": ref, "title": doc["title"], "approved_at": doc["meta"].get("approved_at"), "place": place_label(clause, doc["type"]),
            "page": page, "url": doc["source"]["urls"][0],
        }

    def snapshot_path(self, doc_id):
        """Файл снимка страниц документа: распознанный скан — data/corpus/ocr, текст PDF — data/kb/pages; имя — начало sha256 исходного файла,
        поэтому снимок изменившегося документа не подхватывается."""
        source = self.docs[doc_id]["source"]
        folder = self.ocr_dir if source.get("extraction") == "ocr" else self.pages_dir
        return folder / f"{source['sha256'][:SHA_CHARS]}.json"

    @lru_cache(maxsize=None)
    def extract_pages(self, doc_id):
        """Страницы исходного PDF текстом (без колонтитулов и номеров страниц); None — файла нет на диске."""
        from corpus.pdf import PAGE_NUMBER_RE, line_key, read_ordered, repeated_edge_lines

        path = self.source_path(doc_id)
        if not path.exists() or path.suffix.lower() != ".pdf":
            return None
        pages, _ = read_ordered(path)
        drop = repeated_edge_lines(pages)
        return ["\n".join(line for block in page for line in block if line_key(line) not in drop and not PAGE_NUMBER_RE.match(line)) for page in pages]

    @lru_cache(maxsize=None)
    def file_pages(self, doc_id):
        """Страницы исходного файла текстом: из снимка, без снимка — из самого PDF; None — нет ни снимка, ни файла (у скана — снимка)."""
        snapshot = self.snapshot_path(doc_id)
        if snapshot.exists():
            return json.loads(snapshot.read_text(encoding="utf-8"))
        if self.docs[doc_id]["source"].get("extraction") == "ocr":
            return None
        return self.extract_pages(doc_id)

    def original_problem(self, doc_id):
        """Для утверждения карточки: None — цитаты документа сверяются с первоисточником (страница сайта, распознанный скан,
        PDF на диске, с которым совпадает снимок страниц); иначе что мешает."""
        doc = self.docs[doc_id]
        if doc["type"] == "page" or doc["source"].get("extraction") == "ocr":
            return None
        pages = self.extract_pages(doc_id)
        if pages is None:
            return "исходного файла нет на диске"
        snapshot = self.snapshot_path(doc_id)
        if snapshot.exists() and json.loads(snapshot.read_text(encoding="utf-8")) != pages:
            return "снимок страниц не совпадает с исходным файлом (python -m agents.intents.catalog pages)"
        return None

    def page_section(self, ref):
        """Раздел страницы сайта из её markdown-файла (заголовок ## и текст до следующего такого заголовка)."""
        from parser.build_docs import slugify

        doc_id, _, clause_id = ref.partition("#")
        body = self.source_path(doc_id).read_text(encoding="utf-8").split("---\n", 2)[2]
        chunks = [c.strip() for c in re.split(r"\n(?=## )", body.strip()) if c.strip()]
        for i, chunk in enumerate(chunks):
            heading = chunk.splitlines()[0]
            slug = slugify(heading.lstrip("#").strip())[:50] if heading.startswith("## ") else "0"
            if clause_id in (slug, f"{slug}-{i}"):
                return chunk
        return None

    def source_text(self, ref):
        """Текст исходного файла, в котором должна стоять цитата пункта (страницы пункта и его подпунктов), для сверки; None — файла нет."""
        clause = self.by_key.get(ref)
        if clause is None:
            return None
        doc = self.docs[clause["doc_id"]]
        if doc["type"] == "page":
            section = self.page_section(ref)
            return plain(section) if section is not None else None
        pages = self.file_pages(clause["doc_id"])
        if pages is None:
            return None
        clauses = [clause, *(self.by_key[r] for r in self.descendants(ref))]
        first = min(c["page_start"] for c in clauses)
        last = max(c["page_end"] for c in clauses)
        return plain("\n".join(pages[first - 1:min(last + 1, len(pages))]))


class UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader, который не прощает повторный ключ: второе значение молча заменило бы первое."""

    def construct_mapping(self, node, deep=False):
        keys = [self.construct_object(key, deep=deep) for key, _ in node.value]
        repeated = sorted({str(k) for k in keys if keys.count(k) > 1})
        if repeated:
            raise yaml.constructor.ConstructorError(None, None, f"повторный ключ {', '.join(repeated)}", node.start_mark)
        return super().construct_mapping(node, deep)


def load_yaml(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueKeyLoader) or default


class Catalog:
    """Всё, из чего код собирает ответ: data/kb/intents.yaml, cards/*.yaml, texts.yaml, programs.yaml, contradictions.yaml, triggers.yaml."""

    def __init__(self, kb_dir=KB_DIR, corpus=None):
        self.kb_dir = Path(kb_dir)
        raw = load_yaml(self.kb_dir / "intents.yaml")
        self.meta = raw["meta"]
        self.groups = {g["id"]: g for g in raw["groups"]}
        self.intents = {i["id"]: i for i in raw["intents"]}
        self.not_in_catalog = raw.get("not_in_catalog", [])
        self.card_errors = {}
        self.cards = {}
        for path in sorted((self.kb_dir / "cards").glob("*.yaml")):
            try:
                self.cards[path.stem] = Card.model_validate(load_yaml(path))
            except ValidationError as error:
                self.card_errors[path.stem] = str(error)
        self.texts = load_yaml(self.kb_dir / "texts.yaml", {})
        programs = load_yaml(self.kb_dir / "programs.yaml")
        self.programs = Programs.model_validate(programs) if programs else Programs(risks={}, programs=[])
        self.contradictions = {c["id"]: Contradiction.model_validate(c) for c in load_yaml(self.kb_dir / "contradictions.yaml", [])}
        self.triggers = load_yaml(self.kb_dir / "triggers.yaml", {})
        self._corpus = corpus

    @cached_property
    def corpus(self):
        return self._corpus or Corpus()

    def intent(self, intent_id):
        return self.intents[intent_id]

    def group_intents(self, group_id):
        return [i for i in self.intents.values() if i["group"] == group_id]

    def model_slots(self, intent_id):
        """Слоты, значение которых называет модель (риск, вид события): {слот: [значения]}. Программу модель не заполняет."""
        slots = self.intents[intent_id].get("slots") or {}
        return {name: list(values) for name, values in slots.items() if name in MODEL_SLOTS}

    def needs_card(self, intent_id):
        intent = self.intents[intent_id]
        return intent["answer"] in CARD_ANSWERS and intent["status"] != "contested"

    def card_state(self, intent_id):
        """None — карточка годится для ответа; иначе причина сбоя: нет карточки, не утверждена, изменился источник."""
        card = self.cards.get(intent_id)
        if card is None:
            return "нет карточки"
        if card.approved is None:
            return "карточка не утверждена"
        for doc_id in card.docs():
            if doc_id not in self.corpus.docs:
                return f"нет документа {doc_id}"
            if card.approved.sources.get(doc_id) != self.corpus.doc_sha(doc_id):
                return f"изменился источник {doc_id}"
        return None

    def eye_checked(self):
        """Цитаты, сверенные глазами (отметка «eye: с. N»): код их с файлом не сверяет. Список (интент, пункт, отметка)."""
        return [(intent_id, ref, mark) for intent_id, card in self.cards.items() for ref, mark in card.checked.items() if mark.startswith("eye")]

    # --- проверки данных ---

    def check(self, only=None, sources=True):
        """Все проверки plans/v2-data.md. Возвращает список проблем; only — проверить одну карточку. sources=False — без сверки с файлами."""
        problems = []
        if only is None:
            problems += self.check_intents()
            problems += self.check_contradictions(sources)
            problems += self.check_programs(sources)
            problems += self.check_texts(sources)
            problems += self.check_triggers()
            problems += self.check_pages() if sources else []
            problems += [f"карточка {i}: не читается: {e}" for i, e in self.card_errors.items()]
        for intent_id, card in self.cards.items():
            if only is None or intent_id == only:
                problems += [f"карточка {intent_id}: {p}" for p in self.check_card(intent_id, card, sources)]
        if only and only in self.card_errors:
            problems.append(f"карточка {only}: не читается: {self.card_errors[only]}")
        return problems

    def check_intents(self):
        problems = []
        for intent_id, intent in self.intents.items():
            if intent["group"] not in self.groups:
                problems.append(f"интент {intent_id}: нет группы {intent['group']}")
            for code in intent.get("blocked_by", []) + intent.get("partly_contested", []):
                if code not in self.contradictions:
                    problems.append(f"интент {intent_id}: нет записи {code} в contradictions.yaml")
            for option in intent.get("options", []):
                if option not in self.intents:
                    problems.append(f"интент {intent_id}: вариант {option} не существует")
            if intent["status"] == "contested" and intent_id in self.cards:
                problems.append(f"интент {intent_id}: оспорен, а карточка есть")
            if intent["status"] == "contested" and not intent.get("blocked_by"):
                problems.append(f"интент {intent_id}: оспорен без blocked_by")
            if self.needs_card(intent_id) and intent["status"] == "ready":
                card = self.cards.get(intent_id)
                if card is None or card.approved is None:
                    problems.append(f"интент {intent_id}: нет утверждённой карточки")
                elif set(card.refs()) - set(intent.get("sources", [])):
                    problems.append(f"интент {intent_id}: в sources нет пунктов карточки {sorted(set(card.refs()) - set(intent.get('sources', [])))}")
            if intent["status"] == "data":
                problems.append(f"интент {intent_id}: статус data — данные не готовы ({', '.join(intent.get('needs', []))})")
        return problems

    def check_card(self, intent_id, card, sources=True):
        problems = []
        intent = self.intents.get(intent_id)
        if intent is None:
            return ["нет такого интента в intents.yaml"]
        if card.intent != intent_id:
            problems.append(f"поле intent={card.intent} не совпадает с именем файла")
        if intent["answer"] not in CARD_ANSWERS:
            problems.append(f"вид ответа {intent['answer']} не требует карточки")
        if not card.all_blocks():
            problems.append("нет блоков")
        slots = self.model_slots(intent_id)
        allowed_variants = {v for values in slots.values() for v in values}
        for name in card.variants:
            if name not in allowed_variants:
                problems.append(f"вариант {name} — не значение слота интента")
        if slots and intent["answer"] != "matrix" and set(card.variants) != allowed_variants:
            problems.append(f"у слотов {sorted(allowed_variants)} нет вариантов: {sorted(allowed_variants - set(card.variants))}")
        for code in card.omit:
            if code not in self.contradictions:
                problems.append(f"omit: нет записи {code}")
        for code, field in card.omit_when.items():
            if code not in self.contradictions:
                problems.append(f"omit_when: нет записи {code}")
            if field not in Contract.model_fields or Contract.model_fields[field].annotation not in (bool, bool | None):
                problems.append(f"omit_when: {field} — не логическое поле договора")
        for code in intent.get("partly_contested", []):
            if code not in card.omit:
                problems.append(f"интент частично оспорен ({code}), а в omit этого кода нет")
        eye = {ref for ref, mark in card.checked.items() if mark.startswith("eye")}
        omit_refs = self.omit_refs(card)
        for i, block in enumerate(card.blocks):
            problems += self.check_block(f"блок {i}", block, sources, eye, omit_refs)
        for name, variant in card.variants.items():
            for i, block in enumerate(variant.blocks):
                problems += self.check_block(f"вариант {name}, блок {i}", block, sources, eye, omit_refs)
        for value_list, blocks in [(card.values, card.blocks), *((v.values, v.blocks) for v in card.variants.values())]:
            for value in value_list:
                if value.block >= len(blocks):
                    problems.append(f"значение {value.id}: нет блока {value.block}")
                elif not self.number_in(value.value, blocks[value.block].quote):
                    problems.append(f"значение {value.id}={value.value} не стоит в цитате блока {value.block}")
        value_ids = {v.id for v in card.all_values()}
        for calc in card.calc:
            if calc.value not in value_ids:
                problems.append(f"calc: нет значения {calc.value}")
            if calc.kind == "compare" and not calc.quantity:
                problems.append("calc compare: не указан вид величины quantity")
        for name in card.personal:
            if name not in (self.texts.get("fields") or {}):
                problems.append(f"personal: поля {name} нет в texts.yaml fields")
        for n in numbers(intent["question"]):
            if not any(n in numbers(b.quote) for b in card.all_blocks()):
                problems.append(f"число {n} из формулировки интента не стоит ни в одной цитате")
        for block in card.all_blocks():
            for code, contradiction in self.contradictions.items():
                for side in contradiction.sides:
                    if contains_phrase(block.quote, side.quote):
                        problems.append(f"цитата {block.ref} содержит оспариваемую фразу {code}")
        if card.applies.rules and intent_id.startswith("kasko") and card.applies.rules != DEFAULT_RULES:
            problems.append(f"applies.rules={card.applies.rules}, а поддерживается только {DEFAULT_RULES}")
        if card.approved is not None:
            for doc_id in card.docs():
                if doc_id in self.corpus.docs and card.approved.sources.get(doc_id) != self.corpus.doc_sha(doc_id):
                    problems.append(f"approved.sources[{doc_id}] не совпадает с контрольной суммой источника {self.corpus.doc_sha(doc_id)}")
            for ref in card.refs():
                mark = card.checked.get(ref, "")
                if not (mark == "file" or mark.startswith("eye")):
                    problems.append(f"checked[{ref}]: нет отметки file или eye")
        return problems

    def check_block(self, where, block, sources, eye=(), omit_refs=()):
        """Пункт есть в корпусе, числа связок есть в цитате, цитата дословно стоит в исходном файле и не обрывается внутри предложения.
        Нет текста исходного файла — проблема. Пункт с отметкой «eye: с. N» сверен глазами по странице файла: его цитата кодом не сверяется (текстового слоя нет или он искажён)."""
        problems = []
        if block.ref not in self.corpus.by_key:
            return [f"{where}: нет пункта {block.ref} в clauses.jsonl"]
        quote_numbers = set(numbers(block.quote))
        for field in ("lead", "scope"):
            text = getattr(block, field)
            extra = [n for n in numbers(text) if n not in quote_numbers]
            if extra:
                problems.append(f"{where}: числа {extra} в {field} нет в цитате")
        if sources and block.ref not in eye:
            text = self.corpus.source_text(block.ref)
            if text is None:
                problems.append(f"{where} {block.ref}: нет текста источника (нужен файл или checked: eye)")
            else:
                problem = quote_problem(block.quote, text) or self.cut_problem(block, text, omit_refs)
                if problem:
                    problems.append(f"{where} {block.ref}: {problem}")
        return problems

    def omit_refs(self, card):
        """Пункты сторон противоречий из omit карточки: там цитата законно обрывается перед оспариваемой фразой."""
        return {ref for code in card.omit if code in self.contradictions for side in self.contradictions[code].sides for ref in side.refs}

    @staticmethod
    def cut_problem(block, text, omit_refs=()):
        """Цитата документа (не страницы сайта) — целые предложения: после неё в источнике не идёт запятая или слово со строчной буквы.
        Цитата, которая кончается двоеточием (вводная часть перечня) или точкой с запятой (пункт перечня), не обрывается."""
        if block.ref.split("/")[0] not in SENTENCE_DOCS or block.ref in omit_refs or plain(block.quote)[-1:] in (":", ";"):
            return None
        ends = [m.end() for m in re.finditer(quote_pattern(block.quote), text)]
        if not ends:
            return None
        tails = [text[end:].replace(SOFT, "").lstrip()[:1] for end in ends]
        if all(t == "," or t.islower() for t in tails):
            return f"цитата обрывается внутри предложения (дальше «{text[ends[0]:ends[0] + 40].strip()}…»)"
        return None

    @staticmethod
    def number_in(value, text):
        value = int(value) if float(value).is_integer() else value
        return str(value) in numbers(text) or str(value).replace(".", ",") in str(text)

    def check_contradictions(self, sources=True):
        problems = []
        for code, contradiction in self.contradictions.items():
            for side in contradiction.sides:
                for ref in side.refs:
                    if ref not in self.corpus.by_key:
                        problems.append(f"противоречие {code}: нет пункта {ref}")
                        continue
                    if sources:
                        text = self.corpus.source_text(ref)
                        if text is None:
                            problem = "нет текста источника (нужен файл)"
                        elif "…" in side.quote:
                            problem = None if contains_phrase(text, side.quote) else "куски цитаты не стоят в источнике по порядку"
                        else:
                            problem = quote_problem(side.quote, text)
                        if problem:
                            problems.append(f"противоречие {code}, {ref}: {problem}")
            if numbers(contradiction.replacement):
                problems.append(f"противоречие {code}: в replacement есть числа")
        return problems

    def check_programs(self, sources=True):
        problems = []
        for risk_id, risk in self.programs.risks.items():
            if risk.clause not in self.corpus.by_key:
                problems.append(f"риск {risk_id}: нет пункта {risk.clause}")
            for field in ("partly_in", "related"):
                for other in getattr(risk, field):
                    if other not in self.programs.risks or other == risk_id:
                        problems.append(f"риск {risk_id}: {field} {other} нет в словаре")
        for program in self.programs.programs:
            for risk_id in program.risks:
                if risk_id not in self.programs.risks:
                    problems.append(f"программа {program.id}: риска {risk_id} нет в словаре")
            if program.kid not in self.corpus.docs:
                problems.append(f"программа {program.id}: нет документа {program.kid}")
                continue
            if program.source != self.corpus.doc_sha(program.kid):
                problems.append(f"программа {program.id}: source не совпадает с контрольной суммой КИД")
            quotes = [("risks_quote", "I", program.risks_quote)]
            if program.territory_quote:
                quotes.append(("territory_quote", "III", program.territory_quote))
            for risk_id, narrowed in program.narrowed.items():
                if risk_id not in self.programs.risks:
                    problems.append(f"программа {program.id}: narrowed {risk_id} нет в словаре")
                quotes += [(f"narrowed {risk_id}", "II", quote) for quote in narrowed]
            for field, section, quote in quotes if sources else []:
                ref = f"{program.kid}#{section}"
                if ref not in self.corpus.by_key:
                    problems.append(f"программа {program.id}: {field}: нет пункта {ref}")
                    continue
                problem = quote_problem(quote, self.corpus.source_text(ref))
                if problem == "нет текста источника":
                    problem += " (нужен файл)"
                if problem:
                    problems.append(f"программа {program.id}: {field}: {problem}")
        return problems

    def check_texts(self, sources=True):
        """Числа фиксированных текстов: только телефон контакт-центра (он стоит в своём источнике), в названиях документов — номер документа."""
        problems = []
        contact = self.texts.get("contact") or {}
        contact_numbers = set(numbers(contact.get("text", "")))
        for section in ("frame", "outcomes", "service", "fields", "calc", "codes"):
            for name, text in (self.texts.get(section) or {}).items():
                for value in (text.values() if isinstance(text, dict) else [text]):
                    allowed = set() if section == "codes" else contact_numbers
                    extra = [n for n in numbers(re.sub(r"\{[^}]*\}", "", str(value))) if n not in allowed]
                    if extra:
                        problems.append(f"texts.yaml {section}.{name}: числа {extra} без источника")
        for doc_id, label in (self.texts.get("doc_labels") or {}).items():
            doc = self.corpus.docs.get(doc_id)
            if doc is None:
                problems.append(f"texts.yaml doc_labels.{doc_id}: нет такого документа в корпусе")
                continue
            own = set(numbers(" ".join([doc_id, doc["title"], str(doc["meta"].get("number") or "")])))
            extra = [n for n in numbers(label) if n not in own]
            if extra:
                problems.append(f"texts.yaml doc_labels.{doc_id}: числа {extra} не из названия или номера документа")
        if contact.get("ref") not in self.corpus.by_key:
            problems.append(f"texts.yaml contact: нет пункта {contact.get('ref')}")
        elif sources:
            source = self.corpus.source_text(contact["ref"])
            if source is None:
                problems.append(f"texts.yaml contact: нет текста источника {contact['ref']}")
            else:
                missing = sorted(n for n in contact_numbers if n not in numbers(source))
                if missing:
                    problems.append(f"texts.yaml contact: чисел {missing} нет в источнике {contact['ref']}")
        for intent_id, intent in self.intents.items():
            if intent["answer"] == "fixed" and intent_id not in (self.texts.get("service") or {}):
                problems.append(f"texts.yaml: нет текста служебного интента {intent_id}")
        return problems

    def check_triggers(self):
        problems = []
        for intent_id in (self.triggers.get("intents") or {}):
            if intent_id not in self.intents:
                problems.append(f"triggers.yaml: нет интента {intent_id}")
        for intent_id, slots in (self.triggers.get("slots") or {}).items():
            for slot, values in slots.items():
                allowed = set(self.model_slots(intent_id).get(slot, []))
                for value in values:
                    if value not in allowed:
                        problems.append(f"triggers.yaml: {intent_id}.{slot}={value} — нет такого значения слота")
        program_ids = {p.id for p in self.programs.programs}
        for program_id in (self.triggers.get("programs") or {}):
            if program_ids and program_id not in program_ids:
                problems.append(f"triggers.yaml: программы {program_id} нет в programs.yaml")
        return problems

    # --- снимки страниц исходных файлов ---

    def page_docs(self):
        """Документы с текстовым слоем, на которые ссылаются данные версии 2 (карточки, таблица программ, реестр противоречий):
        у каждого в data/kb/pages лежит снимок страниц."""
        refs = [ref for card in self.cards.values() for ref in card.refs()]
        refs += [ref for contradiction in self.contradictions.values() for side in contradiction.sides for ref in side.refs]
        docs = {ref.split("#")[0] for ref in refs} | {program.kid for program in self.programs.programs}
        known = self.corpus.docs
        return sorted(d for d in docs if d in known and known[d]["type"] != "page" and known[d]["source"].get("extraction") != "ocr")

    def check_pages(self):
        """Снимок страниц есть у каждого документа из page_docs, лишних снимков нет; когда исходный PDF есть на диске — снимок с ним совпадает."""
        problems = []
        expected = {self.corpus.snapshot_path(doc_id).name: doc_id for doc_id in self.page_docs()}
        for name, doc_id in expected.items():
            path = self.corpus.pages_dir / name
            if not path.exists():
                problems.append(f"снимок страниц {doc_id}: нет файла {name} (python -m agents.intents.catalog pages)")
                continue
            pages = self.corpus.extract_pages(doc_id)
            if pages is not None and pages != json.loads(path.read_text(encoding="utf-8")):
                problems.append(f"снимок страниц {doc_id}: не совпадает с исходным файлом (python -m agents.intents.catalog pages)")
        for path in sorted(self.corpus.pages_dir.glob("*.json")):
            if path.name not in expected:
                problems.append(f"снимок страниц {path.name}: документ не используется в данных версии 2")
        return problems

    def unverified_pages(self):
        """Документы, чей снимок страниц не с чем сверить: исходного PDF нет на диске (так в копии из git)."""
        return [doc_id for doc_id in self.page_docs() if not self.corpus.source_path(doc_id).exists()]

    def write_pages(self):
        """Записать снимки страниц документов из page_docs по исходным PDF, убрать снимки документов, которые больше не используются.
        Возвращает список документов, чьего исходного файла нет на диске."""
        problems, keep = [], set()
        self.corpus.pages_dir.mkdir(parents=True, exist_ok=True)
        for doc_id in self.page_docs():
            path = self.corpus.snapshot_path(doc_id)
            keep.add(path.name)
            pages = self.corpus.extract_pages(doc_id)
            if pages is None:
                problems.append(f"{doc_id}: исходного файла нет на диске")
                continue
            path.write_text(json.dumps(pages, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
        for path in self.corpus.pages_dir.glob("*.json"):
            if path.name not in keep:
                path.unlink()
        return problems

    # --- подготовка карточек ---

    def draft(self, intent_id):
        """Черновик карточки: по блоку на каждый источник интента с полным текстом пункта (его надо сократить до нужных предложений)."""
        intent = self.intents[intent_id]
        blocks = []
        for ref in intent.get("sources", []):
            clause = self.corpus.by_key.get(ref)
            text = "\n".join(self.corpus.by_key[r]["text"] for r in [ref, *self.corpus.descendants(ref)]) if clause else "НЕТ ПУНКТА"
            blocks.append({"ref": ref, "quote": text})
        product = "kkm" if intent_id.startswith("kkm") else intent_id.split(".")[0] if intent_id.split(".")[0] in PRODUCTS else "any"
        card = {"intent": intent_id, "applies": {"product": product, "rules": DEFAULT_RULES if any(r.startswith("rules/171.6") for r in intent.get("sources", [])) else None}, "blocks": blocks, "policy_note": product == "kasko"}
        return dump_card(card)

    def approve(self, intent_id, by, today=None):
        """Сверить карточку и записать отметку об утверждении: контрольные суммы источников и способ сверки каждой цитаты."""
        card = self.cards[intent_id]
        problems = [p for p in self.check_card(intent_id, card.model_copy(update={"approved": None}), sources=True)]
        checked = {}
        for ref in card.refs():
            mark = card.checked.get(ref, "")
            if mark.startswith("eye"):
                checked[ref] = mark
                continue
            problem = self.corpus.original_problem(ref.split("#")[0]) or (None if self.corpus.source_text(ref) is not None else "исходного файла нет на диске")
            if problem:
                problems.append(f"{ref}: {problem}, нужна отметка «eye: с. N» в checked")
            else:
                checked[ref] = "file"
        if problems:
            return problems
        data = card.model_dump(mode="json", exclude_none=True, exclude_defaults=True)
        data["approved"] = {"by": by, "at": (today or date.today()).isoformat(), "sources": {d: self.corpus.doc_sha(d) for d in card.docs()}}
        data["checked"] = checked
        (self.kb_dir / "cards" / f"{intent_id}.yaml").write_text(dump_card(data), encoding="utf-8")
        return []


def dump_card(data):
    return yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=1000)


def main():
    parser = argparse.ArgumentParser(description="Каталог интентов версии 2: проверка и подготовка карточек")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check")
    p.add_argument("--intent", default=None)
    p.add_argument("--no-sources", action="store_true", help="без сверки цитат с исходными файлами")
    sub.add_parser("pages")
    sub.add_parser("draft").add_argument("intent")
    sub.add_parser("source").add_argument("ref")
    p = sub.add_parser("approve")
    p.add_argument("intent", nargs="+")
    p.add_argument("--by", default="claude")
    args = parser.parse_args()
    catalog = Catalog()
    if args.command == "check":
        problems = catalog.check(only=args.intent, sources=not args.no_sources)
        eye = [e for e in catalog.eye_checked() if args.intent is None or e[0] == args.intent]
        print("\n".join(problems) or f"ok (цитат, сверенных глазами: {len(eye)})")
        if problems:
            print(f"цитат, сверенных глазами: {len(eye)}")
        for intent_id, ref, mark in eye:
            print(f"  {intent_id} {ref}: {mark}")
        missing = [] if args.no_sources else catalog.unverified_pages()
        if missing:
            print(f"исходных PDF нет на диске: {len(missing)} из {len(catalog.page_docs())} — цитаты этих документов сверены по снимкам страниц data/kb/pages")
        sys.exit(1 if problems else 0)
    if args.command == "pages":
        problems = catalog.write_pages()
        print("\n".join(problems) or f"снимков страниц: {len(catalog.page_docs())}")
        sys.exit(1 if problems else 0)
    if args.command == "draft":
        print(catalog.draft(args.intent))
    if args.command == "source":
        print(catalog.corpus.source_text(args.ref))
    if args.command == "approve":
        failed = False
        for intent_id in args.intent:
            problems = catalog.approve(intent_id, args.by)
            print(f"{intent_id}: " + ("утверждена" if not problems else "\n  " + "\n  ".join(problems)))
            failed = failed or bool(problems)
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
