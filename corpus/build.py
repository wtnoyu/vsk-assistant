import json
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date

import docx
import openpyxl
import pymupdf
import yaml

from corpus import meta as m
from corpus.facts import Fact, find_facts, to_number
from corpus.pack import ROOT, load_files, load_pack, select_files
from corpus.pdf import needs_ocr, ocr_pages, pages_from_text, paragraphs, read_ordered, read_tables, section_rows, strip_editorial, table_paragraphs
from corpus.structure import Clause, segment
from parser.build_docs import slugify

OUT_DIR = ROOT / "data" / "corpus"
OCR_DIR = OUT_DIR / "ocr"
PAGE_DIRS = (ROOT / "data" / "docs", ROOT / "data" / "extra")
SITE = "https://www.vsk.ru"
ASSET_RE = re.compile(r"cms/assets/([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})")
HEADER_DATE_RE = re.compile(r"Правил[^№]{0,150}№\s*(\d{1,3}(?:[./]\d{1,2})?)\s*от\s*(\d{2}\.\d{2}\.\d{4})")
LAW_RE = re.compile(r"N\s*(\d+-ФЗ)")
NUMBER_CELL_RE = re.compile(r"^-?\d+(?:[.,]\d+)?$")
OUTPUT_FILES = ("catalog.json", "clauses.jsonl", "facts.jsonl", "relations.jsonl")
EDITORIAL_TYPES = ("law", "regulation")
PREMIUM_SECTION = "V"


@dataclass
class Document:
    id: str
    type: str
    title: str
    products: list
    clauses: list
    meta: dict = field(default_factory=dict)
    source: dict = field(default_factory=dict)
    tables: list = field(default_factory=list)
    reasons: list = field(default_factory=list)

    @property
    def text(self):
        return "\n".join(c.text for c in self.clauses)

    def clause_ids(self):
        return {c.id for c in self.clauses}


def first_page_text(entry):
    if entry.path.suffix.lower() != ".pdf":
        return ""
    with pymupdf.open(entry.path) as doc:
        return doc[0].get_text() if len(doc) else ""


def cached_ocr(entry):
    path = OCR_DIR / f"{entry.sha[:8]}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    texts = ocr_pages(entry.path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(texts, ensure_ascii=False, indent=0), encoding="utf-8")
    return texts


def office_paragraphs(path):
    if path.suffix == ".docx":
        document = docx.Document(path)
        lines = [p.text for p in document.paragraphs]
        lines += [" | ".join(c.text.strip() for c in row.cells if c.text.strip()) for t in document.tables for row in t.rows]
    else:
        workbook = openpyxl.load_workbook(path, read_only=True)
        lines = [" | ".join(str(v).strip() for v in row if v is not None and str(v).strip()) for ws in workbook for row in ws.iter_rows(values_only=True)]
    return [(" ".join(line.split()), 1, "text") for line in lines if line.strip()]


def extract(entry, doc_type):
    """Текст файла -> (абзацы, способ, страниц, таблицы)."""
    suffix = entry.path.suffix.lower()
    if suffix in (".docx", ".xlsx"):
        return office_paragraphs(entry.path), suffix[1:], 1, []
    if suffix in (".jpg", ".jpeg", ".png", ".gif"):
        texts = cached_ocr(entry)
        return paragraphs(pages_from_text(texts)), "ocr", 1, []
    if entry.path.stat().st_size and doc_type == "tariff":
        pages = read_tables(entry.path)
        paras = [(render_table(v) if kind == "table" else v, page, kind) for v, page, kind in table_paragraphs(pages)]
        tables = [{"page": page, "rows": rows} for rows, page, kind in table_paragraphs(pages) if kind == "table"]
        return paras, "pdfplumber", len(pages), tables
    try:
        pages, order = read_ordered(entry.path)
    except pymupdf.FileDataError:
        return [], "broken", 0, []
    if pages and needs_ocr(pages):
        return paragraphs(pages_from_text(cached_ocr(entry))), "ocr", len(pages), []
    return paragraphs(pages), f"text-{order}", len(pages), []


def apply_text_fixes(paras, fixes, key):
    """Ручные поправки текста из pack.yaml (text_fixes); поправка, которой нет в тексте, — ошибка: файл изменился."""
    for fix in fixes:
        if not any(fix.find in text for text, _, _ in paras):
            raise ValueError(f"text_fixes {key}: нет текста «{fix.find}»")
    result = []
    for text, page, kind in paras:
        for fix in fixes:
            text = text.replace(fix.find, fix.replace)
        result.append((text, page, kind))
    return result


def strip_clauses(clauses):
    for clause in clauses:
        clause.text = strip_editorial(clause.text)
        if clause.title:
            clause.title = strip_editorial(clause.title) or None


def alnum(text):
    return Counter(ch for ch in text if ch.isalnum())


def render_rows(rows):
    """Строки таблицы раздела: подряд идущие строки из нескольких ячеек — таблица markdown, строка из одной ячейки — абзац."""
    lines, table = [], []
    for cells in rows + [[]]:
        if len(cells) > 1:
            table.append(cells)
            continue
        if table:
            lines.append(render_table(table))
            table = []
        if cells:
            lines.append(cells[0])
    return "\n".join(lines)


def kid_premium_table(path, clauses):
    """Раздел V КИД (возврат премии) из таблицы pdfplumber: «основание | сумма» в одной строке, сумма из объединённой ячейки
    повторена у каждого основания. Текст подменяется, только если в таблице те же буквы и цифры, что в тексте раздела;
    иначе остаётся текст, а причина идёт в отчёт сборки."""
    clause = next((c for c in clauses if c.kind == "section" and c.number == PREMIUM_SECTION), None)
    if clause is None:
        return "нет раздела V"
    title, _, body = clause.text.partition("\n")
    unique = section_rows(path, PREMIUM_SECTION, repeat=False)
    if not unique or alnum(body) != alnum("".join(cell for row in unique for cell in row)):
        return "таблица раздела V не совпала с текстом"
    clause.text = title + "\n" + render_rows(section_rows(path, PREMIUM_SECTION))
    return "pdfplumber"


def base_id(doc_type, title, version, head):
    if doc_type == "kid":
        return f"kid/{slugify(m.kid_program(title))[:60]}"
    if doc_type == "rules":
        return "rules/" + ("+".join(version) if version else slugify(title)[:50])
    if doc_type == "regulation":
        number = m.regulation_meta(head).get("number")
        return "regulation/" + (slugify(number) if number else slugify(title)[:50])
    if doc_type == "law":
        found = LAW_RE.search(head)
        return "law/" + (slugify(found.group(1)) if found else slugify(title)[:50])
    if doc_type == "tariff":
        numbers = [n.split(".")[0] for n in m.mentioned_rules(head)]
        return "tariff/" + (numbers[0] if numbers else slugify(title)[:50])
    return f"{doc_type}/{slugify(title)[:60]}"


def file_documents(pack, today):
    files = load_files()
    selected = select_files(pack, files, first_page_text)
    documents = []
    for entry in selected:
        override = pack.overrides.get(entry.sha[:8], {})
        title = override.get("title", entry.title)
        doc_type = override.get("type") or m.doc_type(title)
        paras, method, page_count, tables = extract(entry, doc_type)
        paras = apply_text_fixes(paras, pack.text_fixes.get(entry.sha[:8], []), entry.sha[:8])
        clauses = segment(paras) if paras else []
        if doc_type in EDITORIAL_TYPES:
            strip_clauses(clauses)
        text = "\n".join(t for t, _, _ in paras)
        head = text[:4000]
        version = m.rules_version(title, text) if doc_type == "rules" else []
        meta = {}
        if doc_type == "rules":
            meta = {"version": version, **m.rules_meta(head)}
            parts = {n.replace("/", "."): d for n, d in HEADER_DATE_RE.findall(text)}
            if len(version) > 1:
                meta["composition"] = [{"number": n, **({"date": m.find_dates(parts[n])[0].value} if n in parts else {})} for n in version]
        elif doc_type == "regulation":
            meta = m.regulation_meta(head)
        elif doc_type == "kid":
            based_on = m.kid_based_on(text)
            meta = {"program": m.kid_program(title), "based_on": based_on}
            if method.startswith("text"):
                meta["premium_table"] = kid_premium_table(entry.path, clauses)
        meta.update({k: v for k, v in override.items() if k not in ("title", "type")})
        sections = entry.sections
        status = "archive" if sections and all(s.endswith(":archive") for s in sections) else "current"
        documents.append(Document(
            id=override.get("id") or base_id(doc_type, title, version, head),
            type=doc_type,
            title=title,
            products=sorted(entry.products),
            clauses=clauses,
            meta={**meta, "site_status": status},
            tables=tables,
            reasons=entry.reasons,
            source={
                "file": str(entry.path.relative_to(ROOT)),
                "sha256": entry.sha,
                "urls": [f"{SITE}/cms/assets/{a}" for a in entry.asset_ids],
                "site_sections": sections or [f"page:{s}" for s in entry.sources],
                "pages": page_count,
                "extraction": method,
                "checked_at": today,
            },
        ))
    return documents


def page_documents(pack):
    documents = []
    for source, product in pack.select.pages.items():
        for directory in PAGE_DIRS:
            for path in sorted((directory / source).rglob("*.md")) if (directory / source).exists() else []:
                _, front, body = path.read_text(encoding="utf-8").split("---\n", 2)
                meta = yaml.safe_load(front)
                clauses = page_clauses(body)
                assets = sorted(set(ASSET_RE.findall(body)) | {a for d in meta.get("documents") or [] for a in ASSET_RE.findall(d["url"])})
                documents.append(Document(
                    id=f"page/{meta['id']}",
                    type="page",
                    title=meta["title"],
                    products=[product],
                    clauses=clauses,
                    meta={"page_kind": meta["doc_type"], "tags": meta.get("tags", []), "site_status": "current", "links_assets": assets},
                    reasons=[f"страница сайта {source}"],
                    source={"file": str(path.relative_to(ROOT)), "urls": [meta["source_url"]], "site_sections": [f"page:{source}"], "extraction": "cms", "checked_at": meta["fetched_at"]},
                ))
    return documents


def page_clauses(body):
    """Страница сайта -> пункты по заголовкам ## (вводный текст до первого заголовка — пункт 0)."""
    clauses = []
    for i, chunk in enumerate(re.split(r"\n(?=## )", body.strip())):
        lines = chunk.strip().splitlines()
        if not lines:
            continue
        heading = lines[0].lstrip("#").strip() if lines[0].startswith("## ") else None
        clause_id = slugify(heading)[:50] if heading else "0"
        clauses.append(Clause(clause_id if clause_id not in {c.id for c in clauses} else f"{clause_id}-{i}", "", "", "section" if heading else "preamble", heading, chunk.strip(), 1, 1))
    return clauses


def assign_unique_ids(documents):
    counts = Counter(d.id for d in documents)
    for doc in documents:
        if counts[doc.id] > 1:
            suffix = doc.meta.get("approved_at") or doc.meta.get("effective_from") or doc.source.get("sha256", "")[:8]
            doc.id = f"{doc.id}@{suffix}"
    counts = Counter(d.id for d in documents)
    for doc in documents:
        if counts[doc.id] > 1:
            doc.id = f"{doc.id}-{doc.source['sha256'][:6]}"


def version_key(version):
    return tuple(int(x) for x in version.split(".")) if version else ()


def build_families(pack, documents):
    """Семейства правил: все редакции одного номера (171.1 … 171.6) и сборники с ним; отмечаем последнюю редакцию."""
    families = defaultdict(list)
    for doc in documents:
        if doc.type != "rules":
            continue
        version = doc.meta.get("version") or []
        majors = [n.split(".")[0] for n in version]
        family = next((n for n in majors if n in pack.rule_families), majors[0] if majors else slugify(doc.products[0] if doc.products else doc.title))
        doc.meta["family"] = f"rules/{family}"
        families[f"rules/{family}"].append(doc)
    result = []
    for family_id, docs in sorted(families.items()):
        standalone = [d for d in docs if len(d.meta.get("version") or []) <= 1]
        ordered = sorted(standalone, key=lambda d: (version_key((d.meta.get("version") or [""])[0]), d.meta.get("approved_at") or d.meta.get("effective_from") or ""))
        for d in docs:
            d.meta["latest_in_family"] = bool(ordered) and d is ordered[-1]
        for older, newer in zip(ordered, ordered[1:]):
            older.meta.setdefault("next_version", newer.id)
            newer.meta.setdefault("previous_version", older.id)
        number = family_id.split("/")[1]
        result.append({
            "id": family_id,
            "kind": "rules",
            "product": pack.rule_families.get(number) or pack.referenced_rules.get(number) or (docs[0].products[0] if docs[0].products else None),
            "versions": [
                {"doc_id": d.id, "version": "+".join(d.meta.get("version") or []) or None, "approved_at": d.meta.get("approved_at"),
                 "effective_from": d.meta.get("effective_from"), "site_status": d.meta["site_status"], "latest": d.meta["latest_in_family"],
                 "combined": len(d.meta.get("version") or []) > 1}
                for d in ordered + [d for d in docs if d not in standalone]
            ],
        })
    return result


def rules_index(documents):
    """Номер редакции -> документ: отдельные правила важнее сборников, действующие на сайте важнее архивных."""
    index = {}
    for doc in sorted(documents, key=lambda d: (len(d.meta.get("version") or []) > 1, d.meta["site_status"] == "archive")):
        for number in doc.meta.get("version") or []:
            index.setdefault(number, doc)
    return index


def edition_in_force(documents, family, on_date):
    """Редакция семейства, действовавшая на дату (последняя утверждённая не позже неё); без даты — последняя."""
    editions = [
        d for d in documents
        if d.meta.get("family") == f"rules/{family}" and len(d.meta.get("version") or []) <= 1 and d.meta.get("approved_at")
    ]
    if on_date:
        editions = [d for d in editions if d.meta["approved_at"] <= on_date] or editions
    return max(editions, key=lambda d: d.meta["approved_at"], default=None)


def scope_for(doc, number):
    version = doc.meta.get("version") or []
    return f"r{number}/" if len(version) > 1 else ""


def build_relations(documents):
    by_asset = {}
    for doc in documents:
        for url in doc.source.get("urls", []):
            for asset in ASSET_RE.findall(url):
                by_asset[asset] = doc.id
    rules = rules_index(documents)
    relations, gaps = [], []

    def add(source, target, kind, **extra):
        relation = {"source": source, "target": target, "type": kind, **extra}
        if relation not in relations:
            relations.append(relation)

    for doc in documents:
        for asset in doc.meta.get("links_assets", []):
            if asset in by_asset:
                add(doc.id, by_asset[asset], "links_to")
        for older_key, kind in (("previous_version", "previous_version"),):
            if doc.meta.get(older_key):
                add(doc.id, doc.meta[older_key], kind)
        for part in doc.meta.get("composition", []):
            target = rules.get(part["number"])
            if target and target is not doc and len(target.meta.get("version") or []) == 1:
                add(doc.id, target.id, "includes", number=part["number"])
        if doc.type == "kid":
            aliases = {}
            for basis in doc.meta.get("based_on", []):
                target = rules.get(basis["number"])
                if basis.get("alias"):
                    aliases[m.alias_key(basis["alias"])] = basis["number"]
                if target:
                    add(doc.id, target.id, "based_on", number=basis["number"], date=basis["date"])
                    if target.meta.get("approved_at") and target.meta["approved_at"] != basis["date"] and len(target.meta.get("version") or []) == 1:
                        gaps.append({"doc_id": doc.id, "problem": f"КИД ссылается на правила {basis['number']} от {basis['date']}, у документа на сайте дата {target.meta['approved_at']}"})
                else:
                    gaps.append({"doc_id": doc.id, "problem": f"КИД основан на правилах № {basis['number']} от {basis['date']}, их нет на сайте"})
            refs = m.clause_refs(doc.text, aliases)
            doc.meta["clause_refs"] = refs
            for ref in refs:
                target = rules.get(ref["number"])
                if not target:
                    continue
                prefix = scope_for(target, ref["number"])
                ids = target.clause_ids()
                found = [c for c in ref["clauses"] if f"{prefix}{c}" in ids or any(i.startswith(f"{prefix}{c}.") for i in ids)]
                add(doc.id, target.id, "cites", clauses=[f"{prefix}{c}" for c in found], missing=[c for c in ref["clauses"] if c not in found])
        if doc.type == "tariff":
            numbers = sorted(m.mentioned_rules(doc.text[:600])) or [doc.id.split("/")[1]]
            for number in numbers:
                target = rules.get(number) or edition_in_force(documents, number, doc.meta.get("approved_at"))
                if target:
                    add(doc.id, target.id, "appendix_of", number=number)
        if doc.type in ("rules", "regulation", "promo", "info", "page"):
            own = set(doc.meta.get("version") or [])
            for number in sorted(m.mentioned_rules(doc.text) - own):
                target = rules.get(number)
                if target and target is not doc:
                    add(doc.id, target.id, "mentions", number=number)
    return relations, gaps


def clause_family_key(doc, clause_id):
    """Ключ пункта, общий для редакций: rules/171#4.2.1 у 171.5 и 171.6; у сборника — по семейству части."""
    if doc.type != "rules":
        return f"{doc.id}#{clause_id}"
    scope, _, local = clause_id.partition("/") if clause_id.startswith("r") and "/" in clause_id else ("", "", clause_id)
    family = scope[1:].split(".")[0] if scope else doc.meta.get("family", doc.id).split("/")[1]
    return f"rules/{family}#{local}"


def escape_cell(cell):
    return cell.replace("|", "\\|")


def render_table(rows):
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(escape_cell(c) for c in rows[0]) + " |", "|" + " --- |" * width]
    lines += ["| " + " | ".join(escape_cell(c) for c in row) + " |" for row in rows[1:]]
    return "\n".join(lines)


def table_facts(doc):
    """Числа из ячеек таблиц тарифа: значение, строка, столбец и позиция ячейки в тексте пункта с таблицей."""
    facts = []
    for t_index, table in enumerate(doc.tables, 1):
        rows = [r + [""] * (max(len(x) for x in table["rows"]) - len(r)) for r in table["rows"]]
        rendered = render_table(table["rows"])
        clause = next((c for c in doc.clauses if rendered in c.text), None)
        if clause is None or len(rows) < 2:
            continue
        offset = clause.text.index(rendered)
        lines = rendered.split("\n")
        header = rows[0]
        for r_index, row in enumerate(rows):
            line_start = offset + sum(len(l) + 1 for l in lines[: r_index + (1 if r_index else 0)])
            if r_index == 0:
                continue
            cells = [escape_cell(c) for c in row]
            for c_index, cell in enumerate(row):
                if c_index == 0 or not NUMBER_CELL_RE.match(cell):
                    continue
                start = line_start + 2 + sum(len(x) + 3 for x in cells[:c_index])
                facts.append(Fact(
                    kind="table_value", value=to_number(cell), unit=None, raw=cell, start=start, end=start + len(cell),
                    clause_id=clause.id, page=table["page"], row=row[0], column=header[c_index],
                    context=f"таблица {t_index}, строка «{row[0]}», столбец «{header[c_index]}»",
                ))
    return facts


def collect_facts(doc):
    result = []
    if doc.meta.get("facts") is False:
        return result
    for clause in doc.clauses:
        counters = Counter()
        for fact in find_facts(clause.text):
            counters[fact.kind] += 1
            fact.doc_id, fact.clause_id, fact.page = doc.id, clause.id, clause.page_start
            fact.id = f"{doc.id}#{clause.id}#{fact.kind}{counters[fact.kind]}"
            fact.key = f"{clause_family_key(doc, clause.id)}#{fact.kind}{counters[fact.kind]}"
            result.append(fact)
    counters = Counter()
    for fact in table_facts(doc):
        counters[fact.clause_id] += 1
        fact.doc_id = doc.id
        fact.id = f"{doc.id}#{fact.clause_id}#table_value{counters[fact.clause_id]}"
        fact.key = f"{doc.id}#{fact.clause_id}#{fact.row}#{fact.column}"
        result.append(fact)
    return result


def render_markdown(doc):
    front = {
        "id": doc.id,
        "type": doc.type,
        "title": doc.title,
        "products": doc.products,
        "source_url": (doc.source.get("urls") or [""])[0],
        **{k: doc.meta[k] for k in ("version", "approved_at", "effective_from", "site_status", "latest_in_family", "program") if k in doc.meta},
    }
    lines = ["---", yaml.safe_dump(front, allow_unicode=True, sort_keys=False, width=1000).strip(), "---", "", f"# {doc.title}", ""]
    for clause in doc.clauses:
        text = clause.text
        if doc.type != "page" and clause.kind in ("section", "part", "appendix", "article"):
            first, _, rest = text.partition("\n")
            text = f"## {first}" + (f"\n{rest}" if rest else "")
        elif doc.type != "page" and clause.kind == "clause" and "." not in clause.number and clause.title:
            first, _, rest = text.partition("\n")
            text = f"## {first}" + (f"\n{rest}" if rest else "")
        lines += [text, ""]
    if not doc.clauses and not doc.tables:
        lines += ["Текст документа не извлечён: файл без текста.", ""]
    return "\n".join(lines)


def product_tree(pack, documents, families):
    tree = []
    for product in pack.products:
        docs = [d for d in documents if product.id in d.products]
        tree.append({
            **product.model_dump(),
            "families": [f["id"] for f in families if f["product"] == product.id],
            "documents": {t: sorted(d.id for d in docs if d.type == t) for t in sorted({d.type for d in docs})},
        })
    return tree


def document_entry(doc, facts_count):
    return {
        "id": doc.id,
        "type": doc.type,
        "title": doc.title,
        "products": doc.products,
        "meta": doc.meta,
        "source": doc.source,
        "included_because": doc.reasons,
        "stats": {"clauses": len(doc.clauses), "chars": len(doc.text), "tables": len(doc.tables), "facts": facts_count},
    }


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def kid_products(pack, documents):
    families = {**pack.rule_families, **pack.referenced_rules}
    for doc in documents:
        if doc.type == "kid":
            found = {families.get(b["number"].split(".")[0]) or families.get(b["number"]) for b in doc.meta.get("based_on", [])}
            doc.products = sorted((set(doc.products) | found) - {None})


def build(today=None):
    today = today or date.today().isoformat()
    pack = load_pack()
    documents = file_documents(pack, today) + page_documents(pack)
    kid_products(pack, documents)
    excluded = [
        {"title": d.title, "file": d.source["file"], "reason": "КИД составлен по правилам вне пакета: " + ", ".join(b["number"] for b in d.meta.get("based_on", [])) or "нет"}
        for d in documents if d.type == "kid" and not d.products
    ]
    documents = [d for d in documents if d.products]
    assign_unique_ids(documents)
    families = build_families(pack, documents)
    relations, gaps = build_relations(documents)
    for doc in documents:
        if doc.meta.get("premium_table", "pdfplumber") != "pdfplumber":
            gaps.append({"doc_id": doc.id, "problem": f"раздел V КИД оставлен текстом: {doc.meta['premium_table']}"})
        if not doc.clauses and not doc.tables:
            gaps.append({"doc_id": doc.id, "problem": f"текст не извлечён ({doc.source.get('extraction')}, страниц: {doc.source.get('pages')})"})
    facts = {doc.id: collect_facts(doc) for doc in documents}
    grouped = defaultdict(list)
    for gap in gaps:
        grouped[gap["problem"]].append(gap["doc_id"])
    gaps = [{"problem": problem, "doc_ids": sorted(ids)} for problem, ids in grouped.items()]

    docs_dir = OUT_DIR / "docs"
    if docs_dir.exists():
        shutil.rmtree(docs_dir)
    for doc in documents:
        path = docs_dir / f"{doc.id}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown(doc), encoding="utf-8")
    (docs_dir / "index.md").write_text(render_index(pack, documents), encoding="utf-8")

    catalog = {
        "pack": {**pack.meta, "built_at": today},
        "stats": {
            "documents": len(documents),
            "by_type": dict(Counter(d.type for d in documents).most_common()),
            "clauses": sum(len(d.clauses) for d in documents),
            "facts": sum(len(f) for f in facts.values()),
            "facts_by_kind": dict(Counter(f.kind for fs in facts.values() for f in fs).most_common()),
            "relations": dict(Counter(r["type"] for r in relations).most_common()),
        },
        "products": product_tree(pack, documents, families),
        "families": families,
        "documents": [document_entry(d, len(facts[d.id])) for d in sorted(documents, key=lambda d: d.id)],
        "gaps": gaps,
        "excluded": excluded,
    }
    (OUT_DIR / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=1), encoding="utf-8")
    write_jsonl(OUT_DIR / "clauses.jsonl", ({"doc_id": d.id, **c.to_dict()} for d in documents for c in d.clauses))
    write_jsonl(OUT_DIR / "facts.jsonl", (f.to_dict() for d in documents for f in facts[d.id]))
    write_jsonl(OUT_DIR / "relations.jsonl", relations)
    return catalog


def render_index(pack, documents):
    lines = ["---", "id: index", "title: Корпус КАСКО/ОСАГО", "source_url: ''", "---", "", "# Корпус КАСКО/ОСАГО", ""]
    for product in pack.products:
        docs = sorted((d for d in documents if product.id in d.products), key=lambda d: (d.type, d.id))
        if not docs:
            continue
        lines += [f"## {product.name} ({product.relation})", ""]
        lines += [f"- {d.id} — {d.title}" + (f" [{d.meta['site_status']}]" if d.meta.get("site_status") == "archive" else "") for d in docs]
        lines.append("")
    return "\n".join(lines)
