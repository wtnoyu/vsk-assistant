import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from bs4 import BeautifulSoup

from parser.cms import BASE_URL
from parser.fetch import RAW_DIR
from parser.registry import load_registry
from parser.tags import count_tags, select_tags

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUTPUT_DIRS = {"core": DATA_DIR / "docs", "extra": DATA_DIR / "extra"}
BLOCK_TAGS = ["p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "tr", "table", "blockquote"]
PRODUCT_CASE_FIELDS = ["descriptionContent", "content", "officeTitle", "officeSubtitle", "mobileAppTitle"]
CARD_SECTION_FIELDS = ["descriptionContent", "sectionContent", "officeContent", "mobileDescription"]

UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
ASSET_LINK_RE = re.compile(r"cms/assets/([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})")
DOCUMENT_KEY_WORDS = ("file", "document", "attachment", "doc")
MEDIA_KEY_WORDS = ("image", "icon", "logo", "background", "photo", "picture", "video", "preview", "avatar")
GENERIC_SKIP_KEYS = {"id", "sort", "status", "order", "classname", "buttontext", "buttonlink", "link", "url", "language", "languages_code", "code", "name_en"}

TRANSLIT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e", "ж": "zh", "з": "z", "и": "i",
    "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
    "у": "u", "ф": "f", "х": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sch", "ъ": "", "ы": "y", "ь": "",
    "э": "e", "ю": "yu", "я": "ya",
}


@dataclass
class Doc:
    id: str
    source: str
    source_name: str
    doc_type: str
    title: str
    source_url: str
    fetched_at: str
    body: str
    documents: list = field(default_factory=list)
    tags: list = field(default_factory=list)

    def meta(self):
        return {
            "id": self.id,
            "product": self.source,
            "product_name": self.source_name,
            "doc_type": self.doc_type,
            "title": self.title,
            "source_url": self.source_url,
            "fetched_at": self.fetched_at,
            "tags": self.tags,
            "documents": self.documents,
        }

    def render(self):
        front = yaml.safe_dump(self.meta(), allow_unicode=True, sort_keys=False, width=1000).strip()
        return f"---\n{front}\n---\n\n{self.body.strip()}\n"


def html_to_text(html):
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    for li in reversed(soup.find_all("li")):
        item = " ".join(li.get_text(" ").split())
        li.replace_with(f"\n- {item}\n" if item else "")
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for block in soup.find_all(BLOCK_TAGS):
        block.insert_after("\n")
    lines = [" ".join(line.split()) for line in soup.get_text().splitlines()]
    return "\n".join(line for line in lines if line)


def html_links(html):
    if not html:
        return []
    links = []
    for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
        href = a["href"]
        if "cms/assets/" in href:
            url = href if href.startswith("http") else f"{BASE_URL}/{href.lstrip('/')}"
            links.append({"title": " ".join(a.get_text(" ").split()) or url, "url": url})
    return links


def slugify(text):
    latin = "".join(TRANSLIT.get(ch, ch) for ch in (text or "").lower())
    return re.sub(r"[^a-z0-9]+", "-", latin).strip("-")


def russian(translations):
    for t in translations or []:
        if (t.get("language") or {}).get("code", "").startswith("ru"):
            return t
    return {}


def file_link(file_info):
    return {"title": " ".join((file_info.get("title") or "").split()), "url": f"{BASE_URL}/cms/assets/{file_info['id']}"}


def is_document_key(key):
    key = key.lower()
    return any(w in key for w in DOCUMENT_KEY_WORDS) and not any(w in key for w in MEDIA_KEY_WORDS)


def collect_file_refs(payload):
    refs = {}

    def add(file_id, title="", filename="", file_type="", filesize=None):
        if not isinstance(file_id, str) or not UUID_RE.fullmatch(file_id):
            return
        ref = refs.setdefault(file_id, {"id": file_id, "title": "", "filename": "", "type": "", "filesize": None})
        ref["title"] = ref["title"] or " ".join((title or "").split())
        ref["filename"] = ref["filename"] or filename or ""
        ref["type"] = ref["type"] or file_type or ""
        ref["filesize"] = ref["filesize"] or (int(filesize) if str(filesize or "").isdigit() else None)

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(value, dict) and (key == "directus_files_id" or is_document_key(key)):
                    add(value.get("id"), value.get("title"), value.get("filename_download"), value.get("type"), value.get("filesize"))
                else:
                    walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
        elif isinstance(node, str) and "cms/assets/" in node:
            for link in html_links(node):
                match = ASSET_LINK_RE.search(link["url"])
                if match:
                    add(match.group(1), link["title"])

    walk(payload)
    return refs


def is_russian(item):
    language = item.get("language") or item.get("languages_code")
    code = language.get("code", "") if isinstance(language, dict) else (language or "")
    return not code or code.startswith("ru")


def generic_lines(node, lines, key=""):
    if isinstance(node, dict):
        for k, v in node.items():
            lowered = k.lower()
            if lowered in GENERIC_SKIP_KEYS or any(w in lowered for w in MEDIA_KEY_WORDS) or k == "directus_files_id":
                continue
            if k == "translations" and isinstance(v, list):
                v = [t for t in v if isinstance(t, dict) and is_russian(t)]
            generic_lines(v, lines, lowered)
    elif isinstance(node, list):
        for item in node:
            generic_lines(item, lines, key)
    elif isinstance(node, str):
        text = html_to_text(node) if "<" in node else " ".join(node.split())
        if len(text) < 2 or UUID_RE.fullmatch(text) or text.startswith(("http", "/", "#")) or not re.search(r"[А-Яа-яЁё]", text):
            return
        lines.append(f"\n### {text}" if key.endswith("title") and len(text) < 150 else text)


def build_generic(source, payload, base):
    lines = []
    generic_lines(payload, lines)
    unique = list(dict.fromkeys(line for line in lines))
    files = [{"title": r["title"] or r["filename"] or r["id"], "url": f"{BASE_URL}/cms/assets/{r['id']}"} for r in collect_file_refs(payload).values()]
    body = [f"# {source.name}", *unique]
    if files:
        body.append("\n## Файлы")
        body += [f"- {f['title']}: {f['url']}" for f in files]
    return [Doc(id=f"{source.id}/page", doc_type="page", title=source.name, body="\n".join(body), documents=files, **base)]


def build_overview(source, page, base):
    banner = page.get("banner") or [{}]
    banner_t = russian(banner[0].get("translations"))
    prices = [p["value"] for b in banner for p in b.get("price") or [] if p.get("value")]
    lines = [f"# {source.name}"]
    lines += [line for line in html_to_text(banner_t.get("text")).splitlines() if line != source.name]
    if prices:
        lines.append(f"\nЦена на сайте: {prices[0]}. Точная стоимость рассчитывается индивидуально в калькуляторе на странице продукта.")

    cards = [russian(c.get("translations")) for c in page.get("infoCards") or []]
    if cards:
        lines.append("\n## Преимущества")
        for t in cards:
            lines.append(f"\n### {html_to_text(t.get('title'))}\n{html_to_text(t.get('content'))}")

    for key in ("aboutBigCards", "aboutCards"):
        for card in page.get(key) or []:
            t = russian(card.get("translations"))
            lines.append(f"\n## {html_to_text(t.get('title'))}\n{html_to_text(t.get('content'))}")

    case_titles = [russian(c.get("translations")).get("title") or c.get("caseName") for c in page.get("insuranceCases") or []]
    if case_titles:
        lines.append("\n## Страховые случаи (подробно в отдельных документах)")
        lines += [f"- {title}: {source.id}/cases/{slugify(title)}" for title in case_titles]
    lines.append(f"\n## Другие документы по продукту\n- Частые вопросы: {source.id}/faq\n- Правила страхования и документы: {source.id}/documents")
    return Doc(id=f"{source.id}/overview", doc_type="overview", title=f"{source.name}: описание, условия, страховые суммы", body="\n".join(lines), **base)


def build_faq(source, page, base):
    seen = set()
    lines = [f"# {source.name}: частые вопросы"]
    for card in sorted(page.get("questionCards") or [], key=lambda c: c.get("order") or 0):
        t = russian(card.get("translations"))
        question = html_to_text(t.get("title"))
        if not question or question in seen:
            continue
        seen.add(question)
        lines.append(f"\n## {question}\n{html_to_text(t.get('content'))}")
    return Doc(id=f"{source.id}/faq", doc_type="faq", title=f"{source.name}: частые вопросы", body="\n".join(lines), **base)


def build_product_cases(source, page, base):
    docs = []
    for case in page.get("insuranceCases") or []:
        case_title = russian(case.get("translations")).get("title") or case.get("caseName")
        lines = [f"# {source.name}: страховой случай «{case_title}»"]
        attached = []
        for tab in case.get("tabs") or []:
            t = russian(tab.get("translations"))
            text = "\n".join(p for p in (html_to_text(t.get(f)) for f in PRODUCT_CASE_FIELDS) if p)
            if text:
                lines.append(f"\n## {t.get('title') or tab.get('tabName')}\n{text}")
            attached += [file_link(d["directus_files_id"]) for d in tab.get("documents") or [] if d.get("directus_files_id")]
        if attached:
            lines.append("\n## Приложенные файлы")
            lines += [f"- {d['title']}: {d['url']}" for d in attached]
        docs.append(Doc(
            id=f"{source.id}/cases/{slugify(case_title)}",
            doc_type="insurance_case",
            title=f"{source.name}: страховой случай «{case_title}» — что делать, как заявить, документы",
            body="\n".join(lines),
            documents=attached,
            **base,
        ))
    return docs


def build_documents(source, page, base):
    files = [file_link(d["directus_files_id"]) for d in page.get("documents") or [] if d.get("directus_files_id")]
    lines = [f"# {source.name}: правила страхования и документы", ""]
    lines += [f"- {d['title']}: {d['url']}" for d in files]
    return Doc(id=f"{source.id}/documents", doc_type="documents", title=f"{source.name}: правила страхования и документы (PDF)", body="\n".join(lines), documents=files, **base)


def build_product_page(source, payload, base):
    return [build_overview(source, payload, base), build_faq(source, payload, base), *build_product_cases(source, payload, base), build_documents(source, payload, base)]


def build_client_info(source, payload, base):
    docs = []
    for dropdown in payload["navigationDropdowns"]:
        section = russian(dropdown.get("translations")).get("title") or dropdown["url"]
        for option in dropdown.get("options") or []:
            t = russian(option.get("translations"))
            title = " ".join((t.get("title") or option["url"]).split())
            lines = [f"# {section}: {title}"]
            if t.get("description"):
                lines.append(html_to_text(t["description"]))
            links = []
            for tab in option.get("tabs") or []:
                tab_t = russian(tab.get("translations"))
                lines.append(f"\n## {tab_t.get('title') or title}\n{html_to_text(tab_t.get('content'))}")
                links += html_links(tab_t.get("content"))
            files = [file_link(a["directus_files_id"]) for a in option.get("attachments") or [] if a.get("directus_files_id")]
            if files or links:
                lines.append("\n## Файлы")
                lines += [f"- {d['title']}: {d['url']}" for d in files + links]
            docs.append(Doc(
                id=f"{source.id}/{slugify(option['url'])}",
                doc_type="client_info",
                title=f"Для клиентов → {section} → {title}",
                body="\n".join(lines),
                documents=files + links,
                **base,
            ))
    return docs


def build_case_cards(source, payload, base):
    docs = []
    for card in payload["cards"]:
        for tab in card.get("tabs") or []:
            group = russian(tab.get("translations")).get("title") or russian(card.get("translations")).get("title")
            for issue in tab.get("issues") or []:
                issue_title = " ".join((russian(issue.get("translations")).get("title") or "").split())
                lines = [f"# {group}: страховой случай «{issue_title}»"]
                for section in issue.get("sections") or []:
                    t = russian(section.get("translations"))
                    text = "\n".join(p for p in (html_to_text(t.get(f)) for f in CARD_SECTION_FIELDS) if p)
                    if text:
                        lines.append(f"\n## {t.get('title') or ''}\n{text}")
                docs.append(Doc(
                    id=f"{source.id}/{slugify(group)}/{slugify(issue_title)}",
                    doc_type="insurance_case",
                    title=f"{group}: страховой случай «{issue_title}»",
                    body="\n".join(lines),
                    **base,
                ))
    return docs


BUILDERS = {"product_page": build_product_page, "client_info": build_client_info, "case_cards": build_case_cards, "generic": build_generic}


def build_source_docs(source, record):
    base = {"source": source.id, "source_name": source.name, "source_url": record["source_url"], "fetched_at": record["fetched_at"]}
    return BUILDERS[source.template](source, record["payload"], base)


def load_raw(source, raw_dir=RAW_DIR):
    path = raw_dir / f"{source.id}.json"
    if not path.exists():
        raise FileNotFoundError(f"Нет {path}: запустите python main.py parse")
    return json.loads(path.read_text(encoding="utf-8"))


def build_index(docs, title):
    lines = [f"# {title}", "", "Формат строки: id — название [теги]", ""]
    for name in dict.fromkeys(d.source_name for d in docs):
        lines.append(f"## {name}")
        lines += [f"- {d.id} — {d.title} [{', '.join(d.tags)}]" for d in docs if d.source_name == name]
        lines.append("")
    return "\n".join(lines)


def write_docs(docs, out_dir, title):
    ids = [d.id for d in docs]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"повторяющиеся id документов: {duplicates}")
    tag_counts = [count_tags(d.body.split("## Страховые случаи (подробно")[0]) for d in docs]
    for doc, tags in zip(docs, select_tags(tag_counts)):
        doc.tags = tags
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for doc in docs:
        target = out_dir / f"{doc.id}.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(doc.render(), encoding="utf-8")
    (out_dir / "index.md").write_text(build_index(docs, title), encoding="utf-8")


def build_all(registry=None, raw_dir=RAW_DIR, output_dirs=OUTPUT_DIRS, scopes=("core", "extra")):
    registry = registry or load_registry()
    built = {}
    for scope in scopes:
        docs = []
        for source in registry.by_scope(scope):
            docs += build_source_docs(source, load_raw(source, raw_dir))
        title = "Каталог документов базы знаний" if scope == "core" else "Каталог дополнительных документов (бот не использует)"
        write_docs(docs, output_dirs[scope], title)
        built[scope] = docs
    return built
