import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from agents.schema import GrepDocs, ListDocs, ReadDoc

DOCS_DIR = Path(__file__).resolve().parents[1] / "data" / "docs"
MAX_GREP_HITS = 25
MAX_READ_LINES = 80
MAX_LINE_CHARS = 220


class ToolError(Exception):
    pass


@dataclass
class DocRecord:
    id: str
    meta: dict
    body: str

    @property
    def lines(self):
        return self.body.splitlines()

    @property
    def title(self):
        return self.meta["title"]

    @property
    def url(self):
        return self.meta["source_url"]


def parse_doc(text):
    _, front, body = text.split("---\n", 2)
    return yaml.safe_load(front), body.strip()


def normalize_doc_id(doc_id):
    return doc_id.strip().replace("\\", "/").removeprefix("data/docs/").removesuffix(".md").strip("/")


class DocStore:
    def __init__(self, docs_dir=DOCS_DIR):
        self.docs_dir = Path(docs_dir)
        self.docs = {}
        for path in sorted(self.docs_dir.rglob("*.md")):
            if path.name == "index.md":
                continue
            meta, body = parse_doc(path.read_text(encoding="utf-8"))
            self.docs[meta["id"]] = DocRecord(id=meta["id"], meta=meta, body=body)
        if not self.docs:
            raise ToolError(f"В {self.docs_dir} нет документов: запустите python main.py parse")
        self.index_text = (self.docs_dir / "index.md").read_text(encoding="utf-8")

    def get(self, doc_id):
        key = normalize_doc_id(doc_id)
        if key not in self.docs:
            raise ToolError(f"Документ '{doc_id}' не найден. Используйте list_docs, чтобы увидеть доступные id.")
        return self.docs[key]

    def in_folder(self, folder):
        prefix = normalize_doc_id(folder)
        return [d for d in self.docs.values() if not prefix or d.id == prefix or d.id.startswith(prefix + "/")]

    def list_docs(self, folder=""):
        docs = self.in_folder(folder)
        if not docs:
            raise ToolError(f"Папка '{folder}' пуста или не существует. Папки: kasko, osago, kasko-kompakt-minimum.")
        return "\n".join(f"{d.id} | {d.title} | строк: {len(d.lines)} | теги: {', '.join(d.meta['tags'])}" for d in docs)

    def grep(self, pattern, folder=""):
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error:
            regex = re.compile(re.escape(pattern), re.IGNORECASE)
        hits = []
        for doc in self.in_folder(folder):
            for number, line in enumerate(doc.lines, start=1):
                if regex.search(line):
                    hits.append(f"{doc.id}:{number}: {line[:MAX_LINE_CHARS]}")
        if not hits:
            return f"Совпадений для '{pattern}' нет. Попробуйте другую основу слова или синоним."
        extra = f"\n… и ещё {len(hits) - MAX_GREP_HITS} совпадений, уточните шаблон" if len(hits) > MAX_GREP_HITS else ""
        return "\n".join(hits[:MAX_GREP_HITS]) + extra

    def read(self, doc_id, start_line=1, end_line=0):
        doc = self.get(doc_id)
        lines = doc.lines
        start = max(1, start_line)
        end = min(len(lines), end_line if end_line >= start else start + MAX_READ_LINES - 1, start + MAX_READ_LINES - 1)
        if start > len(lines):
            raise ToolError(f"В документе {doc.id} всего {len(lines)} строк.")
        numbered = "\n".join(f"{n}: {lines[n - 1]}" for n in range(start, end + 1))
        tail = f"\n… строки {end + 1}–{len(lines)} не показаны" if end < len(lines) else ""
        return f"[{doc.id}] {doc.title}\nurl: {doc.url}\n{numbered}{tail}"

    def execute(self, action):
        if isinstance(action, ListDocs):
            return self.list_docs(action.folder)
        if isinstance(action, GrepDocs):
            return self.grep(action.pattern, action.folder)
        if isinstance(action, ReadDoc):
            return self.read(action.doc_id, action.start_line, action.end_line)
        raise ToolError(f"Неизвестный инструмент: {type(action).__name__}")

    def full_text(self):
        return "\n\n".join(f"=== doc_id: {d.id} | {d.title} | url: {d.url} ===\n{d.body}" for d in self.docs.values())

    def texts(self, doc_ids):
        return "\n".join(self.docs[i].body for i in {normalize_doc_id(x) for x in doc_ids} if i in self.docs)
