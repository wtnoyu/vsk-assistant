import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, model_validator

ROOT = Path(__file__).resolve().parents[1]
PACK_PATH = Path(__file__).parent / "pack.yaml"
RAW_DIR = ROOT / "data" / "raw"
FILES_DIR = ROOT / "data" / "files"
CATALOG_SOURCE = "pravila-i-tarify"
KID_SOURCE = "kid"

RULE_NUMBER_RE = re.compile(r"(?<![\d.,/])(\d{1,3})(?:\s*[./]\s*(\d{1,2}))?(?![\d,]|\.\d)")
HEAD_RULES_RE = re.compile(r"Правил\w*[^№]{0,150}№\s*(\d{1,3}(?:[./]\d{1,2})?)")
RULES_TITLE_RE = re.compile(r"^(?:Правил\w*|Привала|Комплексные правила)", re.I)


class Product(BaseModel):
    id: str
    name: str
    relation: Literal["core", "option", "adjacent", "common"]
    parent: str | None = None


class TitleRule(BaseModel):
    match: str
    product: str | None = None
    reason: str | None = None


class Select(BaseModel):
    pages: dict[str, str]
    kid_sections: list[str]
    titles: list[TitleRule]
    exclude: list[TitleRule]


class TextFix(BaseModel):
    find: str
    replace: str
    note: str


class Pack(BaseModel):
    meta: dict
    products: list[Product]
    rule_families: dict[str, str]
    referenced_rules: dict[str, str]
    select: Select
    overrides: dict[str, dict]
    text_fixes: dict[str, list[TextFix]] = {}

    @model_validator(mode="after")
    def check_products(self):
        ids = {p.id for p in self.products}
        used = set(self.rule_families.values()) | set(self.referenced_rules.values()) | set(self.select.pages.values()) | {t.product for t in self.select.titles}
        unknown = used - ids
        if unknown:
            raise ValueError(f"неизвестные продукты: {sorted(unknown)}")
        for product in self.products:
            if product.parent and product.parent not in ids:
                raise ValueError(f"{product.id}: неизвестный parent {product.parent}")
        for rule in self.select.exclude:
            if not rule.reason:
                raise ValueError(f"exclude {rule.match}: нужен reason")
        return self

    def product(self, product_id):
        return next(p for p in self.products if p.id == product_id)


def iso_dates(value):
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, list):
        return [iso_dates(v) for v in value]
    if isinstance(value, dict):
        return {k: iso_dates(v) for k, v in value.items()}
    return value


def load_pack(path=PACK_PATH):
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    raw["overrides"] = iso_dates(raw.get("overrides") or {})
    raw["meta"] = iso_dates(raw["meta"])
    return Pack(**raw)


def clean_title(title):
    return " ".join((title or "").split())


def rule_numbers(text):
    """Номера правил из названия: «Правила 171.5 +172.3» -> ['171.5', '172.3'], «№ 173» -> ['173']."""
    numbers = []
    for major, minor in RULE_NUMBER_RE.findall(text):
        if int(major) < 5 and not minor:
            continue
        numbers.append(f"{major}.{minor}" if minor else major)
    return numbers


@dataclass
class FileEntry:
    sha: str
    path: Path
    title: str
    sources: list
    sections: list = field(default_factory=list)
    asset_ids: list = field(default_factory=list)
    products: set = field(default_factory=set)
    reasons: list = field(default_factory=list)

    @property
    def is_rules(self):
        return any(s.startswith(CATALOG_SOURCE) for s in self.sections) and bool(RULES_TITLE_RE.match(self.title))


def load_files(raw_dir=RAW_DIR, files_dir=FILES_DIR):
    manifest = json.loads((files_dir / "manifest.json").read_text(encoding="utf-8"))
    sections = {}
    for source in (KID_SOURCE, CATALOG_SOURCE):
        payload = json.loads((raw_dir / f"{source}.json").read_text(encoding="utf-8"))["payload"]
        for dropdown in payload.get("navigationDropdowns") or []:
            for option in dropdown["options"]:
                for attachment in option.get("attachments") or []:
                    asset = (attachment.get("directus_files_id") or {}).get("id")
                    sha = manifest["assets"].get(asset, {}).get("sha256")
                    if sha:
                        sections.setdefault(sha, set()).add(f"{source}:{option['url']}")
    return [
        FileEntry(
            sha=sha,
            path=files_dir / f["path"],
            title=clean_title(f.get("title")),
            sources=f["sources"],
            sections=sorted(sections.get(sha, [])),
            asset_ids=f.get("asset_ids", []),
        )
        for sha, f in manifest["files"].items()
    ]


def excluded(pack, title):
    return next((rule for rule in pack.select.exclude if rule.match in title), None)


def select_files(pack, files, head_text):
    """Файлы пакета с продуктами и причинами включения. head_text(entry) — текст первой страницы файла."""
    selected = {}

    def add(entry, product, reason):
        if excluded(pack, entry.title):
            return
        chosen = selected.setdefault(entry.sha, entry)
        if product:
            chosen.products.add(product)
        chosen.reasons.append(reason)

    for entry in files:
        for source in entry.sources:
            if source in pack.select.pages:
                add(entry, pack.select.pages[source], f"ссылка со страницы {source}")
        for section in entry.sections:
            if section.split(":")[1] in pack.select.kid_sections and section.startswith(KID_SOURCE):
                add(entry, None, f"КИД раздела {section.split(':')[1]}")
        for rule in pack.select.titles:
            if rule.match.lower() in entry.title.lower().replace("ё", "е"):
                add(entry, rule.product, f"название содержит «{rule.match}»")
        is_tariff = entry.sections == [f"{CATALOG_SOURCE}:tarifi"]
        if entry.is_rules or is_tariff:
            numbers = rule_numbers(entry.title)
            if is_tariff:
                numbers += [n.replace("/", ".") for n in HEAD_RULES_RE.findall(head_text(entry))]
            families = [n.split(".")[0] for n in numbers if n.split(".")[0] in pack.rule_families]
            if families:
                add(entry, pack.rule_families[families[0]], f"правила № {', '.join(numbers)}")
            elif entry.is_rules and len(numbers) == 1 and numbers[0] in pack.referenced_rules:
                add(entry, pack.referenced_rules[numbers[0]], f"правила № {numbers[0]}, на них ссылаются КИД пакета")
    return list(selected.values())
