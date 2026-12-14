import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from parser.cms import BASE_URL, CmsClient

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
CMS_FIELDS_PATH = Path(__file__).parent / "cms_fields.json"
FILE_META = ["id", "title", "filename_download", "type", "filesize"]

LANG = "translations.language.code"
PRODUCT_FIELDS = [
    "banner.translations.title", "banner.translations.text", f"banner.{LANG}",
    "banner.price.value",
    "infoCards.translations.title", "infoCards.translations.content", f"infoCards.{LANG}",
    "aboutBigCards.translations.title", "aboutBigCards.translations.content", f"aboutBigCards.{LANG}",
    "aboutCards.translations.title", "aboutCards.translations.content", f"aboutCards.{LANG}",
    "questionCards.order", "questionCards.translations.title", "questionCards.translations.content", f"questionCards.{LANG}",
    "insuranceCases.caseName", "insuranceCases.translations.title", f"insuranceCases.{LANG}",
    "insuranceCases.tabs.tabName",
    "insuranceCases.tabs.translations.title",
    "insuranceCases.tabs.translations.content",
    "insuranceCases.tabs.translations.descriptionContent",
    "insuranceCases.tabs.translations.officeTitle",
    "insuranceCases.tabs.translations.officeSubtitle",
    "insuranceCases.tabs.translations.mobileAppTitle",
    f"insuranceCases.tabs.{LANG}",
    *[f"insuranceCases.tabs.documents.directus_files_id.{f}" for f in FILE_META],
    *[f"documents.directus_files_id.{f}" for f in FILE_META],
]
CLIENT_INFO_FIELDS = [
    "navigationDropdowns.url", "navigationDropdowns.translations.title", f"navigationDropdowns.{LANG}",
    "navigationDropdowns.options.url",
    "navigationDropdowns.options.translations.title", "navigationDropdowns.options.translations.description",
    f"navigationDropdowns.options.{LANG}",
    "navigationDropdowns.options.tabs.translations.title", "navigationDropdowns.options.tabs.translations.content",
    f"navigationDropdowns.options.tabs.{LANG}",
    *[f"navigationDropdowns.options.attachments.directus_files_id.{f}" for f in FILE_META],
]
CASE_CARD_FIELDS = [
    "className", "translations.title", LANG,
    "tabs.translations.title", f"tabs.{LANG}",
    "tabs.issues.translations.title", f"tabs.issues.{LANG}",
    "tabs.issues.sections.translations.title",
    "tabs.issues.sections.translations.descriptionContent",
    "tabs.issues.sections.translations.sectionContent",
    "tabs.issues.sections.translations.officeContent",
    "tabs.issues.sections.translations.mobileDescription",
    f"tabs.issues.sections.{LANG}",
]


def fetch_payload(client, source):
    if source.template == "product_page":
        cms_filter = {"_and": [{"routeSegment": {"id": {"_eq": str(source.route_id)}}}, {"status": {"_in": ["published"]}}]}
        items = client.items("TemplateProductPage", PRODUCT_FIELDS, cms_filter)
        if not items:
            raise ValueError(f"{source.id}: CMS не вернула страницу для route_id={source.route_id}")
        return items[0]
    if source.template == "client_info":
        data = client.items("ForClientsTab", CLIENT_INFO_FIELDS)
        item = data[0] if isinstance(data, list) else data
        dropdowns = [d for d in item["navigationDropdowns"] if d["url"] in source.select]
        missing = set(source.select) - {d["url"] for d in dropdowns}
        if missing:
            raise ValueError(f"{source.id}: в разделе «Для клиентов» нет подразделов {sorted(missing)}")
        return {"navigationDropdowns": dropdowns}
    if source.template == "case_cards":
        cards = [c for c in client.items("InsuranceCaseCard", CASE_CARD_FIELDS) if c["className"] in source.select]
        if not cards:
            raise ValueError(f"{source.id}: нет карточек страховых случаев {source.select}")
        return {"cards": cards}
    if source.template == "generic":
        fields = json.loads(CMS_FIELDS_PATH.read_text(encoding="utf-8")).get(source.collection)
        if not fields:
            raise ValueError(f"{source.id}: нет полей для {source.collection} в {CMS_FIELDS_PATH.name}: python -m parser.discover {source.path}")
        cms_filter = {source.route_filter_field: {"id": {"_eq": str(source.route_id)}}} if source.route_filter_field else None
        data = client.items(source.collection, fields, cms_filter)
        if not data:
            raise ValueError(f"{source.id}: CMS вернула пустой ответ для {source.collection}")
        return data
    raise ValueError(f"{source.id}: неизвестный шаблон {source.template}")


def content_sha(payload):
    return hashlib.sha1(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def fetch_sources(sources, client=None, raw_dir=RAW_DIR):
    client = client or CmsClient()
    raw_dir.mkdir(parents=True, exist_ok=True)
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    paths = []
    for source in sources:
        payload = fetch_payload(client, source)
        record = {
            "source": source.model_dump(mode="json"),
            "source_url": BASE_URL + source.path,
            "fetched_at": fetched_at,
            "content_sha": content_sha(payload),
            "payload": payload,
        }
        path = raw_dir / f"{source.id}.json"
        path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        paths.append(path)
    return paths
