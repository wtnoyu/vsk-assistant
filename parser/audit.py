import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from parser.build_docs import build_source_docs
from parser.cms import BASE_URL, BlockedError, CmsClient
from parser.fetch import RAW_DIR, content_sha, fetch_payload
from parser.registry import load_registry

REPORT_PATH = Path(__file__).resolve().parents[1] / "data" / "audit.md"
DUPLICATE_MIN_SHARE = 0.9
MIN_LINE_CHARS = 40
MIN_SOURCE_CHARS = 500


@dataclass
class Finding:
    level: str
    source: str
    message: str


def normalize(text):
    return re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip()


def content_lines(docs):
    return [normalize(line.lstrip("- ")) for d in docs for line in d.body.splitlines() if len(line) >= MIN_LINE_CHARS and not line.startswith("#")]


def live_docs(client, source):
    payload = fetch_payload(client, source)
    record = {"source_url": BASE_URL + source.path, "fetched_at": date.today().isoformat(), "payload": payload}
    return payload, build_source_docs(source, record)


def check_registry_age(registry, today):
    age = (today - registry.meta.reviewed_at).days
    if age > registry.meta.review_max_age_days:
        return [Finding("warning", "registry", f"реестр не пересматривался {age} дн. (лимит {registry.meta.review_max_age_days})")]
    return []


def check_sources(registry, client, routes, sitemap, raw_dir, deep):
    findings, rows = [], []
    for source in registry.sources:
        row = {"id": source.id, "scope": source.scope, "route": source.route_id, "path": source.path, "route_ok": "—", "sitemap": source.path in sitemap, "content": "—"}
        if source.route_id is not None:
            route = routes.get(source.route_id)
            if not route:
                findings.append(Finding("error", source.id, f"маршрут {source.route_id} не опубликован в CMS"))
                row["route_ok"] = "нет"
            elif route["path"] != source.path:
                findings.append(Finding("error", source.id, f"путь сменился: {source.path} -> {route['path']}"))
                row["route_ok"] = "сменился"
            else:
                row["route_ok"] = "да"
        if source.scope == "core" or (deep and source.scope == "extra"):
            row["content"] = check_content(source, client, raw_dir, findings)
        if deep and source.duplicate_of:
            row["content"] = check_duplicate(registry, source, client, findings)
        rows.append(row)
    return findings, rows


def check_content(source, client, raw_dir, findings):
    try:
        payload, docs = live_docs(client, source)
    except BlockedError:
        raise
    except Exception as error:
        findings.append(Finding("error", source.id, f"не удалось получить данные: {error}"))
        return "ошибка"
    size = sum(len(d.body) for d in docs)
    if size < MIN_SOURCE_CHARS:
        findings.append(Finding("error", source.id, f"слишком мало текста: {size} символов в {len(docs)} документах"))
        return "пусто"
    raw_path = raw_dir / f"{source.id}.json"
    if not raw_path.exists():
        findings.append(Finding("warning", source.id, "данные ещё не скачаны: python main.py parse"))
        return "не скачан"
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    if raw["content_sha"] != content_sha(payload):
        findings.append(Finding("warning", source.id, f"контент на сайте изменился после {raw['fetched_at']}: python main.py parse"))
        return "изменился"
    return f"актуален ({len(docs)} док.)"


def check_duplicate(registry, source, client, findings):
    try:
        _, docs = live_docs(client, source)
        original = set()
        for original_id in source.duplicate_of:
            original |= set(content_lines(live_docs(client, registry.get(original_id))[1]))
    except BlockedError:
        raise
    except Exception as error:
        findings.append(Finding("error", source.id, f"не удалось проверить дубль: {error}"))
        return "ошибка"
    lines = content_lines(docs)
    share = sum(line in original for line in lines) / len(lines) if lines else 1.0
    level = "warning" if share < DUPLICATE_MIN_SHARE else "info"
    findings.append(Finding(level, source.id, f"доля строк, совпадающих с {', '.join(source.duplicate_of)}: {share:.0%} (порог {DUPLICATE_MIN_SHARE:.0%})"))
    return f"дубль {share:.0%}"


def check_coverage(registry, client, routes, sitemap, deep):
    findings = []
    route_paths = {r["path"]: r for r in routes.values()}
    for path in sorted(set(route_paths) | sitemap):
        if registry.classify(path) is not None:
            continue
        route = route_paths.get(path)
        if route is None:
            findings.append(Finding("warning", "sitemap", f"{path}: есть в sitemap.xml, но нет опубликованного маршрута в CMS"))
            continue
        kind = "шаблон не проверялся (запустите audit --deep)"
        if deep:
            cms_filter = {"_and": [{"routeSegment": {"id": {"_eq": str(route["id"])}}}, {"status": {"_in": ["published"]}}]}
            is_product = bool(client.items("TemplateProductPage", ["id"], cms_filter))
            kind = "шаблон продукта (product_page), можно добавить" if is_product else "не шаблон продукта, проверить вручную"
        findings.append(Finding("warning", "coverage", f"не классифицировано: {path} (route {route['id']}, «{route['title'][:60]}») — {kind}"))
    return findings


def render_report(findings, rows, today, requests_made):
    lines = [f"# Аудит источников vsk.ru — {today}", "", f"Запросов к сайту: {requests_made}", ""]
    for level, title in (("error", "Ошибки"), ("warning", "Предупреждения"), ("info", "Информация")):
        items = [f for f in findings if f.level == level]
        lines.append(f"## {title}: {len(items)}")
        lines += [f"- **{f.source}**: {f.message}" for f in items] or ["- нет"]
        lines.append("")
    lines += ["## Источники", "", "| id | scope | route | путь совпадает | в sitemap | контент |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['scope']} | {r['route'] or '—'} | {r['route_ok']} | {'да' if r['sitemap'] else 'нет'} | {r['content']} |" for r in rows]
    return "\n".join(lines) + "\n"


def run_audit(registry=None, client=None, raw_dir=RAW_DIR, report_path=REPORT_PATH, today=None, deep=False):
    registry = registry or load_registry()
    client = client or CmsClient()
    today = today or date.today()
    findings = check_registry_age(registry, today)
    rows = []
    try:
        routes = client.routes()
        sitemap = set(client.sitemap_paths())
        source_findings, rows = check_sources(registry, client, routes, sitemap, raw_dir, deep)
        findings += source_findings + check_coverage(registry, client, routes, sitemap, deep)
    except BlockedError as error:
        findings.append(Finding("error", "site", f"аудит остановлен: {error}"))
    report = render_report(findings, rows, today, client.requests_made)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    return findings, report
