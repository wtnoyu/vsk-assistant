import json
from datetime import date
from pathlib import Path

import pytest
import requests

from parser.audit import run_audit
from parser.build_docs import build_source_docs, collect_file_refs, html_links
from parser.cms import BlockedError, check_not_blocked
from parser.fetch import content_sha, fetch_payload
from parser.files import download_files
from parser.registry import Registry, load_registry

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def raw(source_id):
    return json.loads((RAW_DIR / f"{source_id}.json").read_text(encoding="utf-8"))


class FakeCms:
    def __init__(self, registry, routes=None, sitemap=None, blocked=False):
        self.requests_made = 0
        self.blocked = blocked
        self.routes_map = routes if routes is not None else {s.route_id: {"id": s.route_id, "path": s.path, "title": s.name} for s in registry.sources if s.route_id}
        self.sitemap = sitemap if sitemap is not None else [s.path for s in registry.sources]
        self.products = {s.route_id: raw(s.id)["payload"] for s in registry.sources if s.template == "product_page" and (RAW_DIR / f"{s.id}.json").exists()}
        dropdowns = [d for s in registry.sources if s.template == "client_info" for d in raw(s.id)["payload"]["navigationDropdowns"]]
        self.client_info = {"navigationDropdowns": dropdowns}

    def routes(self):
        self.requests_made += 1
        if self.blocked:
            raise BlockedError("Captcha")
        return self.routes_map

    def sitemap_paths(self):
        self.requests_made += 1
        return self.sitemap

    def items(self, collection, fields, cms_filter=None, limit=None):
        self.requests_made += 1
        if collection == "TemplateProductPage":
            route_id = int(cms_filter["_and"][0]["routeSegment"]["id"]["_eq"])
            return [self.products[route_id]] if route_id in self.products else []
        if collection == "ForClientsTab":
            return [self.client_info]
        return []


@pytest.fixture()
def registry():
    return load_registry()


def make_response(content_type, body, status=200):
    response = requests.Response()
    response.status_code = status
    response.headers["content-type"] = content_type
    response._content = body.encode("utf-8")
    response.url = "https://www.vsk.ru/cms/items/RoutesFragments"
    return response


def test_registry_is_valid_and_core_covers_task_products(registry):
    core = {s.id for s in registry.by_scope("core")}
    assert {"kasko", "osago"} <= core
    assert all(s.reason for s in registry.by_scope("skip"))


def test_registry_rejects_inconsistent_entries(registry):
    data = registry.model_dump(mode="json")
    data["sources"].append({**data["sources"][0]})
    with pytest.raises(ValueError, match="повторяющиеся id"):
        Registry.model_validate(data)
    data = registry.model_dump(mode="json")
    data["sources"][0].update(scope="skip", reason=None)
    with pytest.raises(ValueError, match="reason"):
        Registry.model_validate(data)


def test_classify_uses_sources_then_ignore_rules(registry):
    assert registry.classify("/klientam/avto/kasko").id == "kasko"
    assert registry.classify("/o-kompanii/dlya-kliyentov").id in {"rastorzhenie", "prava-potrebitelya", "pravila-i-tarify", "kid"}
    assert registry.classify("/o-kompanii/blog/post/x").reason
    assert registry.classify("/klientam/novyy-produkt") is None
    assert registry.classify("/vipclub") is None


def test_captcha_page_raises_blocked_error():
    check_not_blocked(make_response("application/json", "{}"), "json")
    with pytest.raises(BlockedError, match="Captcha"):
        check_not_blocked(make_response("text/html; charset=utf-8", "<html><title>Captcha</title></html>"), "json")


def test_client_info_builder_keeps_links_and_sections(registry):
    source = registry.get("rastorzhenie")
    docs = build_source_docs(source, raw("rastorzhenie"))
    ids = {d.id for d in docs}
    assert {"rastorzhenie/period-ohlazhdeniya", "rastorzhenie/osago"} <= ids
    osago = next(d for d in docs if d.id == "rastorzhenie/osago")
    assert osago.source_url.endswith("/o-kompanii/dlya-kliyentov")
    assert any(link["url"].startswith("https://www.vsk.ru/cms/assets/") for link in osago.documents)


def test_html_links_resolve_relative_assets():
    links = html_links('<a href="cms/assets/abc.docx">Скачать форму</a><a href="https://ya.ru">x</a>')
    assert links == [{"title": "Скачать форму", "url": "https://www.vsk.ru/cms/assets/abc.docx"}]


def test_fetch_payload_selects_only_requested_dropdowns(registry):
    client = FakeCms(registry)
    payload = fetch_payload(client, registry.get("prava-potrebitelya"))
    assert [d["url"] for d in payload["navigationDropdowns"]] == ["prava_potrebitelya"]


def test_audit_clean_run_has_no_errors(registry, tmp_path):
    findings, report = run_audit(registry, FakeCms(registry), RAW_DIR, tmp_path / "audit.md", today=date(2026, 12, 11))
    assert [f for f in findings if f.level == "error"] == []
    assert "| kasko | core | 60 | да | да | актуален" in report


def test_audit_detects_moved_route_dead_sitemap_and_new_pages(registry, tmp_path):
    client = FakeCms(registry)
    client.routes_map[60] = {"id": 60, "path": "/klientam/avto/kasko-new", "title": "КАСКО"}
    client.routes_map[33] = None
    del client.routes_map[33]
    client.routes_map[999] = {"id": 999, "path": "/klientam/avto/novyy-produkt", "title": "Новый продукт"}
    client.sitemap = client.sitemap + ["/klientam/novaya-akciya"]
    findings, _ = run_audit(registry, client, RAW_DIR, tmp_path / "audit.md", today=date(2026, 12, 11))
    messages = [f"{f.level}:{f.source}:{f.message}" for f in findings]
    assert any("error:kasko:путь сменился" in m for m in messages)
    assert any("error:osago:маршрут 33 не опубликован" in m for m in messages)
    assert any("novyy-produkt" in m and m.startswith("warning:coverage") for m in messages)
    assert any("novaya-akciya" in m and m.startswith("warning:sitemap") for m in messages)


def test_audit_flags_changed_content_and_stale_registry(registry, tmp_path):
    client = FakeCms(registry)
    client.products[60] = {**client.products[60], "questionCards": client.products[60]["questionCards"][:-1]}
    findings, _ = run_audit(registry, client, RAW_DIR, tmp_path / "audit.md", today=date(2027, 3, 1))
    assert any(f.source == "kasko" and "изменился" in f.message for f in findings)
    assert any(f.source == "registry" for f in findings)


def test_audit_stops_on_captcha_without_crashing(registry, tmp_path):
    findings, report = run_audit(registry, FakeCms(registry, blocked=True), RAW_DIR, tmp_path / "audit.md", today=date(2026, 12, 11))
    assert findings[-1].level == "error" and "остановлен" in findings[-1].message
    assert "Captcha" in report


def test_raw_files_match_registry(registry):
    for source in registry.by_scope("core", "extra"):
        record = raw(source.id)
        assert record["source"]["id"] == source.id
        assert record["content_sha"] == content_sha(record["payload"])


class FakeDownloads:
    def __init__(self, contents, blocked_times=0):
        self.contents = contents
        self.blocked_times = blocked_times
        self.calls = 0

    def download(self, file_id):
        self.calls += 1
        if self.blocked_times:
            self.blocked_times -= 1
            raise BlockedError("Captcha")
        content_type, body = self.contents[file_id]
        response = requests.Response()
        response.status_code = 200
        response.headers["content-type"] = content_type
        response._content = body
        return response


def ref(file_id, title, file_type="application/pdf"):
    return {"id": file_id, "title": title, "filename": f"{title}.pdf", "type": file_type, "filesize": 3, "sources": ["kasko"]}


def test_generic_builder_extracts_russian_text_and_documents(registry):
    record = raw("vip-avto")
    docs = build_source_docs(registry.get("vip-avto"), record)
    assert len(docs) == 1 and "### Хищение" in docs[0].body
    assert "routeFragment" not in docs[0].body and "Персональная консультация" not in docs[0].body


def test_collect_file_refs_finds_junction_files_and_html_links():
    payload = {
        "documents": [{"directus_files_id": {"id": "11111111-1111-1111-1111-111111111111", "title": "Правила", "type": "application/pdf", "filesize": "10"}}],
        "image": {"id": "22222222-2222-2222-2222-222222222222"},
        "text": '<a href="cms/assets/33333333-3333-3333-3333-333333333333.docx">Заявление</a>',
    }
    refs = collect_file_refs(payload)
    assert set(refs) == {"11111111-1111-1111-1111-111111111111", "33333333-3333-3333-3333-333333333333"}
    assert refs["11111111-1111-1111-1111-111111111111"]["filesize"] == 10
    assert refs["33333333-3333-3333-3333-333333333333"]["title"] == "Заявление"


def test_download_dedupes_by_content_and_resumes(tmp_path):
    a, b, c = ("aaaaaaaa-0000-0000-0000-00000000000" + str(i) for i in range(3))
    refs = {a: ref(a, "Правила КАСКО"), b: ref(b, "Правила КАСКО копия"), c: ref(c, "Талон уведомление", "image/jpeg")}
    client = FakeDownloads({a: ("application/pdf", b"pdf1"), b: ("application/pdf", b"pdf1"), c: ("image/jpeg", b"jpg")})
    manifest = download_files(refs, client, tmp_path, wait_s=0, report=lambda m: None)
    assert [manifest["assets"][x]["status"] for x in (a, b, c)] == ["saved", "duplicate", "saved"]
    assert len(manifest["files"]) == 2 and len(list(tmp_path.glob("*.pdf"))) == 1
    entry = next(f for f in manifest["files"].values() if f["content_type"] == "application/pdf")
    assert sorted(entry["asset_ids"]) == sorted([a, b])
    download_files(refs, client, tmp_path, wait_s=0, report=lambda m: None)
    assert client.calls == 3


def test_download_waits_on_captcha_then_continues_or_stops(tmp_path):
    a = "bbbbbbbb-0000-0000-0000-000000000000"
    refs = {a: ref(a, "Тарифы")}
    waits = []
    client = FakeDownloads({a: ("application/pdf", b"pdf")}, blocked_times=1)
    manifest = download_files(refs, client, tmp_path, wait_s=0, max_waits=2, report=waits.append)
    assert manifest["assets"][a]["status"] == "saved" and len(waits) == 2
    stubborn = FakeDownloads({a: ("application/pdf", b"pdf")}, blocked_times=5)
    with pytest.raises(BlockedError):
        download_files(refs, stubborn, tmp_path / "other", wait_s=0, max_waits=1, report=lambda m: None)
    assert (tmp_path / "other" / "manifest.json").exists()


def test_files_no_longer_referenced_are_pruned(tmp_path):
    a, b = "cccccccc-0000-0000-0000-000000000001", "cccccccc-0000-0000-0000-000000000002"
    client = FakeDownloads({a: ("application/pdf", b"%PDF-1"), b: ("image/svg+xml", b"<svg/>")})
    download_files({a: ref(a, "Правила"), b: ref(b, "Иконка")}, client, tmp_path, wait_s=0, report=lambda m: None)
    assert len(list(tmp_path.glob("*.svg"))) == 1
    manifest = download_files({a: ref(a, "Правила")}, client, tmp_path, wait_s=0, report=lambda m: None)
    assert list(manifest["assets"]) == [a] and not list(tmp_path.glob("*.svg"))
