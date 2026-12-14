import json
import sys
import time
import urllib.parse as up

from parser.cms import BASE_URL
from parser.fetch import CMS_FIELDS_PATH

COMMON_COLLECTIONS = {
    "ChatConfig", "Common", "CookiesPanel", "FeatureFlags", "FixedWidgets", "Header", "Languages", "RoutesFragments",
    "footer_main", "BlogCards", "NewsCards", "MainPageBlockMediaCenter", "VipHeader", "VipFooter", "DmsHeader",
}
WAIT_MS = 12000
PAUSE_S = 3


def capture(paths):
    from playwright.sync_api import sync_playwright

    found = {}
    with sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(locale="ru-RU")
        context.route("**/*", lambda r: r.continue_() if r.request.resource_type not in ("image", "font", "media", "stylesheet") else r.abort())
        for path in paths:
            page = context.new_page()
            urls = []
            page.on("response", lambda resp, urls=urls: urls.append(resp.url) if "/cms/items/" in resp.url else None)
            page.goto(BASE_URL + path, wait_until="load", timeout=60000)
            page.wait_for_timeout(WAIT_MS)
            for url in urls:
                parsed = up.urlparse(url)
                collection = parsed.path.split("/cms/items/")[1]
                fields = up.parse_qs(parsed.query).get("fields")
                if collection not in COMMON_COLLECTIONS and fields:
                    found.setdefault(collection, fields[0].split(","))
                    filters = up.parse_qs(parsed.query).get("filter", [""])[0]
                    print(f"{path}: {collection} ({len(found[collection])} полей) {up.unquote(filters)[:80]}")
            page.close()
            time.sleep(PAUSE_S)
        browser.close()
    return found


def main():
    paths = sys.argv[1:]
    if not paths:
        sys.exit("использование: python -m parser.discover /vip/avto /dms ...")
    current = json.loads(CMS_FIELDS_PATH.read_text(encoding="utf-8")) if CMS_FIELDS_PATH.exists() else {}
    current.update(capture(paths))
    CMS_FIELDS_PATH.write_text(json.dumps(dict(sorted(current.items())), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"обновлено: {CMS_FIELDS_PATH}")


if __name__ == "__main__":
    main()
