import json
import re
import time
from pathlib import Path

import requests

BASE_URL = "https://www.vsk.ru"
CA_BUNDLE = Path(__file__).parent / "certs" / "russian_trusted_root_ca.pem"
USER_AGENT = "Mozilla/5.0 (compatible; vsk-assistant-test/1.0)"
TIMEOUT_S = 30
MAX_ATTEMPTS = 6
MAX_BACKOFF_S = 10.0
PAUSE_S = 2.0


class BlockedError(Exception):
    pass


def check_not_blocked(response, expect):
    content_type = response.headers.get("content-type", "")
    if (expect == "file" and "text/html" not in content_type) or (expect != "file" and expect in content_type):
        return
    title = re.findall(r"<title>(.*?)</title>", response.text[:5000], flags=re.S)
    raise BlockedError(
        f"{response.url[:80]}: вместо {expect} пришла HTML-страница «{title[0].strip() if title else 'без заголовка'}» "
        f"(HTTP {response.status_code}). Похоже на защиту от ботов: остановитесь и повторите позже, не обходите проверку."
    )


class CmsClient:
    def __init__(self, pause_s=PAUSE_S):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.pause_s = pause_s
        self.requests_made = 0
        self._cache = {}

    def get(self, url, params=None, expect="json"):
        for attempt in range(MAX_ATTEMPTS):
            if self.requests_made:
                time.sleep(min(self.pause_s * 2 ** attempt, MAX_BACKOFF_S))
            self.requests_made += 1
            try:
                response = self.session.get(url, params=params, timeout=TIMEOUT_S, verify=str(CA_BUNDLE))
                if response.status_code < 500:
                    response.raise_for_status()
                    check_not_blocked(response, expect)
                    return response
            except requests.ConnectionError:
                if attempt == MAX_ATTEMPTS - 1:
                    raise
        response.raise_for_status()
        return response

    def items(self, collection, fields, cms_filter=None, limit=None):
        params = {"fields": ",".join(fields)}
        if cms_filter:
            params["filter"] = json.dumps(cms_filter)
        if limit is not None:
            params["limit"] = str(limit)
        key = (collection, json.dumps(params, sort_keys=True))
        if key not in self._cache:
            self._cache[key] = self.get(f"{BASE_URL}/cms/items/{collection}", params).json()["data"]
        return self._cache[key]

    def download(self, asset_id):
        return self.get(f"{BASE_URL}/cms/assets/{asset_id}", expect="file")

    def routes(self):
        fields = ["id", "pathFragment", "pageTitle", "parentFragment.id"]
        rows = self.items("RoutesFragments", fields, {"status": {"_in": ["published"]}}, limit=-1)
        by_id = {r["id"]: r for r in rows}

        def full_path(row):
            parts = []
            while row:
                parts.append(row["pathFragment"])
                parent = row.get("parentFragment")
                row = by_id.get(parent["id"] if isinstance(parent, dict) else parent) if parent else None
            return "/" + "/".join(reversed(parts))

        return {r["id"]: {"id": r["id"], "path": full_path(r), "title": r.get("pageTitle") or ""} for r in rows}

    def sitemap_paths(self):
        xml = self.get(f"{BASE_URL}/sitemap.xml", expect="xml").text
        return sorted({re.sub(r"^https?://(www\.)?vsk\.ru", "", loc).rstrip("/") or "/" for loc in re.findall(r"<loc>([^<]+)</loc>", xml)})
