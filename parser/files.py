import hashlib
import json
import mimetypes
import re
import time
from pathlib import Path

import requests

from parser.build_docs import collect_file_refs, slugify
from parser.cms import BlockedError, CmsClient
from parser.fetch import RAW_DIR

FILES_DIR = Path(__file__).resolve().parents[1] / "data" / "files"
MANIFEST_NAME = "manifest.json"
BLOCK_WAIT_S = 30 * 60
MAX_BLOCK_WAITS = 4
RETRY_STATUSES = ("error", "skipped_media")
EXTENSIONS = {
    "application/pdf": ".pdf",
    "application/msword": ".doc",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.ms-excel": ".xls",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/rtf": ".rtf",
    "application/zip": ".zip",
    "text/plain": ".txt",
}


def collect_refs(raw_dir=RAW_DIR):
    refs = {}
    for path in sorted(raw_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        for file_id, ref in collect_file_refs(record["payload"]).items():
            merged = refs.setdefault(file_id, {**ref, "sources": []})
            for field in ("title", "filename", "type", "filesize"):
                merged[field] = merged[field] or ref[field]
            if record["source"]["id"] not in merged["sources"]:
                merged["sources"].append(record["source"]["id"])
    return refs


def load_manifest(files_dir=FILES_DIR):
    path = files_dir / MANIFEST_NAME
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"assets": {}, "files": {}}


def save_manifest(manifest, files_dir=FILES_DIR):
    files_dir.mkdir(parents=True, exist_ok=True)
    tmp = files_dir / (MANIFEST_NAME + ".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(files_dir / MANIFEST_NAME)


def base_type(content_type):
    return (content_type or "").split(";")[0].strip().lower()


def extension(ref, content_type, disposition, content=b""):
    if content.startswith(b"%PDF"):
        return ".pdf"
    by_type = EXTENSIONS.get(content_type) or (mimetypes.guess_extension(content_type) if content_type not in ("", "application/octet-stream") else None)
    if by_type:
        return by_type
    for name in (ref["filename"], *re.findall(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)', disposition or "")):
        suffix = Path(name.strip()).suffix.lower()
        if re.fullmatch(r"\.[a-z0-9]{2,5}", suffix):
            return suffix
    return ".bin"


def pending_refs(refs, manifest):
    return [r for file_id, r in refs.items() if manifest["assets"].get(file_id, {}).get("status", "error") in RETRY_STATUSES]


def download_with_waits(client, file_id, wait_s, max_waits, report):
    for attempt in range(max_waits + 1):
        try:
            return client.download(file_id)
        except BlockedError:
            if attempt == max_waits:
                raise
            report(f"сайт показал проверку от ботов: пауза {wait_s // 60} мин ({attempt + 1}/{max_waits}), потом продолжаю")
            time.sleep(wait_s)


def store(ref, response, manifest, files_dir):
    content_type = base_type(response.headers.get("content-type"))
    content = response.content
    sha = hashlib.sha256(content).hexdigest()
    entry = manifest["files"].get(sha)
    if entry:
        entry["asset_ids"] = sorted(set(entry["asset_ids"]) | {ref["id"]})
        entry["sources"] = sorted(set(entry["sources"]) | set(ref["sources"]))
        return {"status": "duplicate", "sha256": sha}
    title = ref["title"] or Path(ref["filename"]).stem or ref["id"]
    name = f"{slugify(title)[:80] or 'file'}-{sha[:8]}{extension(ref, content_type, response.headers.get('content-disposition'), content)}"
    files_dir.mkdir(parents=True, exist_ok=True)
    (files_dir / name).write_bytes(content)
    manifest["files"][sha] = {
        "path": name, "title": title, "size": len(content), "content_type": content_type,
        "asset_ids": [ref["id"]], "sources": sorted(ref["sources"]),
    }
    return {"status": "saved", "sha256": sha}


def prune(manifest, refs, files_dir):
    removed = [file_id for file_id in manifest["assets"] if file_id not in refs]
    for file_id in removed:
        del manifest["assets"][file_id]
    for sha, entry in list(manifest["files"].items()):
        entry["asset_ids"] = [a for a in entry["asset_ids"] if a in manifest["assets"]]
        if not entry["asset_ids"]:
            (files_dir / entry["path"]).unlink(missing_ok=True)
            del manifest["files"][sha]
    return removed


def download_files(refs, client=None, files_dir=FILES_DIR, wait_s=BLOCK_WAIT_S, max_waits=MAX_BLOCK_WAITS, limit=None, report=print):
    client = client or CmsClient()
    manifest = load_manifest(files_dir)
    removed = prune(manifest, refs, files_dir)
    if removed:
        report(f"убрано ссылок, которых больше нет на сайте: {len(removed)}")
    for file_id, ref in refs.items():
        if file_id in manifest["assets"]:
            manifest["assets"][file_id]["sources"] = ref["sources"]
    todo = pending_refs(refs, manifest)[:limit]
    for number, ref in enumerate(todo, start=1):
        try:
            response = download_with_waits(client, ref["id"], wait_s, max_waits, report)
            result = store(ref, response, manifest, files_dir)
        except requests.HTTPError as error:
            result = {"status": "error", "error": f"HTTP {error.response.status_code if error.response is not None else '?'}"}
        except BlockedError:
            save_manifest(manifest, files_dir)
            raise
        manifest["assets"][ref["id"]] = {**result, "title": ref["title"], "sources": ref["sources"]}
        save_manifest(manifest, files_dir)
        report(f"[{number}/{len(todo)}] {result['status']:<13} {ref['title'][:70]}")
    save_manifest(manifest, files_dir)
    return manifest


def summary(manifest):
    statuses = {}
    for asset in manifest["assets"].values():
        statuses[asset["status"]] = statuses.get(asset["status"], 0) + 1
    size = sum(f["size"] for f in manifest["files"].values())
    return {"assets": len(manifest["assets"]), "statuses": statuses, "unique_files": len(manifest["files"]), "size_mb": round(size / 1e6, 1)}
