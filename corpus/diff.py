import json

from corpus.build import OUT_DIR


def load_facts(path=OUT_DIR / "facts.jsonl"):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def diff_facts(facts, old_id, new_id):
    """Сравнить значения двух редакций по ключу факта (семейство#пункт#вид№): что изменилось, исчезло, появилось."""
    old = {f["key"]: f for f in facts if f["doc_id"] == old_id}
    new = {f["key"]: f for f in facts if f["doc_id"] == new_id}
    return {
        "changed": [(old[k], new[k]) for k in sorted(old.keys() & new.keys()) if old[k]["value"] != new[k]["value"]],
        "removed": [old[k] for k in sorted(old.keys() - new.keys())],
        "added": [new[k] for k in sorted(new.keys() - old.keys())],
    }
