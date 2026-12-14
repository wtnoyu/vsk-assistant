import re
from pathlib import Path

import yaml

CONCEPTS_PATH = Path(__file__).resolve().parents[1] / "data" / "kb" / "concepts.yaml"
MAX_HINTS = 4
TITLE_CHARS = 90
MAX_VALUES = 4


def words_of(text):
    return re.findall(r"[а-яa-z0-9]+", str(text).lower().replace("ё", "е"))


class ConceptIndex:
    """Ручной индекс тем (data/kb/concepts.yaml): слова клиента → пункты документов по ролям."""

    def __init__(self, store, path=CONCEPTS_PATH):
        self.store = store
        self.concepts = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["concepts"]

    def match(self, question, limit=MAX_HINTS):
        """Темы, слова которых есть в вопросе; сначала темы с более длинными совпадениями."""
        text = words_of(question)
        scored = []
        for concept in self.concepts:
            if concept.get("requires") and not any(self.has(text, w) for w in concept["requires"]):
                continue
            score = sum(len(str(w)) for w in concept["words"] if self.has(text, w))
            if score:
                scored.append((score, concept["id"], concept))
        scored.sort(key=lambda item: -item[0])
        return [concept for _, _, concept in scored[:limit]]

    @staticmethod
    def has(text, phrase):
        """Каждое слово фразы темы начинает слово вопроса подряд («страхов сумм» ~ «страховую сумму»); «$» в конце — последнее слово целиком."""
        phrase = str(phrase)
        whole = phrase.endswith("$")
        parts = words_of(phrase)
        for i in range(len(text) - len(parts) + 1):
            window = text[i:i + len(parts)]
            if all(w.startswith(p) for w, p in zip(window, parts)) and (not whole or window[-1] == parts[-1]):
                return True
        return False

    def card(self, concept):
        lines = [f"«{concept['title']}»"]
        for role, refs in concept["refs"].items():
            items = [f"{ref} ({self.store.short(ref)[:TITLE_CHARS]}{self.values_note(ref)})" for ref in refs if ref in self.store.by_key]
            if items:
                lines.append(f"  {role}: " + "; ".join(items))
        if concept.get("note"):
            lines.append(f"  важно: {concept['note']}")
        return "\n".join(lines)

    def values_note(self, ref):
        """Значения пункта из facts.jsonl («5 507 ₽», «5 см»): по ним видно, есть ли в пункте нужная сумма или срок."""
        raws = list(dict.fromkeys(f["raw"] for f in self.store.facts.get(ref, [])))[:MAX_VALUES]
        return f"; значения: {', '.join(raws)}" if raws else ""

    def hints(self, question):
        found = self.match(question)
        if not found:
            return ""
        cards = "\n".join(self.card(c) for c in found)
        return f"[Темы вопроса — где об этом написано; прочитай нужные пункты сам]\n{cards}"

    def topic(self, name):
        found = self.match(name, limit=2) or [c for c in self.concepts if name.strip().lower() in (c["id"], c["title"].lower())]
        if not found:
            titles = "; ".join(c["title"] for c in self.concepts)
            return f"Тема «{name}» не найдена. Темы: {titles}"
        return "\n".join(self.card(c) for c in found)

    def titles(self):
        return "; ".join(c["title"] for c in self.concepts)
