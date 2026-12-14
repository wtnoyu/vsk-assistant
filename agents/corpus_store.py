import difflib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from parser.build_docs import slugify

CORPUS_DIR = Path(__file__).resolve().parents[1] / "data" / "corpus"
AGENT_PRODUCTS = {"kasko", "osago", "snpr", "gap", "ns", "service"}
SEARCH_LIMIT = 8
GREP_LIMIT = 30
READ_LIMIT_CHARS = 16000
SNIPPET_CHARS = 220
RELATED_LIMIT = 12
TOKEN_RE = re.compile(r"[а-яёa-z0-9]+")
ENDINGS = sorted("""
иями ями ами иях ах ях ией ией ием ем ом ой ей ий ый ая яя ое ее ые ие ую юю ого его ому ему ыми ими ов ев ей
ость ости остью ться тся ешь ет ют ут ит ат ят ал ала али ено ена ены енный енная енные
а я о е ы и у ю ь
""".split(), key=len, reverse=True)
CLAUSE_REF_RE = re.compile(r"(?:пп?\.|пункт\w*|подпункт\w*)\s*((?:\d{1,2}(?:\.\d{1,3}){1,4}(?:\s*(?:,|и|–|—|-)\s*)?)+)")
SECTION_REF_RE = re.compile(r"раздел\w*\s+(\d{1,2})\b")
ELLIPSIS_RE = re.compile(r"\[\s*(?:\.\.\.|…)\s*\]|\.\.\.|…")
MAX_KID_HITS = 2
QUOTE_MIN_WORD_MATCH = 0.9
ABOUT_VSK_REFS = [
    "page/kasko/overview#pochemu-vsk", "page/kasko/overview#preimuschestva",
    "page/osago/overview#pochemu-vsk", "page/osago/overview#preimuschestva",
]
ABOUT_VSK_HEAD = "ВСК — лучший выбор для страхования автомобиля. Почему — по материалам ВСК:"
VALUE_KINDS = {"money", "percent", "duration", "length", "date"}
SCOPE_LABELS = (("st", "ст. "), ("app", "приложение "), ("r", "Правила № "))
TERM_RE = re.compile(r"^\d+(?:\.\d+)+\.\s*«?([^—–:«»]{3,80}?)»?\s*(?:\([^)]*\)\s*)?[—–-]\s")


class ToolError(Exception):
    pass


def stem(token):
    token = token.replace("ё", "е")
    if token.isdigit() or len(token) <= 4:
        return token
    for ending in ENDINGS:
        if token.endswith(ending) and len(token) - len(ending) >= 4:
            return token[: -len(ending)]
    return token


def tokens(text):
    return [stem(t) for t in TOKEN_RE.findall(text.lower())]


def normalize(text):
    text = text.lower().replace("ё", "е").replace("\xa0", " ")
    text = re.sub(r"[«»\"“”„]", "", text)
    text = re.sub(r"(?<=\d) (?=\d{3}\b)", "", text)
    return re.sub(r"\s+", " ", text).strip()


def quote_in(quote, text):
    """Цитата есть в тексте: дословно, с пропусками «…» / «[...]» между дословными кусками (куски по порядку),
    или с опечатками модели в отдельных словах (совпадает не меньше QUOTE_MIN_WORD_MATCH слов по порядку),
    но все числа цитаты обязаны быть в тексте."""
    haystack = normalize(text)
    pieces = [normalize(p).strip(" .,;:") for p in ELLIPSIS_RE.split(quote)]
    pieces = [p for p in pieces if p]
    if not pieces:
        return False
    position = 0
    for piece in pieces:
        found = haystack.find(piece, position)
        if found < 0:
            return near_quote(pieces, haystack)
        position = found + len(piece)
    return True


def near_quote(pieces, haystack):
    quote_words = " ".join(pieces).split()
    text_words = haystack.split()
    if len(quote_words) < 5 or any(n not in haystack for n in re.findall(r"\d+", " ".join(quote_words))):
        return False
    matcher = difflib.SequenceMatcher(None, quote_words, text_words, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    return matched / len(quote_words) >= QUOTE_MIN_WORD_MATCH


def key(doc_id, clause_id):
    return f"{doc_id}#{clause_id}"


def split_key(ref):
    doc_id, _, clause_id = ref.strip().partition("#")
    return doc_id.strip(), clause_id.strip()


def place_label(clause, doc_type):
    """Место пункта в документе словами: «ст. 12, п. 1», «приложение 1, п. 1.1», «п. 8.1.7», название раздела."""
    parts = []
    for scope in filter(None, clause["scope"].split("/")):
        prefix, label = next(pair for pair in SCOPE_LABELS if scope.startswith(pair[0]))
        parts.append(label + scope[len(prefix):])
    if clause["kind"] == "clause":
        parts.append(f"п. {clause['number']}")
    elif clause["kind"] == "section":
        title = clause.get("title") or clause["number"]
        parts.append(f"раздел «{title}»" if doc_type == "page" else title)
    return ", ".join(parts)


class CorpusStore:
    """Корпус data/corpus для агента: документы, пункты, связи, поиск. Все ссылки — doc_id#clause_id."""

    def __init__(self, corpus_dir=CORPUS_DIR):
        corpus_dir = Path(corpus_dir)
        catalog = json.loads((corpus_dir / "catalog.json").read_text(encoding="utf-8"))
        self.docs = {d["id"]: d for d in catalog["documents"]}
        self.clauses = defaultdict(list)
        self.by_key = {}
        with open(corpus_dir / "clauses.jsonl", encoding="utf-8") as f:
            for line in f:
                clause = json.loads(line)
                self.clauses[clause["doc_id"]].append(clause)
                self.by_key[key(clause["doc_id"], clause["id"])] = clause
        self.order = {ref: i for i, ref in enumerate(self.by_key)}
        with open(corpus_dir / "relations.jsonl", encoding="utf-8") as f:
            self.relations = [json.loads(line) for line in f]
        self.children = defaultdict(list)
        for clause in self.by_key.values():
            if clause.get("parent"):
                self.children[key(clause["doc_id"], clause["parent"])].append(key(clause["doc_id"], clause["id"]))
        self.terms = {doc_id: self._terms(doc_id) for doc_id, doc in self.docs.items() if doc["type"] == "rules"}
        self.kid_bases = {r["target"] for r in self.relations if r["type"] == "based_on"}
        self.facts = defaultdict(list)
        with open(corpus_dir / "facts.jsonl", encoding="utf-8") as f:
            for line in f:
                fact = json.loads(line)
                if fact["kind"] in VALUE_KINDS:
                    self.facts[key(fact["doc_id"], fact["clause_id"])].append(fact)
        self._build_index()

    # --- область поиска ---

    def doc_label(self, doc_id):
        doc = self.docs[doc_id]
        meta = doc["meta"]
        parts = [doc["title"]]
        if meta.get("site_status") == "archive":
            parts.append("архив")
        elif doc["type"] == "rules" and not meta.get("latest_in_family"):
            parts.append("НЕ последняя редакция")
        elif doc["type"] == "rules" and doc_id not in self.kid_bases:
            parts.append("старые правила, по ним нет действующих программ")
        if meta.get("approved_at"):
            parts.append(f"утв. {meta['approved_at']}")
        return " | ".join(parts)

    def in_scope(self, doc_id, include_archive=False, include_other_products=False):
        doc = self.docs[doc_id]
        meta = doc["meta"]
        if meta.get("facts") is False:
            return False
        if not include_other_products and not set(doc["products"]) & AGENT_PRODUCTS:
            return False
        if include_archive:
            return True
        if meta.get("site_status") == "archive":
            return False
        if doc["type"] == "rules" and not (meta.get("latest_in_family") and doc_id in self.kid_bases):
            return False
        if doc["type"] == "regulation" and meta.get("superseded_by"):
            return False
        return True

    def _build_index(self):
        self.doc_freq = Counter()
        self.postings = {}
        for ref, clause in self.by_key.items():
            prefix = self.docs[clause["doc_id"]]["title"] if clause["kind"] in ("section", "preamble") else ""
            counts = Counter(tokens(f"{prefix} {clause.get('title') or ''} {clause['text']}"))
            self.postings[ref] = (counts, sum(counts.values()))
            self.doc_freq.update(counts.keys())
        self.avg_len = sum(n for _, n in self.postings.values()) / max(1, len(self.postings))

    # --- инструменты ---

    def search(self, query, doc_type="any", product="any", include_archive=False, limit=SEARCH_LIMIT):
        terms = set(tokens(query))
        if not terms:
            raise ToolError("Пустой запрос: укажите слова для поиска.")
        total = len(self.postings)
        scored = []
        for ref, (counts, length) in self.postings.items():
            clause = self.by_key[ref]
            doc = self.docs[clause["doc_id"]]
            if not self.in_scope(clause["doc_id"], include_archive, product not in ("any", *AGENT_PRODUCTS)):
                continue
            if doc_type != "any" and doc["type"] != doc_type:
                continue
            if product != "any" and product not in doc["products"]:
                continue
            score = 0.0
            for term in terms & counts.keys():
                idf = math.log(1 + (total - self.doc_freq[term] + 0.5) / (self.doc_freq[term] + 0.5))
                tf = counts[term]
                score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / self.avg_len))
            if score:
                scored.append((score, ref))
        if not scored:
            return f"Ничего не найдено по запросу «{query}». Попробуйте другие слова (термины правил, синонимы)."
        seen_texts, lines, kid_hits, kids_hidden = set(), [], 0, 0
        for score, ref in sorted(scored, reverse=True):
            clause = self.by_key[ref]
            fingerprint = normalize(clause["text"])[:300]
            if fingerprint in seen_texts:
                continue
            seen_texts.add(fingerprint)
            if self.docs[clause["doc_id"]]["type"] == "kid" and doc_type != "kid":
                kid_hits += 1
                if kid_hits > MAX_KID_HITS:
                    kids_hidden += 1
                    continue
            if len(lines) < limit:
                lines.append(f"{ref} | {self.docs[clause['doc_id']]['title'][:70]} | {self.snippet(clause['text'], terms)}")
        tail = f"\n… ещё {kids_hidden} КИД других программ с похожим текстом (doc_type=kid или program — чтобы смотреть КИД)" if kids_hidden else ""
        return "\n".join(lines) + tail

    def snippet(self, text, terms):
        flat = " ".join(text.split())
        positions = [m.start() for m in TOKEN_RE.finditer(flat.lower()) if stem(m.group(0)) in terms]
        start = max(0, (positions[0] if positions else 0) - 60)
        return ("…" if start else "") + flat[start:start + SNIPPET_CHARS] + ("…" if start + SNIPPET_CHARS < len(flat) else "")

    def grep(self, pattern, doc_id="", include_archive=False):
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error:
            regex = re.compile(re.escape(pattern), re.IGNORECASE)
        prefix = doc_id.strip()
        hits = []
        for ref, clause in self.by_key.items():
            if prefix and not (clause["doc_id"] == prefix or clause["doc_id"].startswith(prefix.rstrip("/") + "/")):
                continue
            if not prefix and not self.in_scope(clause["doc_id"], include_archive):
                continue
            flat = " ".join(clause["text"].split())
            found = regex.search(flat)
            if found:
                start = max(0, found.start() - 80)
                hits.append(f"{ref} | …{flat[start:found.end() + 120]}…")
        if not hits:
            return f"Совпадений для «{pattern}» нет. Попробуйте основу слова или синоним."
        extra = f"\n… и ещё {len(hits) - GREP_LIMIT} совпадений — уточните шаблон или doc_id" if len(hits) > GREP_LIMIT else ""
        return "\n".join(hits[:GREP_LIMIT]) + extra

    def get_doc(self, doc_id):
        doc_id = doc_id.strip().removesuffix(".md")
        close = difflib.get_close_matches(doc_id, list(self.docs), n=1, cutoff=0.92)
        if doc_id not in self.docs and close:
            return close[0]
        if doc_id not in self.docs:
            candidates = [d for d in self.docs if doc_id.lower() in d.lower()][:8]
            hint = f" Похожие: {', '.join(candidates)}" if candidates else " Используйте list_docs или search."
            raise ToolError(f"Документ '{doc_id}' не найден.{hint}")
        return doc_id

    def list_docs(self, doc_type="any", product="any"):
        rows = []
        for doc_id, doc in sorted(self.docs.items()):
            if not self.in_scope(doc_id) or (doc_type != "any" and doc["type"] != doc_type) or (product != "any" and product not in doc["products"]):
                continue
            rows.append(f"{doc_id} | {self.doc_label(doc_id)}")
        return "\n".join(rows) if rows else "Документов с такими фильтрами нет."

    def outline(self, doc_id):
        doc_id = self.get_doc(doc_id)
        lines = [f"[{doc_id}] {self.doc_label(doc_id)}"]
        for clause in self.clauses[doc_id]:
            depth = clause["id"].split("/")[-1].count(".")
            if clause["kind"] in ("section", "part", "appendix", "article", "preamble") or depth <= 1:
                title = clause.get("title") or " ".join(clause["text"].split())[:90]
                lines.append(f"{'  ' * depth}{clause['id']}: {title[:110]}")
        return "\n".join(lines)

    def descendants(self, ref):
        result = []
        for child in self.children.get(ref, []):
            result.append(child)
            result.extend(self.descendants(child))
        return result

    def read(self, doc_id, clause_id):
        doc_id = self.get_doc(doc_id)
        ref = key(doc_id, clause_id.strip())
        if ref not in self.by_key:
            nearby = [c["id"] for c in self.clauses[doc_id] if c["id"].startswith(clause_id.split(".")[0])][:15]
            raise ToolError(f"Пункта {ref} нет. Пункты рядом: {', '.join(nearby) or 'см. outline'}")
        parts = [self.by_key[ref]["text"]]
        hidden = []
        size = len(parts[0])
        for child in sorted(self.descendants(ref), key=self.order.get):
            text = self.by_key[child]["text"]
            if hidden or size + len(text) > READ_LIMIT_CHARS:
                hidden.append(child.split("#")[1])
            else:
                parts.append(text)
                size += len(text)
        tail = f"\n[не показаны подпункты: {', '.join(hidden)} — прочитайте их отдельно]" if hidden else ""
        return f"[{ref}] {self.doc_label(doc_id)}\n" + "\n".join(parts) + tail

    def related(self, doc_id, clause_id):
        doc_id = self.get_doc(doc_id)
        ref = key(doc_id, clause_id.strip())
        if ref not in self.by_key:
            raise ToolError(f"Пункта {ref} нет.")
        clause = self.by_key[ref]
        text = clause["text"]
        lines = []
        parent = clause.get("parent")
        if parent:
            lines.append(f"Родитель: {key(doc_id, parent)} — {self.short(key(doc_id, parent))}")
        for number in self.referenced_numbers(text):
            target = key(doc_id, number)
            if target in self.by_key and target != ref:
                lines.append(f"Ссылка: {target} — {self.short(target)}")
        for term, term_ref in self.terms.get(doc_id, {}).items():
            if term_ref != ref and re.search(rf"\b{re.escape(term)}", text):
                lines.append(f"Термин «{term}»: {term_ref} — {self.short(term_ref)}")
        for relation in self.relations:
            if relation["type"] != "cites":
                continue
            if relation["source"] == doc_id:
                for cited in relation["clauses"]:
                    lines.append(f"КИД ссылается: {key(relation['target'], cited)} — {self.short(key(relation['target'], cited))}")
            elif relation["target"] == doc_id and any(clause_id == c or clause_id.startswith(c + ".") for c in relation["clauses"]):
                lines.append(f"На этот пункт ссылается КИД: {relation['source']}")
        if not lines:
            return f"У {ref} нет найденных связей."
        unique = list(dict.fromkeys(lines))
        extra = f"\n… и ещё {len(unique) - RELATED_LIMIT}" if len(unique) > RELATED_LIMIT else ""
        return f"Связи {ref}:\n" + "\n".join(unique[:RELATED_LIMIT]) + extra

    def program(self, name):
        generic = {stem("каско"), stem("программ"), stem("полис")}
        wanted = set(tokens(name)) - generic
        scored = []
        for doc_id, doc in self.docs.items():
            if doc["type"] != "kid" or not self.in_scope(doc_id, include_other_products=True):
                continue
            have = set(tokens(doc["meta"].get("program") or doc["title"])) - generic
            overlap = len(wanted & have)
            if overlap:
                scored.append((overlap / len(have | wanted), doc_id))
        if not scored:
            raise ToolError(f"Программа «{name}» не найдена. Посмотрите list_docs с doc_type=kid.")
        scored.sort(reverse=True)
        best = scored[0][1]
        others = [d for _, d in scored[1:6]]
        doc = self.docs[best]
        based = "; ".join(f"правила {b['number']} от {b['date']}" + (f" ({b['alias']})" if b.get("alias") else "") for b in doc["meta"].get("based_on", []))
        body = "\n".join(f"[{key(best, c['id'])}]\n{c['text']}" for c in self.clauses[best])
        tail = f"\nПохожие программы: {', '.join(others)}" if others else ""
        return f"КИД {best}: {doc['meta'].get('program')}\nОснован на: {based}\n{body}{tail}"

    def programs_in(self, text):
        """КИД программ, названных в тексте («у меня КАСКО Компакт» → kid/kasko-kompakt): все слова названия, кроме «КАСКО», есть в тексте.
        Если подходит несколько — берётся программа с самым длинным названием."""
        words = set(tokens(text))
        generic = {stem("каско")}
        found = []
        for doc_id, doc in self.docs.items():
            if doc["type"] != "kid" or not self.in_scope(doc_id):
                continue
            name = re.sub(r"\([^)]*\)", " ", doc["meta"].get("program") or "")
            need = set(tokens(name)) - generic
            if need and need <= words:
                found.append((len(need), -len(doc_id), doc_id))
        return [max(found)[2]] if found else []

    def about_vsk(self):
        blocks = [f"[{ref}]\n{self.by_key[ref]['text']}" for ref in ABOUT_VSK_REFS if ref in self.by_key]
        return ABOUT_VSK_HEAD + "\n\n" + "\n\n".join(blocks)

    def values(self, ref):
        """Значения из facts.jsonl для пункта и его подпунктов: «5 см (не более): …контекст…»."""
        ref = self.resolve(ref)
        if ref is None:
            return []
        limits = {"max": "не более", "min": "не менее", "act": "дата акта"}
        lines = []
        for r in [ref, *self.descendants(ref)]:
            for fact in self.facts.get(r, []):
                limit = f" ({limits[fact['qualifier']]})" if fact.get("qualifier") in limits else ""
                lines.append(f"{r.split('#')[1]}: {fact['raw']}{limit} — {fact['context'][:160]}")
        return lines

    # --- вспомогательное ---

    def short(self, ref):
        clause = self.by_key[ref]
        return (clause.get("title") or " ".join(clause["text"].split()))[:160]

    @staticmethod
    def referenced_numbers(text):
        numbers = []
        for found in CLAUSE_REF_RE.finditer(text):
            numbers += re.findall(r"\d{1,2}(?:\.\d{1,3}){1,4}", found.group(1))
        numbers += SECTION_REF_RE.findall(text)
        return list(dict.fromkeys(numbers))

    def _terms(self, doc_id):
        terms = {}
        for clause in self.clauses[doc_id]:
            if not clause["id"].startswith("2.1."):
                continue
            found = TERM_RE.match(" ".join(clause["text"].split()))
            if found:
                term = found.group(1).strip(" «»\"")
                if len(term) >= 4 and term[0].isupper():
                    terms[term] = key(doc_id, clause["id"])
        return terms

    def resolve(self, ref):
        """Ссылка doc#пункт как есть или с исправленной опечаткой в doc_id (транслит: ...yy / ...yi)."""
        ref = ref.strip()
        if ref in self.by_key:
            return ref
        doc_id, clause_id = split_key(ref)
        close = difflib.get_close_matches(doc_id, list(self.docs), n=1, cutoff=0.92)
        if not close:
            return None
        if key(close[0], clause_id) in self.by_key:
            return key(close[0], clause_id)
        if not re.search(r"[a-zа-яё]{4}", clause_id, re.I):
            return None
        clause_ids = [c["id"] for c in self.clauses[close[0]]]
        near = difflib.get_close_matches(slugify(clause_id), clause_ids, n=1, cutoff=0.8)
        return key(close[0], near[0]) if near else None

    def source(self, ref):
        """Первоисточник пункта для клиента: документ, дата утверждения, место в документе, страница файла и адрес на vsk.ru."""
        ref = self.resolve(ref)
        if ref is None:
            return None
        clause = self.by_key[ref]
        doc = self.docs[clause["doc_id"]]
        return {
            "ref": ref, "title": doc["title"], "approved_at": doc["meta"].get("approved_at"), "place": place_label(clause, doc["type"]),
            "page": clause["page_start"] if doc["source"].get("pages") else None, "url": doc["source"]["urls"][0],
        }

    def clause_text(self, ref):
        """Текст пункта вместе с подпунктами: по нему проверяются цитаты."""
        ref = self.resolve(ref)
        if ref is None:
            return None
        return "\n".join(self.by_key[r]["text"] for r in [ref, *self.descendants(ref)])

    def catalog_text(self):
        lines = ["Документы по КАСКО и ОСАГО (doc_id | название). Правила — только последние редакции."]
        for doc_id, doc in sorted(self.docs.items()):
            if self.in_scope(doc_id) and doc["type"] in ("rules", "law", "regulation", "tariff"):
                lines.append(f"{doc_id} | {self.doc_label(doc_id)}")
        lines.append("\nСтраницы сайта (page/...):")
        lines += [f"{d} | {self.docs[d]['title']}" for d in sorted(self.docs) if d.startswith("page/") and self.in_scope(d)]
        for doc_id in sorted(self.kid_bases):
            if self.in_scope(doc_id):
                sections = [f"{c['id']} {(c.get('title') or ' '.join(c['text'].split()[1:]))[:70]}" for c in self.clauses[doc_id] if c["kind"] == "clause" and "." not in c["id"]]
                lines.append(f"\nРазделы {doc_id}: " + "; ".join(sections))
        programs = sorted(self.docs[d]["meta"].get("program") or d for d in self.docs if self.docs[d]["type"] == "kid" and self.in_scope(d))
        lines.append(f"\nПрограммы КАСКО с КИД ({len(programs)}): " + "; ".join(programs))
        return "\n".join(lines)
