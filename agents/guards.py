import re

from agents.schema import SUPPORT_CONTACT

PHONE_RE = re.compile(r"(?:\+7|8)[\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-]*\d{1,2}[\s\-]*\d{2}(?:[\s\-]*\d{1,2})?")
NUMBER_RE = re.compile(r"\d{1,3}(?:[   ]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?")


def normalize(text):
    text = text.lower().replace("ё", "е").replace(" ", " ").replace(" ", " ")
    text = re.sub(r"(?<=\d) (?=\d{3}\b)", "", text)
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    return re.sub(r"\s+", " ", text)


def extract_numbers(text):
    text = PHONE_RE.sub(" ", text)
    return {re.sub(r"[   ]", "", n).replace(",", ".") for n in NUMBER_RE.findall(text)}


def ungrounded_numbers(answer, allowed_text):
    allowed = extract_numbers(allowed_text)
    return sorted(n for n in extract_numbers(answer.factual_text()) if n not in allowed)


def unverified_quotes(evidence, store):
    bad = []
    for item in evidence:
        try:
            body = normalize(store.get(item.doc_id).body)
        except Exception:
            bad.append(item)
            continue
        quote = normalize(item.quote).strip(" .…\"«»")
        if quote and quote not in body:
            bad.append(item)
    return bad


def check_answer(answer, evidence, store, context_text):
    unverified = unverified_quotes(evidence, store)
    verified = "\n".join(e.quote for e in evidence if e not in unverified)
    return {
        "ungrounded_numbers": ungrounded_numbers(answer, "\n".join([verified, context_text, SUPPORT_CONTACT])),
        "unverified_quotes": [e.model_dump() for e in unverified],
        "unknown_sources": [s.doc_id for s in answer.sources() if s.doc_id not in store.docs],
    }


def guard_ok(report):
    return not any(report.values())
