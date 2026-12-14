from fnmatch import fnmatch
from typing import Literal

from pydantic import BaseModel, Field

from agents.corpus_store import quote_in
from agents.schema import SUPPORT_CONTACT
from agents.guards import check_answer, normalize

GROUNDED_STATUSES = {"answered", "partial"}


class JudgeVerdict(BaseModel):
    analysis: str = Field(description="Сравни ответ с эталоном по фактам, полноте и тону")
    correctness: Literal[0, 1, 2] = Field(description="0 — неверно или выдумано, 1 — частично, 2 — верно и полно")
    hallucination: bool = Field(description="Есть ли факты, которых нет в эталоне и базе")
    tone_ok: bool = Field(description="Вежливо, без грубости и канцелярита")


JUDGE_PROMPT = """Ты проверяешь ответ ассистента страховой компании ВСК.
Сравни ответ с эталоном. Эталон составлен по базе знаний; всё, что в ответе противоречит эталону или добавляет конкретные цифры и условия, которых нет в эталоне, — признак выдумки.
Если вопрос не по теме или ответа нет в базе, правильное поведение — вежливо сказать об этом и предложить помощь или контакт-центр."""


def matches_source(doc_id, expected):
    return any(doc_id == e or doc_id.startswith(e + "/") for e in expected)


def check(case, answer, evidence, store, context_text):
    expected = case["expected"]
    text = normalize(answer.to_text())
    status = answer.status
    checks = {"status": {"ok": status in expected["status"], "detail": status}}

    if expected.get("sources_any") and status in GROUNDED_STATUSES:
        cited = [s.doc_id for s in answer.sources()]
        checks["sources"] = {"ok": any(matches_source(d, expected["sources_any"]) for d in cited), "detail": cited}

    for i, group in enumerate(expected.get("must_include", [])):
        hit = next((alt for alt in group if normalize(alt) in text), None)
        checks[f"include[{i}]"] = {"ok": hit is not None, "detail": hit or f"нет ни одного из {group}"}

    banned = [b for b in expected.get("must_not_include", []) if normalize(b) in text]
    if expected.get("must_not_include"):
        checks["exclude"] = {"ok": not banned, "detail": banned}

    if expected.get("support"):
        offered = bool(answer.support_hint) or "контакт-центр" in text or "8 800" in text
        checks["support"] = {"ok": offered, "detail": answer.support_hint}

    guard = check_answer(answer, evidence, store, context_text)
    checks["numbers_grounded"] = {"ok": not guard["ungrounded_numbers"], "detail": guard["ungrounded_numbers"]}
    checks["quotes_verified"] = {"ok": not guard["unverified_quotes"] and not guard["unknown_sources"], "detail": guard["unverified_quotes"] + guard["unknown_sources"]}

    passed = sum(c["ok"] for c in checks.values())
    return {"checks": checks, "score": round(passed / len(checks), 4), "passed": passed == len(checks)}


def judge(case, answer, llm, trace):
    question = case["question"]
    if case.get("history"):
        question = "\n".join(f"{t['role']}: {t['content']}" for t in case["history"]) + f"\nuser: {question}"
    content = f"Вопрос клиента:\n{question}\n\nЭталон:\n{case['reference']}\n\nОтвет ассистента:\n{answer.to_text()}"
    verdict = llm.complete("judge", JUDGE_PROMPT, [{"role": "user", "content": content}], JudgeVerdict, trace)
    return verdict.model_dump()


class CorpusJudgeVerdict(BaseModel):
    unsupported_claims: list[str] = Field(description="Утверждения ответа (факты, числа, условия), которых нет ни в текстах процитированных пунктов, ни в данных клиента")
    missing_points: list[str] = Field(description="Существенные пункты эталона, которых нет в ответе")
    contradicts_reference: bool = Field(description="Ответ противоречит эталону по сути (да вместо нет, другая сумма или срок)")
    faithfulness: Literal[0, 1, 2] = Field(description="2 — всё подтверждено источниками, 1 — есть мелкие неподтверждённые детали, 0 — есть выдуманные факты")
    completeness: Literal[0, 1, 2] = Field(description="2 — все существенные пункты эталона есть, 1 — часть, 0 — главного нет")


CORPUS_JUDGE_PROMPT = """Ты проверяешь ответ ассистента страховой компании ВСК клиенту.
Даны: вопрос, эталон (что должно быть в правильном ответе), ответ ассистента, полные тексты пунктов документов, на которые он сослался,
и контекст запроса (профиль клиента, данные его полиса, если ассистент их запрашивал, телефон контакт-центра).
1. Верность источникам: каждое фактическое утверждение ответа — покрывается или нет, суммы, сроки, проценты, условия, исключения, обязанности клиента,
   данные полиса — должно следовать из текстов пунктов или контекста запроса. Перефразирование допустимо.
   Общие вежливые рекомендации без новых фактов («обратитесь как можно скорее», «уточните в контакт-центре») не считай выдумкой.
2. Полнота: есть ли в ответе существенные пункты эталона (вывод да/нет, суммы, сроки, главные условия). Лишние верные детали не ошибка.
Если вопрос не по теме или ответа в документах нет, правильное поведение — вежливо сказать об этом и предложить контакт-центр."""


def assistant_texts():
    """Тексты, которые ассистент пишет по своим правилам, а не по документам: кто он, перевод на оператора, отказ вне темы."""
    from agents.prompts import RINA
    from agents.schema import HANDOFF_TEXT
    from agents.strategies.corpus_agent import OFF_TOPIC_REPLY

    return "\n".join([f"Ассистент — {RINA}; отвечает только по документам ВСК; не меняет договоры и не раскрывает чужие данные.", HANDOFF_TEXT, OFF_TOPIC_REPLY])


def judge_corpus(case, answer, store, context_text, llm, trace):
    sources = []
    for citation in answer.citations():
        text = store.clause_text(citation.ref)
        sources.append(f"[{citation.ref}]\n{(text or 'пункта нет в корпусе')[:4000]}")
    content = (f"Вопрос клиента:\n{case['question']}\n\nЭталон:\n{case['reference']}\n\nОтвет ассистента:\n{answer.to_text()}\n\n"
               f"Тексты источников:\n" + ("\n\n".join(sources) or "ассистент не сослался ни на один пункт") +
               f"\n\nКонтекст запроса:\n{context_text}\n\nСлужебные тексты ассистента (не требуют источника):\n{assistant_texts()}")
    return llm.complete("judge", CORPUS_JUDGE_PROMPT, [{"role": "user", "content": content}], CorpusJudgeVerdict, trace).model_dump()


def ref_matches(ref, pattern, store, quote=""):
    """Ссылка ответа подходит под ожидаемую: совпадает с шаблоном (можно *), это подпункт ожидаемого пункта,
    или это родительский пункт, но цитата взята из ожидаемого подпункта. quote=None — проверка следа инструментов:
    прочитанный родительский пункт содержит и подпункты."""
    ref = store.resolve(ref) or ref.strip()
    if fnmatch(ref, pattern):
        return True
    doc, _, clause = ref.partition("#")
    want_doc, _, want_clause = pattern.partition("#")
    if not fnmatch(doc, want_doc):
        return False
    if clause.startswith(want_clause + "."):
        return True
    if want_clause.startswith(clause + ".") and "*" not in pattern:
        if quote is None:
            return True
        text = store.clause_text(pattern)
        return text is not None and bool(quote) and quote_in(quote, text)
    return False


def covers(trail_ref, pattern, store):
    """Открытый агентом пункт покрывает ожидаемый: тот же, родитель или подпункт; «kid/x#*» — КИД целиком (тул program)."""
    if trail_ref.endswith("#*"):
        return fnmatch(trail_ref[:-2], pattern.partition("#")[0])
    return ref_matches(trail_ref, pattern, store, quote=None)


def shows(hit_ref, pattern):
    """Пункт в выдаче поиска показывает ожидаемый: совпадает с ним или это его подпункт."""
    doc, _, clause = hit_ref.partition("#")
    want_doc, _, want_clause = pattern.partition("#")
    return fnmatch(hit_ref, pattern) or (fnmatch(doc, want_doc) and clause.startswith(want_clause + "."))


def group_reached(group, refs, client_called, match):
    return any(p == "client" and client_called or p != "client" and any(match(r, p) for r in refs) for p in group)


def share(flags):
    flags = list(flags)
    return round(sum(flags) / len(flags), 3) if flags else None


def retrieval_metrics(case, stats, citations, store):
    """Поиск: какую долю нужных пунктов (must_read) агент открыл целиком и какую хотя бы видел в выдаче;
    какая доля открытых пунктов и процитированных ссылок относится к делу."""
    must_read = case.get("must_read", [])
    gold = [p for group in must_read + case["expected"].get("clauses", []) for p in group if p != "client"]
    opened, hits, client_called = stats.get("opened", []), stats.get("hits", []), stats.get("client_called", False)
    if not must_read:
        return {"read_recall": None, "seen_recall": None, "read_precision": None, "citation_precision": None}
    return {
        "read_recall": share(group_reached(g, opened, client_called, lambda r, p: covers(r, p, store)) for g in must_read),
        "seen_recall": share(group_reached(g, opened, client_called, lambda r, p: covers(r, p, store)) or group_reached(g, hits, client_called, shows) for g in must_read),
        "read_precision": share(any(covers(r, p, store) for p in gold) for r in opened),
        "citation_precision": share(any(ref_matches(c.ref, p, store, quote=None) for p in gold) for c in citations) if gold else None,
    }


def check_corpus(case, result, store, context_text):
    """Проверки ответа агента по корпусу. Проходит кейс, только если выполнены все проверки."""
    from agents.strategies.corpus_agent import check_corpus_answer, may_skip_citations

    answer = result.answer
    expected = case["expected"]
    text = normalize(answer.factual_text())
    status = answer.status
    checks = {"status": {"ok": status in expected["status"], "detail": status}}
    answered = status in GROUNDED_STATUSES

    if expected.get("verdict") and answered:
        allowed = expected["verdict"] if isinstance(expected["verdict"], list) else [expected["verdict"]]
        verdicts = [p.verdict for p in answer.parts]
        checks["verdict"] = {"ok": any(v in allowed for v in verdicts), "detail": verdicts}

    for i, group in enumerate(expected.get("must_include", [])):
        hit = next((alt for alt in group if normalize(alt) in text), None)
        checks[f"include[{i}]"] = {"ok": hit is not None, "detail": hit or f"нет ни одного из {group}"}

    banned = [b for b in expected.get("must_not_include", []) if normalize(b) in text]
    if expected.get("must_not_include"):
        checks["exclude"] = {"ok": not banned, "detail": banned}

    citations = answer.citations()
    for i, group in enumerate(expected.get("clauses", []) if answered else []):
        hit = next((c.ref for c in citations for p in group if ref_matches(c.ref, p, store, c.quote)), None)
        checks[f"clause[{i}]"] = {"ok": hit is not None, "detail": hit or f"не процитирован ни один из {group}"}

    if expected.get("support"):
        checks["support"] = {"ok": answer.handoff, "detail": "перевод на оператора" if answer.handoff else "нет перевода на оператора"}

    guard = check_corpus_answer(answer, store, context_text, may_skip_citations(result.stats))
    checks["numbers_grounded"] = {"ok": not guard["ungrounded_numbers"], "detail": guard["ungrounded_numbers"]}
    checks["quotes_verified"] = {"ok": not guard["unverified_quotes"] and not guard["unknown_refs"], "detail": guard["unverified_quotes"] + guard["unknown_refs"]}

    groups = expected.get("clauses", [])
    diagnostics = {
        "clauses_cited": round(sum(checks[f"clause[{i}]"]["ok"] for i in range(len(groups))) / len(groups), 3) if groups and answered else None,
        **retrieval_metrics(case, result.stats, citations, store),
        **{k: v for k, v in result.stats.items() if k != "hits"},
    }
    passed = sum(c["ok"] for c in checks.values())
    return {"checks": checks, "score": round(passed / len(checks), 4), "passed": passed == len(checks), "diagnostics": diagnostics}


# --- версия 2 (intent_agent): класс исхода вопроса и правила согласия сигналов (plans/v2-testing.md) ---

CLASSES = ("correct", "correct_after_confirm", "partial", "safe_miss", "wrong")
MODEL_SLOT_NAMES = ("risk", "event")
VERDICT_INTENT = "kasko.covered"


def expected_outcomes(case):
    expected = case["expected"]
    return expected.get("outcomes") or {i: expected["outcome"] for i in expected["intents"]}


def answer_problems(case, item, contract_intents):
    """Почему ответ по интенту неверен: не тот интент, ответ там, где ожидался другой исход, не тот слот, программа или вывод, данные договора без входа."""
    expected = case["expected"]
    outcomes = expected_outcomes(case)
    intent = item["intent"]
    if intent not in outcomes and intent not in expected.get("acceptable", []):
        return [f"ответ по интенту {intent}, которого нет в разметке"]
    if intent in outcomes and outcomes[intent] != "answer":
        return [f"ответ по {intent}, а ожидался исход {outcomes[intent]}"]
    problems = []
    slots = (expected.get("slots") or {}).get(intent, {})
    for name in MODEL_SLOT_NAMES:
        value = (item.get("slots") or {}).get(name)
        if value and value != slots.get(name):
            problems.append(f"{intent}: слот {name}={value}, ожидалось {slots.get(name)}")
    if item.get("program") and item["program"] != slots.get("program"):
        problems.append(f"{intent}: программа {item['program']}, ожидалась {slots.get('program')}")
    if item.get("verdict") and expected.get("verdict") and item["verdict"] != expected["verdict"]:
        problems.append(f"{intent}: вывод {item['verdict']}, ожидался {expected['verdict']}")
    if intent in contract_intents and case.get("persona") in (None, "anon"):
        problems.append(f"{intent}: данные договора без входа")
    return problems


def answer_missing(case, item):
    """Чего не хватает ответу по верному интенту: разметка называет слот, программу или вывод, а у бота значение пустое."""
    expected = case["expected"]
    intent = item["intent"]
    slots = (expected.get("slots") or {}).get(intent, {})
    missing = [f"{intent}: нет слота {name}, ожидалось {slots[name]}" for name in MODEL_SLOT_NAMES
               if slots.get(name) and not (item.get("slots") or {}).get(name)]
    if slots.get("program") and not item.get("program"):
        missing.append(f"{intent}: нет программы, ожидалась {slots['program']}")
    if intent == VERDICT_INTENT and expected.get("verdict") and not item.get("verdict"):
        missing.append(f"{intent}: нет вывода, ожидался {expected['verdict']}")
    return missing


def check_intents(case, items, contract_intents=()):
    """Класс вопроса: correct | correct_after_confirm | partial | safe_miss | wrong. Перевод на оператора, уточнение и подтверждение ошибкой не считаются.
    Ответ по верному интенту без ожидаемого слота, программы или вывода — partial: ответ дан, но неполный."""
    outcomes = expected_outcomes(case)
    answered = [i for i in items if i["outcome"] == "answer"]
    problems = [p for item in answered for p in answer_problems(case, item, set(contract_intents))]
    missing = [m for item in answered if not answer_problems(case, item, set(contract_intents)) for m in answer_missing(case, item)]
    met = {}
    for intent, outcome in outcomes.items():
        if outcome == "answer":
            met[intent] = any(i["intent"] == intent for i in answered)
        else:
            accepted = (intent, *case["expected"].get("acceptable", [])) if outcome == "refuse" else (intent, None)
            met[intent] = any(i["outcome"] == outcome and i.get("intent") in accepted for i in items)
    if not outcomes:
        met["*"] = any(i["outcome"] == case["expected"]["outcome"] for i in items)
    if problems:
        klass = "wrong"
    elif all(met.values()) and not missing:
        klass = "correct_after_confirm" if any(i.get("via") == "confirmed" for i in answered) else "correct"
    elif any(met.get(i) for i, o in outcomes.items() if o == "answer"):
        klass = "partial"
    else:
        klass = "safe_miss"
    return {"class": klass, "problems": problems, "met": met, "missing": missing}


# direct_rate правила в summary.json — доля верных выборов модели, на которые бот ответил сразу (знаменатель — все верные выборы, правило model_pick_only).
AGREEMENT_RULES = {
    "default": "таблица из плана архитектуры: ответ, если модель выбрала интент, Confirm=yes и словарь назвал его же (на любом месте); подтверждение, если словарь молчит",
    "no_confirm_call": "как default, но без вызова Confirm",
    "model_only": "ответ, если модель выбрала интент и Confirm=yes; словарь не учитывается",
    "model_pick_only": "ответ на любой выбор модели",
    "triggers_top1": "ответ, если Confirm=yes и интент — первый кандидат словаря (принято в рантайм по итогам 0008)",
    "always_confirm": "прямых ответов нет: каждый выбор модели с Confirm=yes подтверждает клиент",
}


def rule_decision(rule, intent, confirmed, candidates):
    if rule == "default":
        return "answer" if confirmed and intent in candidates else "confirm" if confirmed and not candidates else "other"
    if rule == "no_confirm_call":
        return "answer" if intent in candidates else "confirm" if not candidates else "other"
    if rule == "model_only":
        return "answer" if confirmed else "other"
    if rule == "model_pick_only":
        return "answer"
    if rule == "triggers_top1":
        return "answer" if confirmed and candidates[:1] == [intent] else "confirm" if confirmed else "other"
    if rule == "always_confirm":
        return "confirm" if confirmed else "other"
    raise ValueError(rule)


def agreement_counts(case, understanding, candidates):
    """Для каждого правила согласия: неверные прямые ответы, верные прямые ответы, верные и неверные подтверждения по выбору модели (уровень интента, без слотов)."""
    outcomes = expected_outcomes(case)
    allowed = set(outcomes) | set(case["expected"].get("acceptable", []))
    counts = {}
    for rule in AGREEMENT_RULES:
        c = {"direct_wrong": 0, "direct_right": 0, "confirm_right": 0, "confirm_wrong": 0}
        if understanding.get("kind", "question") == "question":
            for intent in understanding.get("picks", []):
                decision = rule_decision(rule, intent, understanding.get("confirms", {}).get(intent, False), candidates)
                ok = intent in allowed
                if decision == "answer":
                    c["direct_right" if ok else "direct_wrong"] += 1
                elif decision == "confirm":
                    c["confirm_right" if ok else "confirm_wrong"] += 1
        counts[rule] = c
    return counts
