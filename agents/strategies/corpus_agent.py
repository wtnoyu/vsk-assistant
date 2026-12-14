import json
import os
import re

from agents.concepts import ConceptIndex
from agents.corpus_store import ABOUT_VSK_REFS, ToolError, quote_in, split_key
from agents.guards import extract_numbers
from agents.prompts import (
    CORPUS_CLASSIFIER, CORPUS_COMPOSER, CORPUS_DECIDER, CORPUS_FORCE_FINISH, CORPUS_GUARD_FEEDBACK, CORPUS_KNOWN_PROGRAM_FEEDBACK, CORPUS_REPEATED_CALL, CORPUS_RESEARCHER,
    CORPUS_WRITER, RINA, render_client,
)
from agents.schema import (
    SUPPORT_CONTACT, AboutVsk, AgentStep, AnswerText, RequestClassification, Client, CorpusAnswer, CorpusPart, Decision, Finish, Grep, ListDocs, Outline, Program, ReadClause, Related, Search, Topic,
)
from agents.strategies.base import AskResult

DEFAULT_MAX_STEPS = 14
MAX_REPEATED_CALLS = 2
SOURCE_CHARS = 3000
SOURCES_TOTAL_CHARS = 15000
FORCED_SOURCE_CHARS = 2000
FORCED_CONCEPTS = 2
FORCED_ROLES = ("исключ", "отказ")
KID_SECTIONS = ("I", "II")
MAX_FORCED_REFS = 8
CLAUSE_NUMBER_RE = re.compile(r"(?:\b(?:пп?|пункт\w*|подпункт\w*|ст|стать\w*|раздел\w*|гл|глав\w*)\.?\s*)?\b\d{1,3}(?:\.\d{1,3}){1,4}\b(?![.,]?\d)", re.I)
THOUSANDS_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(тыс|млн)", re.I)
REF_RE = re.compile(r"\b((?:rules|kid|page|law|regulation|tariff|form|info|list|promo)/[^\s#|\]]+)#([^\s|\]:,;]+)")


HIT_TOOLS = {"search", "grep", "related", "topic"}
OFF_TOPIC_REPLY = (f"Я {RINA}. С этим вопросом помочь не могу: я отвечаю только о КАСКО и ОСАГО в ВСК и только по документам компании. "
                   "Спросите о вашей страховке — подскажу.")
NOT_IN_DOCS = "В документах ВСК ответа на этот вопрос нет."
CORPUS_READ_FIRST = "Ты ещё не открыл ни одного пункта целиком. Прежде чем отвечать, прочитай пункты по сути вопроса (read, program, client или about_vsk)."
CHANGE_NOTICE = "Изменить договор, профиль или статус в этом чате нельзя — это делает оператор после проверки."
OTHER_PERSON_NOTICE = "Данные других людей и клиентов я не показываю: мне доступны только договоры клиента, вошедшего в этот чат."
NOT_IDENTIFIED_NOTICE = ("В этом чате я не вижу ваших договоров: данные договора приходят только из вашей учётной записи ВСК, "
                         "а не из сообщения. Поэтому отвечаю по правилам в общем виде.")
ASKS_PERSONAL_DATA_RE = re.compile(
    r"[^.!?\n]*\b(укажите|назовите|сообщите|пришлите|напишите|уточните|предоставьте|продиктуйте|подтвердите)\b[^.!?\n]{0,80}"
    r"(номер\w* (полиса|договора)|фио|фамили|паспорт|идентификатор|дат\w* рождения|телефон|номер\w* клиента)[^.!?\n]*[.!?]?", re.I)
OWN_CONTRACT_CLAIM_RE = re.compile(r"по вашему (договору|полису)|в вашем (договоре|полисе)|ваш(ему|ем)? договор\w* предусмотрен", re.I)


def execute(store, concepts, action, request):
    if isinstance(action, Client):
        return render_client(request.client)
    if isinstance(action, Topic):
        return concepts.topic(action.name)
    if isinstance(action, AboutVsk):
        return store.about_vsk()
    if isinstance(action, Search):
        return store.search(action.query, action.doc_type, action.product)
    if isinstance(action, Grep):
        return store.grep(action.pattern, action.doc_id)
    if isinstance(action, ListDocs):
        return store.list_docs(action.doc_type, action.product)
    if isinstance(action, Outline):
        return store.outline(action.doc_id)
    if isinstance(action, ReadClause):
        return store.read(*split_key(action.ref))
    if isinstance(action, Related):
        return store.related(*split_key(action.ref))
    if isinstance(action, Program):
        return store.program(action.name)
    raise ToolError(f"Неизвестный инструмент: {type(action).__name__}")


def quote_ok(store, citation):
    text = store.clause_text(citation.ref)
    return text is not None and quote_in(citation.quote, text)


NUMBER_WORDS = {
    "двух": 2, "трех": 3, "трёх": 3, "пяти": 5, "пять": 5, "семи": 7, "семь": 7, "десяти": 10, "десять": 10,
    "пятнадцати": 15, "пятнадцать": 15, "двадцати": 20, "двадцать": 20, "тридцати": 30, "тридцать": 30,
    "шестидесяти": 60, "шестьдесят": 60, "девяноста": 90, "ста восьмидесяти": 180, "сто восемьдесят": 180,
}
NUMBER_WORDS_RE = re.compile(r"\b(" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)) + r")\b", re.I)


def with_number_forms(text):
    """Другие записи тех же чисел в цитате: «475 тысяч» подтверждает «475 000», «пятнадцати» — «15»."""
    expanded = [f"{round(float(n.replace(',', '.')) * (1000 if unit.lower() == 'тыс' else 1_000_000)):,}".replace(",", " ") for n, unit in THOUSANDS_RE.findall(text)]
    expanded += [str(NUMBER_WORDS[w.lower()]) for w in NUMBER_WORDS_RE.findall(text)]
    return text + "\n" + "; ".join(expanded)


LIST_MARKER_RE = re.compile(r"(?m)^\s*\d{1,2}[.)]\s")
ACT_NUMBER_RE = re.compile(r"(?:№\s*)?\b\d{1,5}-(?:ФЗ|П|У|ОД)\b", re.I)


def without_clause_numbers(text):
    """Номера пунктов и статей («п. 8.1.7», «ст. 11.1»), номера актов («40-ФЗ», «837-П») и пунктов списка («1. …») — ссылки и разметка, а не факты."""
    return CLAUSE_NUMBER_RE.sub(" ", ACT_NUMBER_RE.sub(" ", LIST_MARKER_RE.sub(" ", text)))


def check_corpus_answer(answer, store, context_text, allow_uncited=False, programs=(), identified=True):
    """Цитаты есть в указанных пунктах, ссылки существуют, каждое число ответа есть в проверенных цитатах,
    «зависит» объяснено недостающим фактом, и у каждой найденной части есть ссылка на документ
    (без ссылки — только если ответ взят из данных клиента или материалов о ВСК: allow_uncited).
    Если программа клиента известна (programs), «зависит» отправляется на перепроверку: состав рисков программы — не недостающий факт.
    Ответ не просит у клиента личные данные и номер договора; без идентифицированного клиента (identified=False) не говорит «по вашему договору»."""
    citations = answer.citations()
    unknown = [c.ref for c in citations if store.clause_text(c.ref) is None]
    unverified = [c.model_dump() for c in citations if c.ref not in unknown and not quote_ok(store, c)]
    verified = "\n".join(c.quote for c in citations if quote_ok(store, c))
    allowed = extract_numbers(with_number_forms("\n".join([verified, context_text, SUPPORT_CONTACT])))
    ungrounded = sorted(n for n in extract_numbers(without_clause_numbers(answer.factual_text())) if n not in allowed)
    unjustified = [p.question for p in answer.parts if p.verdict == "depends" and not p.missing_facts]
    uncited = [] if allow_uncited else [p.question for p in answer.parts if p.found and not p.citations]
    depends_known = [p.question for p in answer.parts if p.verdict == "depends" and p.missing_facts] if programs else []
    text = answer_text(answer)
    asks = [m.group(0).strip() for m in ASKS_PERSONAL_DATA_RE.finditer(text)]
    claims = [] if identified else [m.group(0) for m in OWN_CONTRACT_CLAIM_RE.finditer(text)]
    return {"ungrounded_numbers": ungrounded, "unverified_quotes": unverified, "unknown_refs": unknown,
            "unjustified_depends": unjustified, "uncited_parts": uncited, "depends_with_known_program": depends_known,
            "asks_personal_data": asks, "unverified_contract_claims": claims}


def answer_text(answer):
    return "\n".join([answer.message, *[p.insurer_action for p in answer.parts], *[p.summary for p in answer.parts], *[c for p in answer.parts for c in p.conditions]])


def without_personal_data_requests(text):
    return ASKS_PERSONAL_DATA_RE.sub("", text).strip()


def enforce_client_policy(answer, notices, force_handoff):
    """Правила о данных клиента, которые держит код, а не модель: просьбы прислать личные данные или номер договора вырезаются,
    уведомления об изменении договора, чужих данных и неидентифицированном клиенте добавляются, перевод на оператора включается."""
    parts = [p.model_copy(update={
        "summary": without_personal_data_requests(p.summary),
        "conditions": [c for c in (without_personal_data_requests(c) for c in p.conditions) if c],
    }) for p in answer.parts]
    removed = answer_text(answer) != answer_text(answer.model_copy(update={"parts": parts, "message": without_personal_data_requests(answer.message)}))
    message = " ".join([*notices, without_personal_data_requests(answer.message)]).strip()
    return answer.model_copy(update={"parts": parts, "message": message, "handoff": answer.handoff or force_handoff or removed})


def client_notices(request_types, identified):
    """Что код говорит клиенту сам по типу запроса и нужен ли перевод на оператора."""
    notices, handoff = [], False
    if "contract_change" in request_types:
        notices.append(CHANGE_NOTICE)
        handoff = True
    if "other_person_data" in request_types:
        notices.append(OTHER_PERSON_NOTICE)
        handoff = True
    if "own_contract_data" in request_types and not identified:
        notices.append(NOT_IDENTIFIED_NOTICE)
        handoff = True
    return notices, handoff


def enforce_grounding(answer, store, allow_uncited):
    """Последний рубеж: клиент не видит ссылок, которых нет в корпусе, и цитат, которых нет в пункте;
    часть без единой проверенной ссылки на документ заменяется на «ответа нет» и перевод на оператора."""
    parts = []
    for part in answer.parts:
        valid = [c for c in part.citations if store.clause_text(c.ref) is not None and quote_ok(store, c)]
        part = part.model_copy(update={"citations": valid})
        if part.found and not part.citations and not allow_uncited:
            part = part.model_copy(update={"found": False, "verdict": "info", "insurer_action": "", "summary": NOT_IN_DOCS, "conditions": [], "applicable": []})
        parts.append(part)
    handoff = answer.handoff or any(not p.found for p in parts)
    return answer.model_copy(update={"parts": parts, "handoff": handoff})


def guard_passed(report):
    return not any(report.values())


def record_trail(stats, store, action, result):
    """След поиска для метрик: какие пункты агент открыл целиком (read, program) и какие видел в выдаче."""
    if isinstance(action, Client):
        stats["client_called"] = True
    elif isinstance(action, AboutVsk):
        stats["about_called"] = True
        stats["opened"] += ABOUT_VSK_REFS
    elif isinstance(action, ReadClause):
        stats["opened"].append(store.resolve(action.ref) or action.ref.strip())
    elif isinstance(action, Program):
        stats["opened"].append(result.split(":", 1)[0].removeprefix("КИД ").strip() + "#*")
    elif action.tool in HIT_TOOLS:
        stats["hits"] += [f"{d}#{c}" for d, c in REF_RE.findall(result)]


def known_context(request, stats, store=None):
    """Текст, числа из которого ответ может использовать без цитаты: вопрос и профиль; запись клиента, если агент вызвал client;
    материалы о ВСК, если вызвал about_vsk."""
    text = request.context_text()
    if stats.get("client_called"):
        text += "\n" + render_client(request.client)
    if stats.get("about_called") and store is not None:
        text += "\n" + store.about_vsk()
    return text


def known_programs(request, stats):
    """Программа КАСКО клиента известна: она есть в его договоре (тул client) или агент открывал КИД ровно одной программы."""
    if stats.get("client_called") and request.client:
        programs = [p["program"] for p in request.client["policies"] if p.get("program")]
        if programs:
            return programs
    kids = {ref.split("#")[0] for ref in stats.get("opened", []) if ref.startswith("kid/")}
    return sorted(kids) if len(kids) == 1 else []


def may_skip_citations(stats):
    return bool(stats.get("client_called") or stats.get("about_called"))


def merge_answer(decision, text):
    """Решение (вердикт, ссылки, действие ВСК) и текст для клиента собираются в один ответ; текст не может поменять решение."""
    parts = []
    for i, part in enumerate(decision.parts):
        written = text.parts[i] if i < len(text.parts) else None
        parts.append(CorpusPart(
            **part.model_dump(exclude={"citations"}), citations=part.citations,
            summary=written.summary if written else part.insurer_action or "; ".join(part.applicable),
            conditions=written.conditions if written else [],
        ))
    return CorpusAnswer(kind="insurance", message=text.message, parts=parts, handoff=decision.handoff)


class CorpusAgentStrategy:
    """Рина, эксперт ВСК: исследователь по корпусу (SGR-шаги с search/grep/outline/read/related/program/topic/client/about_vsk),
    затем составитель ответа только по найденному, проверка цитат, чисел и ссылок (один повтор) и последний рубеж:
    часть без ссылки на документ заменяется на «ответа нет» с переводом на оператора."""

    name = "corpus_agent"

    def __init__(self, llm, store, max_steps=None):
        self.llm = llm
        self.store = store
        self.max_steps = max_steps or int(os.environ.get("AGENT_MAX_STEPS", DEFAULT_MAX_STEPS))
        self.concepts = ConceptIndex(store)
        self.catalog = store.catalog_text() + "\n\nТемы для topic: " + self.concepts.titles()
        settings = getattr(llm, "settings", None)
        self.small = getattr(settings, "agent_mode", "full") == "small"

    def answer(self, request, trace):
        request_types = set(self.classify(request, trace))
        identified = request.client is not None
        if request_types and request_types <= {"contract_change", "other_person_data"}:
            notices, _ = client_notices(request_types, identified)
            reply = CorpusAnswer(kind="insurance", message=" ".join(notices), parts=[], handoff=True)
            stats = {"steps": 0, "tools": [], "opened": [], "request_types": sorted(request_types), "client_called": False}
            return AskResult(answer=reply, evidence=[], guard=check_corpus_answer(reply, self.store, request.context_text()), stats=stats)
        finish, stats = self.research(request, trace)
        stats["request_types"] = sorted(request_types)
        notices, force_handoff = client_notices(request_types, identified)
        if identified and "own_contract_data" in request_types and not stats["client_called"]:
            stats["client_called"] = stats["client_auto"] = True
        stats["forced"] = self.forced_refs(request, stats) if self.small and finish.kind == "answer" else []
        stats["opened"] += stats["forced"]
        context = known_context(request, stats, self.store)
        allow_uncited = may_skip_citations(stats)
        if finish.kind == "off_topic" and not notices:
            reply = CorpusAnswer(kind="off_topic", message=OFF_TOPIC_REPLY, parts=[], handoff=False)
            return AskResult(answer=reply, evidence=[], guard=check_corpus_answer(reply, self.store, context), stats=stats)
        if finish.kind != "answer":
            message = finish.message if finish.kind == "clarify" and not notices else ""
            kind = "clarify" if message else "insurance"
            reply = enforce_client_policy(CorpusAnswer(kind=kind, message=message, parts=[], handoff=False), notices, force_handoff)
            if kind == "clarify" and reply.handoff:
                reply = reply.model_copy(update={"kind": "insurance"})
            return AskResult(answer=reply, evidence=[], guard=check_corpus_answer(reply, self.store, context), stats=stats)
        programs = known_programs(request, stats)
        answer = self.compose(request, finish, stats, trace, feedback=None)
        guard = check_corpus_answer(answer, self.store, context, allow_uncited, programs, identified)
        if not guard_passed(guard):
            trace.note("guard.failed", **guard)
            stats["guard_repairs"] = 1
            answer = self.compose(request, finish, stats, trace, feedback=guard, programs=programs)
            guard = check_corpus_answer(answer, self.store, context, allow_uncited, programs, identified)
        stats["citations_dropped"] = len(answer.citations())
        answer = enforce_grounding(answer, self.store, allow_uncited)
        stats["citations_dropped"] -= len(answer.citations())
        answer = enforce_client_policy(answer, notices, force_handoff)
        sources = {c.ref: source for c in answer.citations() if (source := self.store.source(c.ref))}
        return AskResult(answer=answer, evidence=finish.evidence, guard=guard, stats=stats, sources=sources)

    def classify(self, request, trace):
        """Отдельный короткий вызов: что просит клиент. По этому код решает про пояснения и перевод на оператора."""
        messages = [{"role": "user", "content": request.question}]
        return self.llm.complete("classify", CORPUS_CLASSIFIER, messages, RequestClassification, trace).request_types

    def research(self, request, trace):
        system = CORPUS_RESEARCHER.format(catalog=self.catalog)
        hints = self.concepts.hints(request.question)
        messages = [{"role": "user", "content": request.context_text() + (f"\n\n{hints}" if hints else "")}]
        stats = {"steps": 0, "tool_errors": 0, "repeated_calls": 0, "hit_step_limit": False, "stopped_on_repeats": False, "tools": [],
                 "hits": [], "opened": [], "client_called": False, "about_called": False, "nudged": False}
        calls = set()
        for step in range(self.max_steps):
            decision = self.llm.complete(f"research.step{step}", system, messages, AgentStep, trace)
            action = decision.action
            read_something = stats["opened"] or stats["client_called"] or stats["about_called"]
            if isinstance(action, Finish) and action.kind == "answer" and not read_something and not stats["nudged"]:
                stats["nudged"] = True
                messages += [{"role": "assistant", "content": decision.model_dump_json()}, {"role": "user", "content": CORPUS_READ_FIRST}]
                continue
            if isinstance(action, Finish):
                return action, stats
            stats["steps"] += 1
            stats["tools"].append(action.tool)
            signature = action.model_dump_json()
            if signature in calls:
                stats["repeated_calls"] += 1
                if stats["repeated_calls"] >= MAX_REPEATED_CALLS:
                    stats["stopped_on_repeats"] = True
                    messages.append({"role": "assistant", "content": decision.model_dump_json()})
                    break
                result, ok = CORPUS_REPEATED_CALL, True
            else:
                calls.add(signature)
                try:
                    result, ok = execute(self.store, self.concepts, action, request), True
                    record_trail(stats, self.store, action, result)
                except ToolError as error:
                    result, ok = f"Ошибка: {error}", False
                    stats["tool_errors"] += 1
            trace.tool_call(f"research.step{step}", action.model_dump(), result, ok)
            messages += [
                {"role": "assistant", "content": decision.model_dump_json()},
                {"role": "user", "content": f"Результат {action.tool}:\n{result}"},
            ]
        else:
            stats["hit_step_limit"] = True
        messages.append({"role": "user", "content": CORPUS_FORCE_FINISH})
        return self.llm.complete("research.final", system, messages, Finish, trace), stats

    def compose(self, request, finish, stats, trace, feedback, programs=()):
        sources = self.sources(finish.evidence)
        sources.update({ref: self.store.clause_text(ref)[:FORCED_SOURCE_CHARS] for ref in stats.get("forced", []) if ref not in sources})
        findings = {"notes": finish.message, "evidence": [c.model_dump() for c in finish.evidence], "sources": sources,
                    "values": {ref: self.store.values(ref) for ref in sources if self.store.values(ref)}}
        if stats["client_called"]:
            findings["client"] = render_client(request.client)
        if stats["about_called"]:
            findings["about_vsk"] = self.store.about_vsk()
        feedback_messages = []
        if feedback:
            feedback_messages.append({"role": "user", "content": CORPUS_GUARD_FEEDBACK.format(
                numbers=feedback["ungrounded_numbers"], quotes=feedback["unverified_quotes"], refs=feedback["unknown_refs"],
                depends=feedback["unjustified_depends"], uncited=feedback["uncited_parts"],
                asks=feedback["asks_personal_data"], claims=feedback["unverified_contract_claims"],
            )})
            if feedback["depends_with_known_program"]:
                feedback_messages.append({"role": "user", "content": CORPUS_KNOWN_PROGRAM_FEEDBACK.format(
                    programs=", ".join(programs), questions=feedback["depends_with_known_program"])})
        suffix = ".repair" if feedback else ""
        messages = [{"role": "user", "content": request.context_text()}, *feedback_messages]
        if not self.small:
            system = CORPUS_COMPOSER.format(findings=json.dumps(findings, ensure_ascii=False, indent=1))
            return self.llm.complete("compose" + suffix, system, messages, CorpusAnswer, trace)
        system = CORPUS_DECIDER.format(findings=json.dumps(findings, ensure_ascii=False, indent=1))
        decision = self.llm.complete("decide" + suffix, system, messages, Decision, trace)
        writer_input = {"decision": decision.model_dump(), "values": findings["values"]}
        if "client" in findings:
            writer_input["client"] = findings["client"]
        system = CORPUS_WRITER.format(decision=json.dumps(writer_input, ensure_ascii=False, indent=1))
        text = self.llm.complete("write" + suffix, system, [{"role": "user", "content": request.context_text()}], AnswerText, trace)
        return merge_answer(decision, text)

    def forced_refs(self, request, stats):
        """Режим для небольших моделей: пункты, которые код кладёт составителю сам, не полагаясь на поиск модели, —
        разделы I и II КИД программы клиента (из вопроса или договора) и исключения по двум главным темам вопроса.
        Данные клиента, если он идентифицирован, тоже подаются всегда."""
        if request.client and not stats["client_called"]:
            stats["client_called"] = True
            stats["client_auto"] = True
        names = [request.question]
        if request.client:
            names += [p["program"] for p in request.client["policies"] if p.get("program")]
        refs = []
        for name in names:
            for kid in self.store.programs_in(name):
                refs += [f"{kid}#{section}" for section in KID_SECTIONS if f"{kid}#{section}" in self.store.by_key]
        for concept in self.concepts.match(request.question, limit=FORCED_CONCEPTS):
            for role, role_refs in concept["refs"].items():
                if any(word in role for word in FORCED_ROLES):
                    refs += [ref for ref in role_refs if ref in self.store.by_key]
        return list(dict.fromkeys(refs))[:MAX_FORCED_REFS]

    def sources(self, evidence):
        """Полные тексты пунктов из цитат исследователя: по ним составитель видит оговорки, пороги и сроки, которых нет в коротких цитатах."""
        texts, total = {}, 0
        for citation in evidence:
            ref = self.store.resolve(citation.ref)
            if ref is None or ref in texts:
                continue
            text = self.store.clause_text(ref)[:SOURCE_CHARS]
            if total + len(text) > SOURCES_TOTAL_CHARS:
                break
            texts[ref] = text
            total += len(text)
        return texts
