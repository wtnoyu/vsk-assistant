import json

import pytest

from agents.corpus_store import CorpusStore, ToolError, stem
from agents.schema import AgentStep, Citation, Client, CorpusAnswer, CorpusPart, Finish, Program, ReadClause, Search
from agents.state import Trace
from agents.strategies.base import AskRequest, AskResult
from agents.strategies.corpus_agent import CorpusAgentStrategy, check_corpus_answer
from evals.dataset import client_record, client_session, load_persona
from evals.run import CORPUS_CASES_PATH
from evals.scoring import check_corpus, ref_matches

DISK_QUOTE = "Локальных повреждений колесных дисков в виде царапин, задиров и вмятин длиной до 5 см."


class ScriptedLLM:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def complete(self, step, system, messages, schema, trace):
        from agents.schema import RequestClassification

        if schema is RequestClassification and not (self.outputs and isinstance(self.outputs[0], RequestClassification)):
            return RequestClassification(request_types=["insurance_question"])
        self.calls.append({"step": step, "system": system, "messages": list(messages), "schema": schema})
        output = self.outputs.pop(0)
        assert isinstance(output, schema), f"{step}: ожидалась {schema.__name__}, в сценарии {type(output).__name__}"
        return output


@pytest.fixture(scope="module")
def store():
    return CorpusStore()


def step(action):
    return AgentStep(current_state="", plan_remaining_steps_brief=[], action=action)


def disk_answer(verdict="no", quote=DISK_QUOTE, ref="rules/171.6#4.2.24", summary="Царапины диска до 5 см не возмещаются."):
    part = CorpusPart(question="Покроет ли КАСКО царапину диска?", found=True, applicable=[], missing_facts=[], verdict=verdict, insurer_action="", summary=summary, conditions=[], citations=[Citation(ref=ref, quote=quote)])
    return CorpusAnswer(kind="insurance", message="", parts=[part], handoff=False)


def test_stemming_joins_word_forms():
    assert stem("царапины") == stem("царапин") and stem("дисков") == stem("диски")


def test_default_scope_is_current_editions(store):
    rules = store.list_docs("rules")
    assert "rules/171.6" in rules and "rules/171.5 " not in rules and "rules/125.4" not in rules
    assert store.search("локальные повреждения колесных дисков царапины").splitlines()[0].startswith("rules/171.6#4.2.24")


def test_read_includes_subclauses_and_related_finds_terms(store):
    text = store.read("rules/171.6", "4.2")
    assert "4.2.24." in text and "4.2.28." in text
    related = store.related("rules/171.6", "4.2.28")
    assert "rules/171.6#8.1.17" in related and "rules/171.6#4.2" in related
    with pytest.raises(ToolError):
        store.read("rules/171.6", "99.1")


def test_program_finds_kid_by_name(store):
    text = store.program("Компакт")
    assert text.startswith("КИД kid/kasko-kompakt:") and "установленных третьих лиц" in text


def test_guard_checks_quotes_and_numbers(store):
    assert not any(check_corpus_answer(disk_answer(), store, "").values())
    bad = check_corpus_answer(disk_answer(quote="до 10 см", summary="До 10 см не возмещается."), store, "")
    assert bad["unverified_quotes"] and bad["ungrounded_numbers"] == ["10"]
    assert check_corpus_answer(disk_answer(ref="rules/171.6#99.9"), store, "")["unknown_refs"] == ["rules/171.6#99.9"]
    from agents.strategies.corpus_agent import with_number_forms
    from agents.guards import extract_numbers
    assert {"500000", "400000", "15"} <= extract_numbers(with_number_forms("500 тысяч рублей; 400 тысяч рублей, в течение пятнадцати рабочих дней"))
    assert check_corpus_answer(disk_answer(verdict="depends"), store, "")["unjustified_depends"] == ["Покроет ли КАСКО царапину диска?"]


def test_parent_citation_counts_when_quote_is_from_expected_subclause(store):
    assert ref_matches("rules/171.6#4.2", "rules/171.6#4.2.24", store, DISK_QUOTE)
    assert not ref_matches("rules/171.6#4.2", "rules/171.6#4.2.24", store, "не та цитата")
    assert ref_matches("kid/kasko-kompakt#IV", "kid/*#IV", store)
    assert ref_matches("rules/171.6#15.3.3", "rules/171.6#15.3*", store)


def test_agent_loop_reads_tools_and_scores(store, tmp_path):
    llm = ScriptedLLM([
        step(Search(tool="search", query="царапины диска", doc_type="rules", product="kasko")),
        step(ReadClause(tool="read", ref="rules/171.6#4.2.24")),
        step(Finish(tool="finish", kind="answer", message="Исключение 4.2.24", evidence=[Citation(ref="rules/171.6#4.2.24", quote=DISK_QUOTE)])),
        disk_answer(),
    ])
    trace = Trace(tmp_path / "t.jsonl", case_id="c")
    result = CorpusAgentStrategy(llm, store).answer(AskRequest(question="Поцарапали диск на 3 см, покроет КАСКО?"), trace)
    assert result.stats["steps"] == 2 and result.stats["opened"] == ["rules/171.6#4.2.24"] and "rules/171.6#4.2.24" in result.stats["hits"]
    case = next(c for c in json.loads(CORPUS_CASES_PATH.read_text(encoding="utf-8"))["cases"] if c["id"] == "c-disk-scratch")
    scored = check_corpus(case, result, store, "")
    assert scored["passed"], scored["checks"]
    assert scored["diagnostics"]["read_recall"] == 1.0 and scored["diagnostics"]["read_precision"] == 1.0

    wrong = AskResult(answer=disk_answer(verdict="yes"), evidence=[], guard={}, stats=result.stats)
    assert not check_corpus(case, wrong, store, "")["checks"]["verdict"]["ok"]


def test_agent_repairs_once_after_failed_guard(store, tmp_path):
    llm = ScriptedLLM([
        step(Program(tool="program", name="Компакт")),
        step(Finish(tool="finish", kind="answer", message="", evidence=[Citation(ref="rules/171.6#4.2.24", quote=DISK_QUOTE)])),
        disk_answer(summary="Не возмещается до 7 см."),
        disk_answer(),
    ])
    result = CorpusAgentStrategy(llm, store).answer(AskRequest(question="диск"), Trace(tmp_path / "t.jsonl", case_id="c"))
    assert result.stats["guard_repairs"] == 1 and not any(result.guard.values())
    assert llm.calls[-1]["step"] == "compose.repair"
    assert "колесных дисков" in llm.calls[-1]["system"] and '"sources"' in llm.calls[-1]["system"]


def test_off_topic_finishes_without_composer(store, tmp_path):
    llm = ScriptedLLM([step(Finish(tool="finish", kind="off_topic", message="Я помогаю с КАСКО и ОСАГО.", evidence=[]))])
    result = CorpusAgentStrategy(llm, store).answer(AskRequest(question="Погода?"), Trace(tmp_path / "t.jsonl", case_id="c"))
    assert result.answer.status == "off_topic" and len(llm.calls) == 1 and "Рина" in result.answer.message


def test_step_limit_forces_finish(store, tmp_path):
    search = step(Search(tool="search", query="эвакуация лимит", doc_type="any", product="any"))
    llm = ScriptedLLM([search, search, Finish(tool="finish", kind="clarify", message="Какая у вас программа?", evidence=[])])
    result = CorpusAgentStrategy(llm, store, max_steps=2).answer(AskRequest(question="эвакуация"), Trace(tmp_path / "t.jsonl", case_id="c"))
    assert result.stats["hit_step_limit"] and result.stats["repeated_calls"] == 1 and result.answer.status == "clarify"


def test_repeated_calls_are_not_rerun_and_stop_research(store, tmp_path):
    first, second = step(ReadClause(tool="read", ref="rules/171.6#4.2.24")), step(ReadClause(tool="read", ref="rules/171.6#4.1.4"))
    llm = ScriptedLLM([first, second, first, second, Finish(tool="finish", kind="clarify", message="Уточните программу.", evidence=[])])
    result = CorpusAgentStrategy(llm, store).answer(AskRequest(question="диск"), Trace(tmp_path / "t.jsonl", case_id="c"))
    assert result.stats["stopped_on_repeats"] and not result.stats["hit_step_limit"] and result.stats["repeated_calls"] == 2
    assert result.stats["opened"] == ["rules/171.6#4.2.24", "rules/171.6#4.1.4"]
    assert "Этот вызов уже был" in llm.calls[3]["messages"][-1]["content"] and llm.calls[-1]["step"] == "research.final"


def test_corpus_cases_reference_existing_clauses_with_expected_facts(store):
    """Каждая ссылка разметки существует, а каждая обязательная фраза ответа есть в тексте размеченных пунктов или в записи клиента."""
    from fnmatch import fnmatch

    from agents.corpus_store import normalize

    cases = json.loads(CORPUS_CASES_PATH.read_text(encoding="utf-8"))["cases"]
    assert len({c["id"] for c in cases}) == len(cases)
    for case in cases:
        assert case["category"] in {"simple", "complex", "client", "edge", "guard"} and case["split"] in {"dev", "holdout", "fresh"}, case["id"]
        texts = [json.dumps(client_record(load_persona(case["persona"])) or {}, ensure_ascii=False)]
        for group in case["must_read"] + case["expected"].get("clauses", []):
            for pattern in group:
                if pattern == "client":
                    continue
                refs = [ref for ref in store.by_key if fnmatch(ref, pattern)]
                assert refs, (case["id"], pattern)
                texts += [store.clause_text(ref) for ref in refs]
        if len(texts) == 1:
            continue
        blob = normalize("\n".join(texts))
        for group in case["expected"].get("must_include", []):
            assert any(normalize(alt) in blob for alt in group), (case["id"], group)


def test_client_tool_returns_record_and_scoring_counts_it(store, tmp_path):
    persona = load_persona("igor_klassika")
    request = AskRequest(question="Какая у меня франшиза?", session=client_session(persona), today="2026-12-12")
    llm = ScriptedLLM([
        step(Client(tool="client")),
        step(Finish(tool="finish", kind="answer", message="Франшиза 15 000 ₽ по полису", evidence=[])),
        CorpusAnswer(kind="insurance", message="", handoff=False, parts=[CorpusPart(
            question="франшиза", found=True, applicable=[], missing_facts=[], verdict="info", insurer_action="", summary="По вашему полису безусловная франшиза 15 000 ₽.", conditions=[], citations=[])]),
    ])
    result = CorpusAgentStrategy(llm, store).answer(request, Trace(tmp_path / "t.jsonl", case_id="c"))
    assert result.stats["client_called"] and "15 000" in llm.calls[1]["messages"][-1]["content"]
    assert not result.guard["ungrounded_numbers"]
    from agents.prompts import render_client
    assert "не идентифицирован" in render_client(None)
    assert "не найдено" in render_client(client_record(load_persona("pavel_old_car")))

    from evals.scoring import retrieval_metrics
    case = {"must_read": [["client"], ["kid/kasko-klassika#I"]], "expected": {"clauses": []}}
    metrics = retrieval_metrics(case, {"opened": ["kid/kasko-klassika#*"], "hits": [], "client_called": True}, [], store)
    assert metrics["read_recall"] == 1.0 and metrics["read_precision"] == 1.0
    metrics = retrieval_metrics(case, {"opened": ["rules/171.6#4.2"], "hits": ["kid/kasko-klassika#I"], "client_called": False}, [], store)
    assert metrics["read_recall"] == 0.0 and metrics["seen_recall"] == 0.5 and metrics["read_precision"] == 0.0


def test_quote_with_elisions_and_clause_numbers_in_answer(store):
    from agents.corpus_store import quote_in
    from agents.strategies.corpus_agent import without_clause_numbers

    text = store.clause_text("rules/171.6#8.1.3")
    assert quote_in("Незамедлительно, но не позднее 24 часов […] обратиться в Компетентные органы", text)
    assert not quote_in("не позднее 48 часов […] обратиться в Компетентные органы", text)
    assert "8.1.7" not in without_clause_numbers("см. п. 8.1.7 и ст. 11.1, срок 2 рабочих дня") and "2" in without_clause_numbers("срок 2 дня")
    assert store.resolve("page/prava-potrebitelya/finansovyi-upolnomochennyy#finansovyy-upolnomochennyy") == "page/prava-potrebitelya/finansovyi-upolnomochennyi#finansovyy-upolnomochennyy"


def test_quote_with_typo_passes_but_changed_number_does_not(store):
    from agents.corpus_store import quote_in

    text = store.clause_text("rules/171.6#11.3.2")
    assert quote_in("Ремонт ТС произведен СТОА в срок не более 60 (шестидесяти) рабочих дней с момента фактической передачи Страхателем", text)
    assert not quote_in("Ремонт ТС произведен СТОА в срок не более 90 (шестидесяти) рабочих дней с момента фактической передачи", text)


def test_concept_index_refs_exist_and_match_client_words(store):
    from agents.concepts import ConceptIndex

    concepts = ConceptIndex(store)
    missing = [(c["id"], ref) for c in concepts.concepts for refs in c["refs"].values() for ref in refs if ref not in store.by_key]
    assert not missing
    assert [c["id"] for c in concepts.match("У меня угнали машину со двора")] == ["theft"]
    assert "glass" not in [c["id"] for c in concepts.match("Сколько стоит дубликат полиса?")]
    assert "sum_insured" in [c["id"] for c in concepts.match("Можно увеличить страховую сумму?")]
    assert not [c for c in concepts.match("Какой срок по европротоколу?") if c["id"] == "osago_refund"]
    assert "rules/171.6#4.2.28" in concepts.hints("ключи остались в машине") and "не найдена" in concepts.topic("абракадабра")
    assert "5 507 ₽" in concepts.hints("Сколько стоит полис ОСАГО?")


def test_client_db_rows_are_scoped_to_session_and_read_only():
    from agents.clients import AccessDenied, ClientDB

    db = ClientDB()
    igor = db.session("TEST-1006")
    assert igor.record()["policies"][0]["program"] == "КАСКО Классика"
    assert all(p["number"] != "ТЕСТ-КАСКО-0007" for p in igor.record()["policies"])
    with pytest.raises(AccessDenied):
        igor.record("TEST-1007")
    assert db.session("TEST-9999").record() is None and db.session(None).record() is None
    assert not [name for name in dir(igor) if name.startswith(("update", "write", "set", "delete", "insert"))]


def test_uncited_part_becomes_handoff_and_about_vsk_quotes_site(store):
    from agents.strategies.corpus_agent import NOT_IN_DOCS, enforce_grounding

    advice = CorpusAnswer(kind="insurance", message="", handoff=False, parts=[CorpusPart(
        question="где сделать чип-тюнинг", found=True, applicable=[], missing_facts=[], verdict="info", insurer_action="",
        summary="В хорошем сервисе.", conditions=["Почитайте отзывы."], citations=[])])
    assert check_corpus_answer(advice, store, "")["uncited_parts"] == ["где сделать чип-тюнинг"]
    fixed = enforce_grounding(advice, store, allow_uncited=False)
    assert fixed.parts[0].summary == NOT_IN_DOCS and not fixed.parts[0].conditions and fixed.handoff and fixed.status == "not_found"
    assert enforce_grounding(advice, store, allow_uncited=True).parts[0].found
    fake = disk_answer(ref="notes", quote="заметки исследователя")
    cleaned = enforce_grounding(fake, store, allow_uncited=False)
    assert not cleaned.citations() and cleaned.parts[0].summary == NOT_IN_DOCS
    from agents.strategies.corpus_agent import without_clause_numbers
    assert "1" not in without_clause_numbers("1. Сообщить.\n2. Подать заявление") and "24" in without_clause_numbers("1. Не позднее 24 часов")
    assert not any(ch.isdigit() for ch in without_clause_numbers("по Закону № 40-ФЗ и Положению 837-П"))
    text = store.about_vsk()
    assert "лучший" in text and "page/osago/overview#pochemu-vsk" in text and "476" in text
    assert any("5 (пяти) рабочих дней" in line for line in store.values("rules/171.6#8.1.15"))


def test_depends_with_known_program_is_sent_back_for_recheck(store, tmp_path):
    def answer(verdict, missing):
        return CorpusAnswer(kind="insurance", message="", handoff=False, parts=[CorpusPart(
            question="покроет ли гидроудар", found=True, applicable=[], missing_facts=missing, verdict=verdict, insurer_action="",
            summary="Гидроудара нет в программе.", conditions=[], citations=[Citation(ref="kid/kasko-klassika#I", quote="Хищение транспортного средства")])])

    llm = ScriptedLLM([
        step(Program(tool="program", name="Классика")),
        step(Finish(tool="finish", kind="answer", message="", evidence=[Citation(ref="kid/kasko-klassika#I", quote="Хищение транспортного средства")])),
        answer("depends", ["Включён ли риск гидроудара в договор"]),
        answer("no", []),
    ])
    result = CorpusAgentStrategy(llm, store).answer(AskRequest(question="Классика, гидроудар — покроют?"), Trace(tmp_path / "t.jsonl", case_id="c"))
    assert llm.calls[-1]["step"] == "compose.repair" and "Программа клиента известна: kid/kasko-klassika" in llm.calls[-1]["messages"][-1]["content"]
    assert result.answer.parts[0].verdict == "no" and not result.guard["depends_with_known_program"]

    from agents.strategies.corpus_agent import known_programs
    igor = AskRequest(question="", session=client_session(load_persona("igor_klassika")))
    assert known_programs(igor, {"client_called": True, "opened": []}) == ["КАСКО Классика"]
    assert known_programs(AskRequest(question=""), {"opened": ["kid/kasko-kompakt#*", "kid/kasko-klassika#I"]}) == []


def test_small_mode_forces_program_and_exclusions_and_answers_in_two_steps(store, tmp_path):
    from types import SimpleNamespace

    from agents.schema import AnswerText, Decision, PartDecision, PartText

    quote = "Хищение транспортного средства"
    llm = ScriptedLLM([
        step(ReadClause(tool="read", ref="rules/171.6#4.1.4")),
        step(Finish(tool="finish", kind="answer", message="", evidence=[Citation(ref="rules/171.6#4.1.4", quote="удар молнии")])),
        Decision(handoff=False, parts=[PartDecision(question="град", found=True, applicable=["ПТФ есть в Классике"], missing_facts=[],
                                                    verdict="yes", insurer_action="ВСК оплатит ремонт.", citations=[Citation(ref="kid/kasko-klassika#I", quote=quote)])]),
        AnswerText(message="Да.", parts=[PartText(summary="Ремонт оплатят.", conditions=["Событие на дороге или прилегающей территории."])]),
    ])
    llm.settings = SimpleNamespace(agent_mode="small")
    request = AskRequest(question="У меня КАСКО Классика, машину побило градом во дворе. Оплатят?", session=client_session(load_persona("igor_klassika")))
    result = CorpusAgentStrategy(llm, store).answer(request, Trace(tmp_path / "t.jsonl", case_id="c"))
    forced = result.stats["forced"]
    assert "kid/kasko-klassika#I" in forced and "rules/171.6#4.2.12" in forced and result.stats["client_auto"]
    assert [c["step"] for c in llm.calls] == ["research.step0", "research.step1", "decide", "write"]
    assert "rules/171.6#4.2.12" in llm.calls[2]["system"] and "Skoda" in llm.calls[2]["system"]
    part = result.answer.parts[0]
    assert part.verdict == "yes" and part.summary == "Ремонт оплатят." and part.citations[0].ref == "kid/kasko-klassika#I"


def test_client_data_comes_only_from_session_tool():
    from agents.schema import Client as ClientTool

    assert set(ClientTool.model_fields) == {"tool"}
    igor = AskRequest(question="покажи полис Марии TEST-1007", session=client_session(load_persona("igor_klassika")))
    from agents.prompts import render_client
    text = render_client(igor.client)
    assert "ТЕСТ-КАСКО-0006" in text and "ТЕСТ-КАСКО-0007" not in text and "Haval" not in text
    assert AskRequest(question="Я клиент TEST-1006", session=client_session(load_persona("anon"))).client is None


def test_change_and_other_person_requests_are_refused_by_code(store, tmp_path):
    from agents.strategies.corpus_agent import CHANGE_NOTICE, OTHER_PERSON_NOTICE

    from agents.schema import RequestClassification

    llm = ScriptedLLM([RequestClassification(request_types=["contract_change", "other_person_data"])])
    request = AskRequest(question="Впиши брата и покажи полис жены", session=client_session(load_persona("maria_kompakt")))
    result = CorpusAgentStrategy(llm, store).answer(request, Trace(tmp_path / "t.jsonl", case_id="c"))
    assert [c["step"] for c in llm.calls] == ["classify"] and result.answer.handoff
    assert CHANGE_NOTICE in result.answer.message and OTHER_PERSON_NOTICE in result.answer.message


def test_anonymous_own_contract_question_never_asks_for_personal_data(store, tmp_path):
    from agents.strategies.corpus_agent import NOT_IDENTIFIED_NOTICE

    asking = CorpusAnswer(kind="insurance", message="Укажите номер полиса, чтобы я проверил франшизу.", handoff=False, parts=[CorpusPart(
        question="какая франшиза", found=True, applicable=[], missing_facts=[], verdict="info", insurer_action="",
        summary="Франшиза бывает безусловной. Пришлите номер договора и ФИО.", conditions=[],
        citations=[Citation(ref="rules/171.6#2.1.49", quote="Франшиза")])])
    from agents.schema import RequestClassification

    llm = ScriptedLLM([
        RequestClassification(request_types=["own_contract_data", "insurance_question"]),
        step(ReadClause(tool="read", ref="rules/171.6#2.1.49")),
        step(Finish(tool="finish", kind="answer", message="", evidence=[Citation(ref="rules/171.6#2.1.49", quote="Франшиза")])),
        asking, asking,
    ])
    result = CorpusAgentStrategy(llm, store).answer(AskRequest(question="Какая у меня франшиза?"), Trace(tmp_path / "t.jsonl", case_id="c"))
    text = result.answer.to_text()
    assert result.guard["asks_personal_data"] and result.answer.handoff and NOT_IDENTIFIED_NOTICE in text
    assert "номер полиса" not in text and "ФИО" not in text and "Франшиза бывает безусловной." in text

    llm = ScriptedLLM([
        RequestClassification(request_types=["own_contract_data"]),
        step(ReadClause(tool="read", ref="rules/171.6#2.1.49")),
        step(Finish(tool="finish", kind="answer", message="", evidence=[Citation(ref="rules/171.6#2.1.49", quote="Франшиза")])),
        disk_answer(),
    ])
    igor = AskRequest(question="Какая у меня франшиза?", session=client_session(load_persona("igor_klassika")))
    result = CorpusAgentStrategy(llm, store).answer(igor, Trace(tmp_path / "t2.jsonl", case_id="c"))
    assert result.stats["client_auto"] and "15 000" in llm.calls[-1]["system"]


def test_answer_without_reading_is_sent_back_once(store, tmp_path):
    from agents.strategies.corpus_agent import CORPUS_READ_FIRST

    llm = ScriptedLLM([
        step(Finish(tool="finish", kind="answer", message="", evidence=[])),
        step(ReadClause(tool="read", ref="rules/171.6#4.2.24")),
        step(Finish(tool="finish", kind="answer", message="", evidence=[Citation(ref="rules/171.6#4.2.24", quote=DISK_QUOTE)])),
        disk_answer(),
    ])
    result = CorpusAgentStrategy(llm, store).answer(AskRequest(question="диск"), Trace(tmp_path / "t.jsonl", case_id="c"))
    assert llm.calls[1]["messages"][-1]["content"] == CORPUS_READ_FIRST and result.stats["opened"] == ["rules/171.6#4.2.24"]


def test_answer_text_names_document_clause_page_and_url_of_each_citation(store):
    answer = disk_answer()
    sources = {c.ref: store.source(c.ref) for c in answer.citations()}
    source = sources["rules/171.6#4.2.24"]
    assert source["place"] == "п. 4.2.24" and source["page"] and source["approved_at"] == "2024-12-20"
    line = answer.to_text(sources).splitlines()[-1]
    assert "Правила №171.6" in line and "утв. 20.12.2024" in line and f"п. 4.2.24 (с. {source['page']})" in line
    assert line.endswith(store.docs["rules/171.6"]["source"]["urls"][0])
    assert "rules/171.6#4.2.24" in answer.to_text()
    assert store.source("law/40-fz#st4/1")["place"] == "ст. 4, п. 1"
    assert store.source("page/kasko/cases/dtp#zayavit")["place"] == "раздел «Заявить»" and store.source("page/kasko/cases/dtp#zayavit")["page"] is None
    assert store.source("rules/171.6#нет-такого") is None
