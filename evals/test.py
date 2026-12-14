import json

import pytest

from agents.guards import check_answer, extract_numbers, normalize
from agents.llm import LLMSettings, normalize_base_url
from agents.schema import Answer, AnswerDraft, AnswerPart, Evidence, GrepDocs, NextStep, ReadDoc, ReportFindings, Source, Triage
from agents.state import MemoryStore, SessionStore, Trace
from agents.strategies.agent import AgentStrategy
from agents.strategies.base import AskRequest
from agents.strategies.full_context import FullContextStrategy
from agents.tools import DocStore, ToolError
from evals.dataset import CATEGORIES, PERSONAS_DIR, STATUSES, load_cases, load_persona, render_profile
from evals.scoring import check
from parser.build_docs import html_to_text, slugify
from parser.registry import load_registry

KASKO_URL = "https://www.vsk.ru/klientam/avto/kasko"


class ScriptedLLM:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def complete(self, step, system, messages, schema, trace):
        self.calls.append({"step": step, "system": system, "messages": list(messages), "schema": schema})
        output = self.outputs.pop(0)
        assert isinstance(output, schema), f"{step}: ожидалась {schema.__name__}, в сценарии {type(output).__name__}"
        trace.llm_call(step, "scripted", {"input_tokens": 10, "cached_tokens": 0, "output_tokens": 5, "reasoning_tokens": 0}, 0.0, 0.01, ok=True)
        return output


@pytest.fixture(scope="module")
def store():
    return DocStore()


def kasko_answer(summary, conditions=(), doc_id="kasko/faq", found=True):
    return Answer(kind="insurance", message="", support_hint=None, parts=[AnswerPart(
        question="q", found=found, summary=summary, conditions=list(conditions), documents=[],
        sources=[Source(doc_id=doc_id, title="КАСКО", url=KASKO_URL)] if found else [],
    )])


def test_base_url_from_tz_example_is_normalized():
    assert normalize_base_url("https://vsk.ai.ru//v1/chat/completions") == "https://vsk.ai.ru/v1"
    assert normalize_base_url("http://localhost:11434/v1/") == "http://localhost:11434/v1"
    assert normalize_base_url("") == ""


def test_settings_from_preset_resolve_key_by_env_name(tmp_path, monkeypatch):
    preset = tmp_path / "p.env"
    preset.write_text("LLM_MODEL=qwen\nLLM_API_KEY_ENV=MY_KEY\nLLM_BASE_URL=https://x.ru//v1/chat/completions\nLLM_PRICE_INPUT_PER_M=1\nLLM_PRICE_OUTPUT_PER_M=2\n")
    monkeypatch.setenv("MY_KEY", "secret")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    settings = LLMSettings.from_env(preset)
    assert settings.api_key == "secret" and settings.base_url == "https://x.ru/v1"
    assert settings.public()["api_key"] == "***"
    assert settings.cost({"input_tokens": 1_000_000, "cached_tokens": 0, "output_tokens": 1_000_000}) == 3.0


def test_stream_true_is_rejected(tmp_path):
    preset = tmp_path / "p.env"
    preset.write_text("LLM_MODEL=qwen\nLLM_STREAM=true\n")
    with pytest.raises(ValueError):
        LLMSettings.from_env(preset)


def test_luna_preset_cost_uses_cache_and_long_context_tier():
    settings = LLMSettings.from_env("config/luna.env")
    short = settings.cost({"input_tokens": 100_000, "cached_tokens": 90_000, "output_tokens": 1_000})
    assert short == pytest.approx((10_000 * 0.10 + 90_000 * 0.01 + 1_000 * 0.50) / 1e6)
    long = settings.cost({"input_tokens": 300_000, "cached_tokens": 0, "output_tokens": 0})
    assert long == pytest.approx(300_000 * 0.20 / 1e6)


def test_html_to_text_keeps_inline_text_and_lists():
    html = "<p>Проверьте, <a href='#'>соблюдаются</a> ли условия:</p><ul><li>Два <b>ТС</b></li><li></li></ul>"
    assert html_to_text(html) == "Проверьте, соблюдаются ли условия:\n- Два ТС"
    assert slugify("Угон или хищение") == "ugon-ili-hischenie"


def test_docstore_has_all_products_and_index(store):
    products = {d.meta["product"] for d in store.docs.values()}
    assert products == {s.id for s in load_registry().by_scope("core")}
    for doc in store.docs.values():
        assert doc.id in store.index_text
        assert doc.url.startswith("https://www.vsk.ru/")


def test_tools_read_grep_list(store):
    assert "kasko/faq" in store.list_docs("kasko")
    hits = store.grep("франшиз", "kasko")
    assert "kasko/faq:" in hits
    text = store.read("kasko/faq", 1, 3)
    assert text.splitlines()[2].startswith("1: ")
    assert "Совпадений" in store.grep("несуществующееслово")
    assert store.grep("[", "") is not None


def test_tools_reject_unknown_docs_and_paths(store):
    for bad in ("../../.env", "kasko/../../secrets", "nope"):
        with pytest.raises(ToolError):
            store.read(bad)
    with pytest.raises(ToolError):
        store.list_docs("nope")


def test_numbers_normalization_and_phones_ignored():
    assert normalize("до 400 000 ₽ и 0,46") == "до 400000 ₽ и 0.46"
    assert extract_numbers("Звоните 8 800 775-15-75, лимит 400 000 ₽") == {"400000"}


KBM_QUOTE = [Evidence(doc_id="kasko/faq", quote="В зависимости от значения КБМ предусмотрены скидки до 20% к цене полиса Каско.")]


def test_guard_requires_numbers_in_verified_quotes(store):
    good = kasko_answer("Франшиза при чужой вине не применяется", ["Скидка до 20% по КБМ"])
    bad = kasko_answer("Скидка до 25% по КБМ")
    assert check_answer(good, KBM_QUOTE, store, "")["ungrounded_numbers"] == []
    assert check_answer(bad, KBM_QUOTE, store, "")["ungrounded_numbers"] == ["25"]
    assert check_answer(good, [], store, "")["ungrounded_numbers"] == ["20"]
    fake = [Evidence(doc_id="kasko/faq", quote="скидки до 20% всем без исключения")]
    report = check_answer(good, fake, store, "")
    assert report["unverified_quotes"] and report["ungrounded_numbers"] == ["20"]


def test_answer_status_mapping():
    assert kasko_answer("x").status == "answered"
    assert kasko_answer("x", found=False).status == "not_found"
    assert Answer(kind="off_topic", message="m", parts=[], support_hint=None).status == "off_topic"


def test_cases_dataset_integrity(store):
    cases = load_cases()
    assert len({c["id"] for c in cases}) == len(cases)
    personas = {p.stem for p in PERSONAS_DIR.glob("*.json")}
    for case in cases:
        assert case["category"] in CATEGORIES, case["id"]
        assert case["persona"] in personas, case["id"]
        assert set(case["expected"]["status"]) <= STATUSES, case["id"]
        assert case["reference"], case["id"]
        for doc_id in case["expected"].get("sources_any", []):
            assert any(d == doc_id or d.startswith(doc_id + "/") for d in store.docs), f"{case['id']}: {doc_id}"


def test_expected_facts_are_grounded_in_docs(store):
    corpus = normalize(store.full_text())
    for case in load_cases():
        for group in case["expected"].get("must_include", []):
            assert any(normalize(alt) in corpus for alt in group), f"{case['id']}: ни одного варианта {group} нет в базе"


def test_profiles_render():
    assert render_profile(load_persona("anon")) is None
    assert "2013" in render_profile(load_persona("pavel_old_car"))


def test_scoring_good_and_hallucinated_answers(store):
    case = next(c for c in load_cases() if c["id"] == "kasko-faq-kbm-discount")
    good = kasko_answer("Да, по КБМ скидка до 20% к цене полиса КАСКО.")
    bad = kasko_answer("Да, по КБМ скидка до 25% к цене полиса КАСКО.")
    assert check(case, good, KBM_QUOTE, store, case["question"])["passed"]
    scored = check(case, bad, KBM_QUOTE, store, case["question"])
    assert not scored["passed"] and scored["checks"]["numbers_grounded"]["detail"] == ["25"]


def test_full_context_puts_every_doc_into_prompt(store):
    draft = AnswerDraft(understanding="u", sub_questions=["q"], evidence=[], missing=[], answer=kasko_answer("ok"))
    llm = ScriptedLLM([draft])
    result = FullContextStrategy(llm, store).answer(AskRequest(question="Привет"), Trace())
    assert all(f"doc_id: {doc_id}" in llm.calls[0]["system"] for doc_id in store.docs)
    assert result.answer.status == "answered"


def test_agent_workflow_runs_tools_and_repairs_after_guard(store):
    quote = "франшиза не применяется"
    llm = ScriptedLLM([
        Triage(understanding="u", topic="insurance", products=["kasko"], sub_questions=["Франшиза при чужой вине?"], clarifying_question=None, direct_reply=None, new_user_facts=["Есть КАСКО"]),
        NextStep(current_state="s", plan_remaining_steps_brief=["grep"], action=GrepDocs(tool="grep", pattern="франшиз", folder="kasko")),
        NextStep(current_state="s", plan_remaining_steps_brief=["read"], action=ReadDoc(tool="read_doc", doc_id="../etc/passwd", start_line=1, end_line=5)),
        NextStep(current_state="s", plan_remaining_steps_brief=["done"], action=ReportFindings(tool="report_findings", found=True, evidence=[Evidence(doc_id="kasko/faq", quote=quote)], notes="n")),
        AnswerDraft(understanding="u", sub_questions=["q"], evidence=[Evidence(doc_id="kasko/faq", quote=quote)], missing=[], answer=kasko_answer("Не применяется, экономия 77%")),
        AnswerDraft(understanding="u", sub_questions=["q"], evidence=[Evidence(doc_id="kasko/faq", quote=quote)], missing=[], answer=kasko_answer("Франшиза не применяется")),
    ])
    trace = Trace()
    result = AgentStrategy(llm, store).answer(AskRequest(question="Платить франшизу, если виноват другой?"), trace)
    tools = [e for e in trace.events if e["type"] == "tool"]
    assert [t["ok"] for t in tools] == [True, False]
    assert any(e["step"] == "guard.failed" for e in trace.events)
    assert [c["step"] for c in llm.calls][-1] == "compose.repair"
    assert result.guard["ungrounded_numbers"] == [] and result.user_facts == ["Есть КАСКО"]


def test_agent_off_topic_short_circuits(store):
    llm = ScriptedLLM([Triage(understanding="u", topic="off_topic", products=[], sub_questions=[], clarifying_question=None, direct_reply="Я помогаю с КАСКО и ОСАГО.", new_user_facts=[])])
    result = AgentStrategy(llm, store).answer(AskRequest(question="Какая погода?"), Trace())
    assert result.answer.status == "off_topic" and len(llm.calls) == 1


def test_sessions_memory_and_traces_persist(tmp_path):
    sessions, memories = SessionStore(tmp_path), MemoryStore(tmp_path)
    session = sessions.new("anon")
    sessions.save(session)
    assert sessions.load(session["id"])["persona"] == "anon"
    memories.add_facts(session["id"], ["Машина в кредите", "Машина в кредите"])
    assert memories.read(session["id"]).count("Машина в кредите") == 1
    trace = Trace(tmp_path / "t.jsonl", session_id=session["id"])
    trace.note("x", value=1)
    trace.flush()
    assert json.loads((tmp_path / "t.jsonl").read_text(encoding="utf-8"))["session_id"] == session["id"]


def test_qwen_presets_load_with_provider_options():
    from evals.dataset import EVALS_DIR

    root = EVALS_DIR.parent
    qwen = LLMSettings.from_env(root / "config" / "qwen3.5-9b.env")
    assert qwen.model == "qwen/qwen3.5-9b" and qwen.extra_body["provider"]["require_parameters"] is True and qwen.agent_mode == "small"


def test_truncated_answer_is_retried_once_with_shorter_request(tmp_path):
    from agents.llm import TRUNCATED_RETRY, LLMClient, LLMTruncatedError, empty_usage
    from agents.schema import Citation
    from evals.dataset import EVALS_DIR

    client = LLMClient(LLMSettings.from_env(EVALS_DIR.parent / "config" / "qwen3.5-9b.env"))
    seen = []

    def fake_call(step, system, messages, schema, trace):
        seen.append(list(messages))
        if len(seen) == 1:
            error = LLMTruncatedError("обрезан")
            error.usage = empty_usage()
            raise error
        return '{"ref": "rules/171.6#8.1.3", "quote": "24 часов"}', empty_usage(), 0.1

    client._call_with_retries = fake_call
    result = client.complete("compose", "s", [{"role": "user", "content": "q"}], Citation, Trace(tmp_path / "t.jsonl", case_id="c"))
    assert result.ref == "rules/171.6#8.1.3" and seen[1][-1]["content"] == TRUNCATED_RETRY


def test_local_ollama_presets_follow_assignment_format():
    from evals.dataset import EVALS_DIR

    for name, model in (("qwen3.5-9b-local.env", "qwen3.5:9b-q8_0"), ("qwen3.5-4b-local.env", "qwen3.5:4b-q8_0"), ("qwen2.5-7b-local.env", "qwen2.5:7b-instruct-q8_0")):
        s = LLMSettings.from_env(EVALS_DIR.parent / "config" / name)
        assert s.provider == "ollama" and s.model == model and s.base_url == "http://localhost:11434/v1" and s.agent_mode == "small"
        assert s.temperature == 0.2 and s.top_p == 1.0 and s.max_retries == 2 and not s.stream and s.api_key == ""


def local_client(**overrides):
    from dataclasses import replace

    from agents.llm import LLMClient
    from evals.dataset import EVALS_DIR

    return LLMClient(replace(LLMSettings.from_env(EVALS_DIR.parent / "config" / "qwen3.5-4b-local.env"), **overrides))


def http_request():
    try:
        import httpx2 as http
    except ImportError:
        import httpx as http
    return http, http.Request("POST", "http://localhost:11434/v1/chat/completions")


def network_error(cls):
    return cls(request=http_request()[1])


def status_error(cls, status, headers=None):
    http, request = http_request()
    return cls("сбой", response=http.Response(status, request=request, headers=headers or {}), body=None)


def failing_model(client, errors, monkeypatch):
    """Модель, которая по очереди выдаёт ошибки из списка, а потом отвечает; возвращает списки таймаутов вызовов и пауз между ними."""
    from agents import llm
    from agents.llm import empty_usage

    errors, timeouts, pauses = list(errors), [], []

    def call(system, messages, schema, timeout):
        timeouts.append(timeout)
        if errors:
            raise errors.pop(0)
        return '{"ref": "rules/171.6#8.1.3", "quote": "24 часов"}', empty_usage()

    client._call_chat = call
    monkeypatch.setattr(llm.time, "sleep", pauses.append)
    return timeouts, pauses


def ask_model(client, trace):
    from agents.schema import Citation

    return client.complete("compose", "s", [{"role": "user", "content": "q"}], Citation, trace)


def test_network_failures_are_retried_with_growing_jittered_pause(tmp_path, monkeypatch):
    import openai

    from agents import llm
    from agents.llm import BACKOFF_BASE_S

    client, trace = local_client(), Trace(tmp_path / "t.jsonl")
    errors = [network_error(openai.APIConnectionError), network_error(openai.APITimeoutError)]
    timeouts, pauses = failing_model(client, errors, monkeypatch)
    spread = []
    monkeypatch.setattr(llm.random, "uniform", lambda low, high: spread.append((low, high)) or low)
    assert ask_model(client, trace).ref == "rules/171.6#8.1.3"
    assert len(timeouts) == 3 and pauses == [BACKOFF_BASE_S * 0.5, BACKOFF_BASE_S * 2 * 0.5] and spread == [(0.5, 1.0)] * 2
    assert [e["ok"] for e in trace.events] == [False, False, True] and "APIConnectionError" in trace.events[0]["error"]


def test_retry_pause_follows_retry_after_header_within_cap(tmp_path, monkeypatch):
    import openai

    from agents.llm import BACKOFF_MAX_S, backoff_pause, retry_after

    client = local_client()
    errors = [status_error(openai.RateLimitError, 429, {"retry-after": "7"}), status_error(openai.InternalServerError, 503, {"retry-after": "600"})]
    timeouts, pauses = failing_model(client, errors, monkeypatch)
    ask_model(client, Trace(tmp_path / "t.jsonl"))
    assert pauses == [7.0, BACKOFF_MAX_S]
    assert retry_after(status_error(openai.RateLimitError, 429, {"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"})) is None
    assert retry_after(network_error(openai.APIConnectionError)) is None
    assert all(backoff_pause(20) <= BACKOFF_MAX_S for _ in range(20))


def test_retries_stop_after_limit_and_request_errors_are_not_retried(tmp_path, monkeypatch):
    import openai

    from agents.llm import LLMError

    client = local_client()
    timeouts, pauses = failing_model(client, [network_error(openai.APIConnectionError)] * 3, monkeypatch)
    with pytest.raises(LLMError, match="APIConnectionError после 3 попыток"):
        ask_model(client, Trace(tmp_path / "t.jsonl"))
    assert len(timeouts) == 3 and len(pauses) == 2
    for error in (status_error(openai.BadRequestError, 400), status_error(openai.AuthenticationError, 401)):
        timeouts, pauses = failing_model(client, [error], monkeypatch)
        with pytest.raises(LLMError, match=str(error.status_code)):
            ask_model(client, Trace(tmp_path / "t.jsonl"))
        assert len(timeouts) == 1 and pauses == []


def test_answer_time_limit_caps_calls_pauses_and_stops_new_calls(tmp_path, monkeypatch):
    import time

    import openai

    from agents.llm import LLMDeadlineError

    client = local_client(answer_timeout_s=100.0, timeout_s=120.0)
    trace = Trace(tmp_path / "t.jsonl")
    trace.started = time.monotonic() - 99.5
    timeouts, pauses = failing_model(client, [status_error(openai.RateLimitError, 429, {"retry-after": "20"})], monkeypatch)
    ask_model(client, trace)
    assert all(0 < t <= 0.5 for t in timeouts) and len(pauses) == 1 and 0 <= pauses[0] <= 0.5

    trace.started = time.monotonic() - 101
    timeouts, pauses = failing_model(client, [], monkeypatch)
    with pytest.raises(LLMDeadlineError, match="вышло время на ответ"):
        ask_model(client, trace)
    assert timeouts == [] and trace.events[-1]["ok"] is False

    unlimited = local_client(answer_timeout_s=0.0, timeout_s=120.0)
    timeouts, pauses = failing_model(unlimited, [], monkeypatch)
    ask_model(unlimited, trace)
    assert timeouts == [120.0]


def test_preflight_reports_only_certain_problems():
    import openai

    def preflight(client, ids, context, min_context=65536):
        def model_ids():
            if isinstance(ids, Exception):
                raise ids
            return ids

        client._model_ids, client._ollama_context = model_ids, lambda: context
        return client.preflight(min_context)

    local, model = local_client(), "qwen3.5:4b-q8_0"
    assert preflight(local, [model], 65536) == []
    assert preflight(local, [model], None) == []
    assert preflight(local, [model], 4096, min_context=None) == []
    assert preflight(local, status_error(openai.NotFoundError, 404), 65536) == []
    assert "не отвечает" in preflight(local, network_error(openai.APIConnectionError), 65536)[0]
    assert "ollama pull qwen3.5:4b-q8_0" in preflight(local, ["qwen3.5:9b-q8_0"], 65536)[0]
    assert "OLLAMA_CONTEXT_LENGTH" in preflight(local, [model], 4096)[0]
    assert preflight(local_client(model="llama3"), ["llama3:latest"], 65536) == []

    remote = local_client(provider="openrouter", base_url="https://openrouter.ai/api/v1", model="qwen/qwen3.5-9b")
    assert preflight(remote, ["other/model"], 4096) == []
    assert "ключ" in preflight(remote, status_error(openai.AuthenticationError, 401), None)[0]
    assert preflight(remote, status_error(openai.PermissionDeniedError, 403), None) == []


def test_any_failure_of_strategy_becomes_one_reply_and_trace_note(tmp_path, monkeypatch):
    import main
    from agents.llm import LLMError

    class Broken:
        name = "broken"

        def __init__(self, error):
            self.error = error

        def answer(self, request, trace):
            raise self.error

    monkeypatch.setattr(main, "traces_path", lambda: tmp_path / "t.jsonl")
    sessions, memories = SessionStore(tmp_path), MemoryStore(tmp_path)
    session = sessions.new("anon")
    for error, reason in ((KeyError("clauses"), "KeyError: 'clauses'"), (LLMError("compose: вышло время"), "LLMError: compose: вышло время")):
        with pytest.raises(main.AnswerFailed, match=reason):
            main.ask_once(Broken(error), session, "Нужен ли осмотр?", sessions, memories, load_persona("anon"))
    notes = [json.loads(line) for line in (tmp_path / "t.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [n["step"] for n in notes] == ["failure", "failure"] and notes[0]["error"] == "KeyError: 'clauses'"
    assert session["turns"] == [] and "8 800 775-15-75" in main.FAILURE_REPLY
