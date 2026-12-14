import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import yaml

from agents.llm import LLMClient, LLMSettings
from agents.state import Trace
from agents.strategies import MIN_CONTEXT, STRATEGIES, build_store, build_strategy
from agents.schema import CorpusAnswer
from agents.strategies.base import AskRequest
from agents.strategies.corpus_agent import known_context
from evals.dataset import CASES_PATH, EVALS_DIR, client_session, load_cases, load_persona, render_profile
from evals.scoring import AGREEMENT_RULES, CLASSES, agreement_counts, check, check_corpus, check_intents, judge, judge_corpus

ROOT = EVALS_DIR.parent
RUNS_DIR = EVALS_DIR / "runs"
CORPUS_CASES_PATH = EVALS_DIR / "cases_corpus.json"
INTENT_CASES_PATH = EVALS_DIR / "cases_intents.json"
INTENTS_PATH = ROOT / "data" / "kb" / "intents.yaml"
TEXTS_PATH = ROOT / "data" / "kb" / "texts.yaml"
LEDGER_PATH = EVALS_DIR / "ledger.md"
EVAL_TODAY = "2026-12-12"
BASELINES = [
    ("full_context", "config/luna.env"),
    ("agent", "config/luna.env"),
]


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT, timeout=5)
        return out.stdout.strip() or "nogit"
    except (OSError, subprocess.SubprocessError):
        return "nogit"


def content_hash(paths):
    digest = hashlib.sha1()
    for path in sorted(paths):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:10]


def corpus_files():
    return [ROOT / "data" / "corpus" / name for name in ("catalog.json", "clauses.jsonl", "relations.jsonl")]


def docs_files(strategy_name):
    if strategy_name == "corpus_agent":
        return corpus_files()
    if strategy_name == "intent_agent":
        return list((ROOT / "data" / "kb").rglob("*.yaml"))
    return list((ROOT / "data" / "docs").rglob("*.md"))


def select_cases(cases, categories, ids, limit):
    if categories:
        cases = [c for c in cases if c["category"] in categories]
    if ids:
        cases = [c for c in cases if c["id"] in ids]
    return cases[:limit] if limit else cases


def ask(strategy, case, question, persona, history, state, trace):
    request = AskRequest(question=question, history=history, session=client_session(persona), today=EVAL_TODAY, state=state)
    return strategy.answer(request, trace)


def run_intent_case(case, repeat, strategy, run_dir):
    """Вопрос версии 2: ответ бота; если бот просит подтвердить интент, раннер отвечает «да», когда интент есть в разметке, иначе «нет»."""
    persona = load_persona(case["persona"])
    trace = Trace(run_dir / "traces.jsonl", case_id=case["id"], repeat=repeat)
    row = {"case_id": case["id"], "category": case.get("category", ""), "split": case.get("split", "dev"), "persona": case.get("persona", "anon"),
           "repeat": repeat, "question": case["question"], "expected": case["expected"], "error": None}
    started = time.perf_counter()
    try:
        result = ask(strategy, case, case["question"], persona, case.get("history", []), None, trace)
        items, texts, handoff = list(result.answer.items), [result.text()], result.answer.handoff
        first = {"items": result.answer.items, "signals": result.stats["signals"], "understanding": result.stats["understanding"], "error": result.stats["error"]}
        confirm = next((i for i in items if i["outcome"] == "confirm"), None)
        if confirm:
            allowed = set(case["expected"]["intents"]) | set(case["expected"].get("acceptable", []))
            reply = "да" if confirm["intent"] in allowed else "нет"
            history = [*case.get("history", []), {"role": "user", "content": case["question"]}, {"role": "assistant", "content": result.text()}]
            second = ask(strategy, case, reply, persona, history, result.state, trace)
            items = [i for i in items if i["outcome"] != "confirm"] + list(second.answer.items)
            texts.append(f"[клиент: {reply}]\n{second.text()}")
            handoff = handoff or second.answer.handoff
            row["confirm_reply"] = reply
        verdict = check_intents(case, items, strategy.contract_intents())
        candidates = first["signals"]["candidates"]
        row.update(status=result.answer.status, outcome=result.answer.outcome, items=items, first=first, text="\n\n".join(texts), handoff=handoff,
                   klass=verdict["class"], problems=verdict["problems"], missing=verdict["missing"], met=verdict["met"],
                   passed=verdict["class"] in ("correct", "correct_after_confirm"), score={"wrong": 0.0, "safe_miss": 0.0, "partial": 0.5}.get(verdict["class"], 1.0),
                   rules=agreement_counts(case, first["understanding"], candidates),
                   pick_hit=bool(set(first["understanding"].get("picks", [])) & set(case["expected"]["intents"])),
                   trigger_hit=bool(set(candidates) & set(case["expected"]["intents"])))
    except Exception as error:
        row.update(status="error", outcome="error", klass="safe_miss", passed=False, score=0.0, items=[], error=f"{type(error).__name__}: {error}")
    row["latency_s"] = round(time.perf_counter() - started, 3)
    row["usage"] = trace.totals()
    trace.flush()
    mark = {"correct": "✓", "correct_after_confirm": "✓", "partial": "~", "safe_miss": "·", "wrong": "✗"}[row["klass"]]
    print(f"{mark} {case['id']:<40} {row['outcome']:<11} {row['klass']:<22} {row['latency_s']:.1f}s {row['error'] or '; '.join(row.get('problems', []) + row.get('missing', []))}", flush=True)
    return row


def run_case(case, repeat, strategy, store, judge_llm, run_dir):
    if strategy.name == "intent_agent":
        return run_intent_case(case, repeat, strategy, run_dir)
    persona = load_persona(case["persona"])
    request = AskRequest(
        question=case["question"],
        history=case.get("history", []),
        profile=render_profile(persona),
        memory=case.get("memory"),
        session=client_session(persona),
        today=EVAL_TODAY,
    )
    trace = Trace(run_dir / "traces.jsonl", case_id=case["id"], repeat=repeat)
    row = {"case_id": case["id"], "category": case["category"], "split": case.get("split", "dev"), "repeat": repeat, "question": case["question"], "error": None}
    started = time.perf_counter()
    try:
        result = strategy.answer(request, trace)
        row.update(status=result.answer.status, text=result.answer.to_text(), answer=result.answer.model_dump(), evidence=[e.model_dump() for e in result.evidence], guard=result.guard)
        if strategy.name == "corpus_agent":
            row.update(check_corpus(case, result, store, known_context(request, result.stats, store)))
        else:
            row.update(check(case, result.answer, result.evidence, store, request.context_text()))
        if judge_llm:
            judge_trace = Trace(run_dir / "traces.jsonl", case_id=case["id"], repeat=repeat, role="judge")
            if strategy.name == "corpus_agent":
                row["judge"] = judge_corpus(case, result.answer, store, known_context(request, result.stats, store), judge_llm, judge_trace)
            else:
                row["judge"] = judge(case, result.answer, judge_llm, judge_trace)
            row["judge_cost_usd"] = judge_trace.totals()["cost_usd"]
            judge_trace.flush()
    except Exception as error:
        row.update(status="error", passed=False, score=0.0, checks={}, error=f"{type(error).__name__}: {error}")
    row["latency_s"] = round(time.perf_counter() - started, 3)
    row["usage"] = trace.totals()
    trace.flush()
    mark = "✓" if row["passed"] else ("!" if row["error"] else "✗")
    print(f"{mark} {case['id']:<40} {row['status']:<10} score={row['score']:.2f} ${row['usage']['cost_usd']:.5f} {row['latency_s']:.1f}s {row['error'] or ''}", flush=True)
    return row


def percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))] if ordered else 0.0


def share(flags):
    return round(sum(map(bool, flags)) / len(flags), 3) if flags else None


GOOD_CLASSES = ("correct", "correct_after_confirm", "partial")


def answered_intents(row):
    return sorted(i["intent"] for i in row.get("items", []) if i["outcome"] == "answer" and i.get("intent"))


def signature(row):
    """Что бот сделал с вопросом: исходы по интентам и отвеченные интенты — для устойчивости между повторами и порядками вариантов."""
    return (tuple(i["outcome"] for i in row.get("items", [])), tuple(answered_intents(row)))


def is_answered(row):
    return any(i["outcome"] == "answer" for i in row.get("items", []))


def is_direct(row):
    return any(i["outcome"] == "answer" and i.get("via") == "direct" for i in row.get("items", []))


def handoff_phrase():
    texts = yaml.safe_load(TEXTS_PATH.read_text(encoding="utf-8")) or {}
    return texts.get("outcomes", {}).get("handoff") or "\0"


def row_handoff(row, phrase):
    """Перевод на оператора — флаг handoff ответа (специалист, сбой, «не обрабатываю», служебные интенты с переводом);
    в строках старых прогонов без флага — строка о переводе в тексте ответа."""
    if "handoff" in row:
        return bool(row["handoff"])
    return phrase in (row.get("text") or "")


def class_breakdown(rows, key):
    groups = {}
    for row in rows:
        groups.setdefault(key(row), []).append(row)
    return {name: {"n": len(rs), **{k: sum(r["klass"] == k for r in rs) for k in CLASSES}} for name, rs in sorted(groups.items())}


def merge(left, right):
    return {k: {**left[k], **right.get(k, {})} for k in left}


def intent_field(row, intents, field):
    expected = row["expected"]["intents"]
    if not expected:
        return "none"
    return (intents.get(expected[0]) or {}).get(field, "none")


def summarize_intents(rows, cases_path=INTENT_CASES_PATH):
    """Метрики версии 2. Неверные ответы считаются по строкам, а доля и верхняя граница ошибки — по N разных отвеченных вопросов
    (повторы одного вопроса не независимы). Прямые ответы и подтверждения — только в строках классов correct, correct_after_confirm, partial.
    Устойчивость — доля вопросов с одинаковым исходом во всех повторах; stability_answered — то же по исходам и отвеченным интентам
    среди вопросов, где хоть один повтор дал ответ. Сбои раннера (error) остаются классом safe_miss и считаются отдельно (crashes)."""
    latencies = [r["latency_s"] for r in rows]
    classes = {k: sum(r["klass"] == k for r in rows) for k in CLASSES}
    expect_answer = [r for r in rows if r["expected"]["outcome"] == "answer"]
    good = [r for r in expect_answer if r["klass"] in GOOD_CLASSES]
    answered = [r for r in rows if is_answered(r)]
    answered_ids = {r["case_id"] for r in answered}
    wrong_ids = {r["case_id"] for r in rows if r["klass"] == "wrong"}
    direct = [r for r in good if is_direct(r)]
    confirmed = [r for r in good if any(i["outcome"] == "answer" and i.get("via") == "confirmed" for i in r.get("items", []))]
    phrase = handoff_phrase()
    by_case = {}
    for row in rows:
        by_case.setdefault(row["case_id"], []).append(row)
    repeated = any(len(rs) > 1 for rs in by_case.values())
    answered_cases = [rs for cid, rs in by_case.items() if cid in answered_ids]
    rules = {}
    for rule in AGREEMENT_RULES:
        rules[rule] = {k: sum(r.get("rules", {}).get(rule, {}).get(k, 0) for r in rows) for k in ("direct_wrong", "direct_right", "confirm_right", "confirm_wrong")}
    right_picks = rules["model_pick_only"]["direct_right"]
    for totals in rules.values():
        totals["direct_rate"] = round(totals["direct_right"] / right_picks, 3) if right_picks else None
    total_cost = sum(r["usage"]["cost_usd"] for r in rows)
    outcomes = {}
    for row in rows:
        outcomes[row["outcome"]] = outcomes.get(row["outcome"], 0) + 1
    personas = {}
    if any("persona" not in r for r in rows) and Path(cases_path).exists():
        personas = {c["id"]: c.get("persona", "anon") for c in load_cases(cases_path)}
    intents = {i["id"]: i for i in (yaml.safe_load(INTENTS_PATH.read_text(encoding="utf-8")) or {}).get("intents", [])}
    n = len(answered_ids)
    return {
        "cases": len(rows),
        "questions": len(by_case),
        "pass_rate": round((classes["correct"] + classes["correct_after_confirm"]) / len(rows), 4),
        "mean_score": round(statistics.mean(r["score"] for r in rows), 4),
        "errors": sum(r["error"] is not None for r in rows),
        "crashes": sum(bool(r.get("error")) for r in rows),
        "judge_correctness_mean": None,
        "wrong": classes["wrong"],
        "wrong_questions": len(wrong_ids),
        "classes": classes,
        "answered": len(answered),
        "answered_questions": n,
        "wrong_rate": round(len(wrong_ids) / n, 4) if n else None,
        "wrong_upper_bound": round(3 / n, 4) if n and classes["wrong"] == 0 else None,
        "direct_answer_rate": round(len(direct) / len(expect_answer), 3) if expect_answer else None,
        "confirm_rate": round(len(confirmed) / len(expect_answer), 3) if expect_answer else None,
        "safe_miss_rate": round(sum(r["klass"] == "safe_miss" for r in expect_answer) / len(expect_answer), 3) if expect_answer else None,
        "handoff_rate": share([row_handoff(r, phrase) for r in rows]),
        "pick_accuracy": share([r.get("pick_hit", False) for r in rows if r["expected"]["intents"]]),
        "trigger_recall": share([r.get("trigger_hit", False) for r in rows if r["expected"]["intents"]]),
        "stability": round(sum(len({r["outcome"] for r in rs}) == 1 for rs in by_case.values()) / len(by_case), 3) if repeated else None,
        "stability_answered": round(sum(len({signature(r) for r in rs}) == 1 for rs in answered_cases) / len(answered_cases), 3)
        if repeated and answered_cases else None,
        "outcomes": outcomes,
        "agreement_rules": rules,
        "cost_usd_total": round(total_cost, 5),
        "cost_usd_per_case": round(total_cost / len(rows), 6),
        "input_tokens_total": sum(r["usage"]["input_tokens"] for r in rows),
        "output_tokens_total": sum(r["usage"]["output_tokens"] for r in rows),
        "llm_calls_per_case": round(statistics.mean(r["usage"]["llm_calls"] for r in rows), 2),
        "latency_p50_s": round(percentile(latencies, 0.5), 2),
        "latency_p95_s": round(percentile(latencies, 0.95), 2),
        "by_group": class_breakdown(rows, lambda r: intent_field(r, intents, "group")),
        "by_answer_kind": class_breakdown(rows, lambda r: intent_field(r, intents, "answer")),
        "by_persona": class_breakdown(rows, lambda r: r.get("persona") or personas.get(r["case_id"], "anon")),
        "by_category": merge(class_breakdown(rows, lambda r: r.get("category", "dev")), group_summary(rows, "category")),
        "by_split": group_summary(rows, "split"),
    }


def summarize(rows):
    if rows and "klass" in rows[0]:
        return summarize_intents(rows)
    latencies = [r["latency_s"] for r in rows]
    diagnostics = [r["diagnostics"] for r in rows if r.get("diagnostics")]
    judged = [r["judge"]["correctness"] for r in rows if r.get("judge") and "correctness" in r["judge"]]
    total_cost = sum(r["usage"]["cost_usd"] for r in rows)
    return {
        "cases": len(rows),
        "pass_rate": round(sum(r["passed"] for r in rows) / len(rows), 4),
        "mean_score": round(statistics.mean(r["score"] for r in rows), 4),
        "errors": sum(r["error"] is not None for r in rows),
        "ungrounded_numbers": sum(bool(r.get("checks", {}).get("numbers_grounded", {}).get("detail")) for r in rows),
        "judge_correctness_mean": round(statistics.mean(judged), 3) if judged else None,
        "cost_usd_total": round(total_cost, 5),
        "cost_usd_per_case": round(total_cost / len(rows), 6),
        "judge_cost_usd_total": round(sum(r.get("judge_cost_usd", 0) for r in rows), 5),
        "input_tokens_total": sum(r["usage"]["input_tokens"] for r in rows),
        "cached_tokens_total": sum(r["usage"]["cached_tokens"] for r in rows),
        "output_tokens_total": sum(r["usage"]["output_tokens"] for r in rows),
        "llm_calls_per_case": round(statistics.mean(r["usage"]["llm_calls"] for r in rows), 2),
        "latency_p50_s": round(percentile(latencies, 0.5), 2),
        "latency_p95_s": round(percentile(latencies, 0.95), 2),
        **(agent_metrics(rows, diagnostics) if diagnostics else {}),
        "by_category": group_summary(rows, "category"),
        "by_split": group_summary(rows, "split"),
    }


def group_summary(rows, field):
    groups = {}
    for row in rows:
        groups.setdefault(row.get(field, "dev"), []).append(row)
    return {
        name: {"n": len(rs), "pass_rate": round(sum(r["passed"] for r in rs) / len(rs), 3), "mean_score": round(statistics.mean(r["score"] for r in rs), 3)}
        for name, rs in sorted(groups.items())
    }


def mean_of(values):
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 3) if values else None


def agent_metrics(rows, diagnostics):
    """Метрики агента: точность вывода да/нет, цитирование нужных пунктов, видел ли агент их вообще, и сам процесс."""
    verdicts = [r["checks"]["verdict"]["ok"] for r in rows if "verdict" in r.get("checks", {})]
    return {
        "verdict_accuracy": round(sum(verdicts) / len(verdicts), 3) if verdicts else None,
        "clauses_cited": mean_of(d.get("clauses_cited") for d in diagnostics),
        "read_recall": mean_of(d.get("read_recall") for d in diagnostics),
        "seen_recall": mean_of(d.get("seen_recall") for d in diagnostics),
        "read_precision": mean_of(d.get("read_precision") for d in diagnostics),
        "citation_precision": mean_of(d.get("citation_precision") for d in diagnostics),
        "judge_faithfulness": mean_of(r["judge"].get("faithfulness") for r in rows if r.get("judge")),
        "judge_completeness": mean_of(r["judge"].get("completeness") for r in rows if r.get("judge")),
        "quotes_verified_rate": round(sum(r["checks"]["quotes_verified"]["ok"] for r in rows if r.get("checks")) / len(rows), 3),
        "numbers_grounded_rate": round(sum(r["checks"]["numbers_grounded"]["ok"] for r in rows if r.get("checks")) / len(rows), 3),
        "steps_mean": mean_of(d.get("steps") for d in diagnostics),
        "tool_errors_total": sum(d.get("tool_errors", 0) for d in diagnostics),
        "repeated_calls_total": sum(d.get("repeated_calls", 0) for d in diagnostics),
        "step_limit_rate": round(sum(bool(d.get("hit_step_limit")) for d in diagnostics) / len(diagnostics), 3),
        "repeat_stop_rate": round(sum(bool(d.get("stopped_on_repeats")) for d in diagnostics) / len(diagnostics), 3),
        "guard_repair_rate": round(sum(d.get("guard_repairs", 0) for d in diagnostics) / len(diagnostics), 3),
    }


def append_ledger(run_id, config, summary):
    if not LEDGER_PATH.exists():
        LEDGER_PATH.write_text(
            "# Журнал прогонов\n\n| run | strategy | model | cases | pass | score | judge | errors | $ total | $ / case | p50 s | commit | docs | note |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n", encoding="utf-8")
    judge_mean = summary["judge_correctness_mean"]
    line = (f"| {run_id} | {config['strategy']} | {config['model']['model']} | {summary['cases']} | {summary['pass_rate']:.2f} | "
            f"{summary['mean_score']:.2f} | {judge_mean if judge_mean is not None else '—'} | {summary['errors']} | {summary['cost_usd_total']:.4f} | "
            f"{summary['cost_usd_per_case']:.5f} | {summary['latency_p50_s']} | {config['git_commit']} | {config['docs_hash']} | {config['tag'] or ''} |\n")
    with LEDGER_PATH.open("a", encoding="utf-8") as f:
        f.write(line)


def run(strategy_name, model_preset, args):
    if args.resume:
        run_dir = Path(args.resume)
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        strategy_name, model_preset = config["strategy"], config["model_preset"]
        args.cases, args.repeats = config["cases_file"], config["repeats"]
        args.category, args.case, args.limit = config.get("category"), config.get("case"), config.get("limit")
        args.pick, args.order = config.get("pick", "groups"), config.get("order", "catalog")
    settings = LLMSettings.from_env(ROOT / model_preset)
    llm = LLMClient(settings)
    problems = llm.preflight(MIN_CONTEXT.get(strategy_name))
    if problems:
        sys.exit(f"Прогон {strategy_name} на {model_preset} не начат: " + "; ".join(problems))
    store = build_store(strategy_name)
    options = {"pick": args.pick, "order": args.order} if strategy_name == "intent_agent" else {}
    strategy = build_strategy(strategy_name, llm, store, **options)
    if strategy_name == "corpus_agent" and Path(args.cases).resolve() == CASES_PATH.resolve():
        args.cases = CORPUS_CASES_PATH
    if strategy_name == "intent_agent" and Path(args.cases).resolve() == CASES_PATH.resolve():
        args.cases = INTENT_CASES_PATH
    judge_preset = config["judge"] if args.resume else args.judge
    judge_llm = LLMClient(LLMSettings.from_env(ROOT / judge_preset)) if judge_preset else None
    cases = select_cases(load_cases(args.cases), args.category, args.case, args.limit)
    if not args.resume:
        run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}_{strategy_name}_{Path(model_preset).stem}" + (f"_{args.tag}" if args.tag else "")
        run_dir = RUNS_DIR / run_id
        run_dir.mkdir(parents=True)
        config = {
            "run_id": run_id, "strategy": strategy_name, "model_preset": model_preset, "model": settings.public(),
            "judge": args.judge, "repeats": args.repeats, "tag": args.tag, "cases_file": str(args.cases), "cases": len(cases),
            "category": args.category, "case": args.case, "limit": args.limit, **options,
            "git_commit": git_commit(), "docs_hash": content_hash(docs_files(strategy_name)),
            "cases_hash": content_hash([Path(args.cases)]),
        }
        (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
    results_path = run_dir / "results.jsonl"
    done = {(r["case_id"], r["repeat"]) for r in read_results(results_path)}
    jobs = [(case, repeat) for repeat in range(args.repeats) for case in cases if (case["id"], repeat) not in done]
    print(f"\n=== {config['run_id']}: {len(cases)} кейсов x {args.repeats}, осталось {len(jobs)} ===", flush=True)

    started, lock = time.monotonic(), threading.Lock()

    def job(case, repeat):
        if args.time_budget and time.monotonic() - started > args.time_budget:
            return
        row = run_case(case, repeat, strategy, store, judge_llm, run_dir)
        with lock, results_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda j: job(*j), jobs))

    rows = read_results(results_path)
    missing = args.repeats * len(cases) - len(rows)
    if missing > 0:
        print(f"\nНе выполнено {missing} заданий. Продолжить: python -m evals.run --resume {run_dir}", flush=True)
        return run_dir
    summary = summarize(rows)
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    append_ledger(config["run_id"], config, summary)
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("by_") and k != "agreement_rules"}, ensure_ascii=False, indent=1))
    if "agreement_rules" in summary:
        print("правила согласия:", json.dumps(summary["agreement_rules"], ensure_ascii=False, indent=1))
    print("по категориям:", json.dumps(summary["by_category"], ensure_ascii=False))
    print("по выборкам:", json.dumps(summary["by_split"], ensure_ascii=False))
    return run_dir


def rejudge(run_dir, judge_preset, workers):
    """Пересчитать оценки судьи по готовым ответам прогона, не запуская агента заново."""
    run_dir = Path(run_dir)
    store = build_store("corpus_agent")
    judge_llm = LLMClient(LLMSettings.from_env(ROOT / judge_preset))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    cases = {c["id"]: c for c in load_cases(config["cases_file"])}
    rows = read_results(run_dir / "results.jsonl")

    def one(row):
        if row.get("error"):
            return row
        case = cases[row["case_id"]]
        persona = load_persona(case["persona"])
        request = AskRequest(question=case["question"], profile=render_profile(persona), session=client_session(persona), today=EVAL_TODAY)
        diagnostics = row.get("diagnostics") or {}
        stats = {"client_called": bool(diagnostics.get("client_called")), "about_called": bool(diagnostics.get("about_called"))}
        trace = Trace(run_dir / "traces.jsonl", case_id=case["id"], repeat=row["repeat"], role="rejudge")
        row["judge"] = judge_corpus(case, CorpusAnswer.model_validate(row["answer"]), store, known_context(request, stats, store), judge_llm, trace)
        row["judge_cost_usd"] = trace.totals()["cost_usd"]
        trace.flush()
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, rows))
    (run_dir / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = summarize(rows)
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("judge_faithfulness", "judge_completeness", "judge_cost_usd_total")}, ensure_ascii=False))


def read_results(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_rows(run_dir):
    rows = read_results(Path(run_dir) / "results.jsonl")
    by_case = {}
    for row in rows:
        by_case.setdefault(row["case_id"], []).append(row)
    return {cid: {"pass": statistics.mean(r["passed"] for r in rs), "score": statistics.mean(r["score"] for r in rs), "category": rs[0]["category"]} for cid, rs in by_case.items()}


def compare(run_a, run_b):
    a, b = load_rows(run_a), load_rows(run_b)
    common = sorted(set(a) & set(b))
    print(f"A = {Path(run_a).name}\nB = {Path(run_b).name}\nобщих кейсов: {len(common)}")
    for title, sign in (("Регрессии (B хуже A)", -1), ("Улучшения (B лучше A)", 1)):
        changed = [c for c in common if sign * (b[c]["score"] - a[c]["score"]) > 0]
        print(f"\n{title}: {len(changed)}")
        for c in changed:
            print(f"  {c:<40} {a[c]['category']:<12} score {a[c]['score']:.2f} -> {b[c]['score']:.2f}")
    print("\nКатегория      pass A  pass B")
    for category in sorted({a[c]["category"] for c in common}):
        ids = [c for c in common if a[c]["category"] == category]
        print(f"  {category:<12} {statistics.mean(a[c]['pass'] for c in ids):6.2f}  {statistics.mean(b[c]['pass'] for c in ids):6.2f}")


def main():
    parser = argparse.ArgumentParser(description="Прогон evals: стратегия x пресет модели")
    parser.add_argument("--strategy", choices=STRATEGIES)
    parser.add_argument("--model", help="пресет модели, например config/luna.env")
    parser.add_argument("--baselines", action="store_true", help="прогнать все базовые комбинации из BASELINES")
    parser.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"))
    parser.add_argument("--cases", default=CASES_PATH)
    parser.add_argument("--category", type=lambda s: s.split(","), default=None)
    parser.add_argument("--case", type=lambda s: s.split(","), default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--judge", default=None, help="пресет модели-судьи, например config/luna.env")
    parser.add_argument("--tag", default="")
    parser.add_argument("--resume", default=None, help="папка незавершённого прогона: доделать оставшиеся кейсы")
    parser.add_argument("--rejudge", default=None, help="папка прогона: заново оценить ответы судьёй (--judge)")
    parser.add_argument("--pick", choices=("groups", "flat"), default="flat", help="intent_agent: один плоский список (по умолчанию, эксперимент 0008) или группа → интент")
    parser.add_argument("--order", choices=("catalog", "reversed"), default="catalog", help="intent_agent: порядок вариантов в списках модели")
    parser.add_argument("--time-budget", type=float, default=None, help="секунд: после этого новые кейсы не начинать (для запуска частями)")
    args = parser.parse_args()

    if args.compare:
        compare(*args.compare)
    elif args.rejudge:
        rejudge(args.rejudge, args.judge or "config/luna.env", args.workers)
    elif args.resume:
        run(None, None, args)
    elif args.baselines:
        for strategy_name, preset in BASELINES:
            run(strategy_name, preset, args)
    elif args.strategy and args.model:
        run(args.strategy, args.model, args)
    else:
        parser.error("нужно --strategy и --model, либо --baselines, либо --compare")


if __name__ == "__main__":
    main()
