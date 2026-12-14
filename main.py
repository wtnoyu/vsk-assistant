import argparse
import json
import sys
from datetime import date
from pathlib import Path

from agents.llm import LLMClient, LLMSettings
from agents.state import MemoryStore, SessionStore, Trace, traces_path
from agents.strategies import MIN_CONTEXT, STRATEGIES, build_store, build_strategy
from agents.strategies.base import AskRequest
from evals.dataset import client_session, load_persona, render_profile

DEFAULT_MODEL = "config/qwen3.5-4b-local.env"
DEFAULT_STRATEGY = "intent_agent"
FAILURE_REPLY = "Сейчас я не могу ответить: сервис временно недоступен. Попробуйте ещё раз или обратитесь в контакт-центр ВСК: 8 800 775-15-75."


class AnswerFailed(Exception):
    pass


def cmd_parse(args):
    from parser.build_docs import build_all
    from parser.fetch import fetch_sources
    from parser.registry import load_registry

    registry = load_registry()
    scopes = ("core",) if args.scope == "core" else ("core", "extra")
    if not args.offline:
        from parser.cms import BlockedError

        try:
            for path in fetch_sources(registry.by_scope(*scopes)):
                print(f"скачано: {path.name}")
        except BlockedError as error:
            print(f"Сбор остановлен: {error}\nВ data/raw остались данные прошлого успешного запуска; собираю документы из них.")
    for scope, docs in build_all(registry, scopes=scopes).items():
        print(f"{scope}: {len(docs)} документов из {len(registry.by_scope(scope))} источников")


def cmd_files(args):
    from parser.cms import BlockedError
    from parser.files import FILES_DIR, collect_refs, download_files, load_manifest, pending_refs, summary

    refs = collect_refs()
    todo = pending_refs(refs, load_manifest())
    known_size = sum(r["filesize"] or 0 for r in todo)
    print(f"ссылок на файлы: {len(refs)}, к скачиванию: {len(todo)}, известный размер ≈ {known_size / 1e6:.0f} МБ")
    if args.dry_run:
        return
    try:
        manifest = download_files(refs, wait_s=args.wait_minutes * 60, limit=args.limit)
    except BlockedError as error:
        print(f"Остановлено: {error}\nУже скачанное сохранено; повторный запуск продолжит с того же места.")
        sys.exit(1)
    print(json.dumps(summary(manifest), ensure_ascii=False), f"-> {FILES_DIR}")


def cmd_audit(args):
    from parser.audit import REPORT_PATH, run_audit

    findings, _ = run_audit(deep=args.deep)
    for level in ("error", "warning"):
        for f in (f for f in findings if f.level == level):
            print(f"[{level}] {f.source}: {f.message}")
    errors = sum(f.level == "error" for f in findings)
    print(f"\nошибок: {errors}, предупреждений: {sum(f.level == 'warning' for f in findings)}. Отчёт: {REPORT_PATH}")
    sys.exit(1 if errors else 0)


def cmd_corpus(args):
    from corpus.build import OUT_DIR, build

    if args.diff:
        from corpus.diff import diff_facts, load_facts

        result = diff_facts(load_facts(), *args.diff)
        for old, new in result["changed"]:
            print(f"{new['key']}: {old['raw']} -> {new['raw']}\n    {new['context']}")
        print(f"изменилось: {len(result['changed'])}, только в {args.diff[0]}: {len(result['removed'])}, только в {args.diff[1]}: {len(result['added'])}")
        return
    catalog = build()
    print(json.dumps(catalog["stats"], ensure_ascii=False, indent=1))
    print(f"пробелов в данных: {len(catalog['gaps'])}. Результат: {OUT_DIR}")


def unique_sources(result):
    return list({s["ref"]: s for s in result.sources.values()}.values())


def ask_once(strategy, session, question, sessions, memories, persona):
    request = AskRequest(
        question=question,
        history=[{"role": t["role"], "content": t["content"]} for t in session["turns"]],
        profile=render_profile(persona),
        memory=memories.read(session["id"]) or None,
        session=client_session(persona),
        today=date.today().isoformat(),
        state=session.get("state"),
    )
    trace = Trace(traces_path(), session_id=session["id"], strategy=strategy.name)
    try:
        result = strategy.answer(request, trace)
    except Exception as error:
        reason = f"{type(error).__name__}: {error}"
        trace.note("failure", error=reason)
        raise AnswerFailed(reason) from error
    finally:
        trace.flush()
    memories.add_facts(session["id"], result.user_facts)
    session["state"] = result.state
    session["turns"] += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": result.answer.to_text(), "answer": result.answer.model_dump(), "sources": unique_sources(result), "guard": result.guard},
    ]
    sessions.save(session)
    return result


def setup(args):
    llm = LLMClient(LLMSettings.from_env(args.model))
    problems = llm.preflight(MIN_CONTEXT.get(args.strategy))
    if problems:
        sys.exit("Запуск остановлен: " + "; ".join(problems))
    strategy = build_strategy(args.strategy, llm, build_store(args.strategy))
    sessions, memories = SessionStore(), MemoryStore()
    session = sessions.load(args.session) if args.session else sessions.new(args.persona)
    persona = load_persona(session.get("persona") or args.persona)
    return strategy, session, sessions, memories, persona


def cmd_ask(args):
    strategy, session, sessions, memories, persona = setup(args)
    try:
        result = ask_once(strategy, session, args.question, sessions, memories, persona)
    except AnswerFailed as error:
        print(json.dumps({"error": str(error), "text": FAILURE_REPLY, "session_id": session["id"]}, ensure_ascii=False))
        sys.exit(1)
    if args.json:
        print(json.dumps({"session_id": session["id"], "status": result.answer.status, "answer": result.answer.model_dump(), "sources": unique_sources(result), "guard": result.guard}, ensure_ascii=False, indent=1))
    else:
        print(result.text())
        print(f"\n[сессия {session['id']}]")


def cmd_chat(args):
    strategy, session, sessions, memories, persona = setup(args)
    print(f"Сессия {session['id']} ({strategy.name}, {Path(args.model).stem}). Пустая строка — выход.")
    while True:
        question = input("\nВы: ").strip()
        if not question:
            break
        try:
            result = ask_once(strategy, session, question, sessions, memories, persona)
        except AnswerFailed as error:
            print(f"\nВСК: {FAILURE_REPLY}\n[сбой: {error}]")
            continue
        print(f"\nВСК: {result.text()}")


def main():
    parser = argparse.ArgumentParser(description="Ассистент ВСК по КАСКО и ОСАГО")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("parse", help="скачать источники из parser/sources.yaml и собрать data/docs и data/extra")
    p.add_argument("--offline", action="store_true", help="только пересобрать документы из data/raw")
    p.add_argument("--scope", choices=("core", "all"), default="all", help="core — только база бота")
    p.set_defaults(func=cmd_parse)

    p = sub.add_parser("files", help="скачать все документы (PDF и др.) из data/raw в data/files без дублей")
    p.add_argument("--dry-run", action="store_true", help="только посчитать, что будет скачано")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--wait-minutes", type=int, default=30, help="пауза при проверке от ботов перед продолжением")
    p.set_defaults(func=cmd_files)

    p = sub.add_parser("audit", help="сверить parser/sources.yaml с сайтом, отчёт в data/audit.md")
    p.add_argument("--deep", action="store_true", help="ещё extra-источники, дубли и шаблоны новых страниц (больше запросов)")
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("corpus", help="собрать корпус КАСКО/ОСАГО по corpus/pack.yaml в data/corpus")
    p.add_argument("--diff", nargs=2, metavar=("OLD_ID", "NEW_ID"), help="сравнить суммы, сроки и даты двух редакций, например rules/171.5 rules/171.6")
    p.set_defaults(func=cmd_corpus)

    for name, func in (("ask", cmd_ask), ("chat", cmd_chat)):
        p = sub.add_parser(name)
        if name == "ask":
            p.add_argument("question")
            p.add_argument("--json", action="store_true")
        p.add_argument("--strategy", choices=STRATEGIES, default=DEFAULT_STRATEGY)
        p.add_argument("--model", default=DEFAULT_MODEL, help="файл пресета модели из config/")
        p.add_argument("--persona", default=None, help="id профиля из evals/personas")
        p.add_argument("--session", default=None, help="продолжить сессию из state/sessions")
        p.set_defaults(func=func)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
