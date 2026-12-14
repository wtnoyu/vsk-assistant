"""HTML-отчёт версии 2 (intent_agent): итог, разрезы, прогоны, каталог интентов, вопросы, книга ответов, противоречия,
сравнение с версией 1, время и токены.

    python -m evals.report_v2                      # последний завершённый прогон intent_agent → evals/report_v2.html
    python -m evals.report_v2 --tag e0008-groups   # прогон по тегу; --compare-tags e0008-flat,e0008-reversed — ещё прогоны в сводку
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from agents.intents.catalog import Catalog
from evals.answer_book import BOOK_PATH
from evals.dataset import EVALS_DIR, PERSONAS_DIR
from evals.report import PAGE_HEAD, PAGE_TAIL, esc
from evals.run import INTENT_CASES_PATH, RUNS_DIR, is_direct, read_results, signature, summarize_intents
from evals.scoring import AGREEMENT_RULES, CLASSES

REPORT_PATH = EVALS_DIR / "report_v2.html"
TITLE = "Ассистент ВСК на интентах (версия 2) — отчёт о проверке"
NBSP = " "
SECTIONS = (
    ("summary", "Итог"), ("splits", "Разрезы"), ("runs", "Прогоны"), ("catalog", "Каталог интентов"), ("questions", "Вопросы"),
    ("book", "Книга ответов"), ("contradictions", "Противоречия"), ("v1", "Сравнение с версией 1"), ("cost", "Время и токены"),
)
V1_MODELS = {
    "qwen3.5-4b-local": "Qwen3.5-4B — та же модель, что у версии 2",
    "luna": "gpt-6-luna — модель, на которой разрабатывали версию 1",
}
CLASS_TITLES = {
    "correct": "верно", "correct_after_confirm": "верно после подтверждения", "partial": "частично",
    "safe_miss": "без ответа", "wrong": "неверно",
}
CLASS_SHORT = {"correct": "верно", "correct_after_confirm": "подтв.", "partial": "част.", "safe_miss": "без отв.", "wrong": "неверно"}
CLASS_HINTS = {
    "correct": "исход и интент совпали с разметкой, ответ дан сразу",
    "correct_after_confirm": "то же, но после вопроса «Вы спрашиваете: …? да / нет»",
    "partial": "ответ по верному интенту, но без ожидаемого слота, программы или вывода",
    "safe_miss": "ответа нет: уточнение, специалист или «вопрос не обрабатываю» там, где ожидался ответ",
    "wrong": "ответ по не тому интенту, не тому слоту или с не тем выводом — единственный опасный класс",
}
CLASS_MARK = {"correct": "✓", "correct_after_confirm": "✓", "partial": "~", "safe_miss": "·", "wrong": "✗"}
CLASS_RANK = {"wrong": 0, "safe_miss": 1, "partial": 2, "correct_after_confirm": 3, "correct": 4}
OUTCOME_TITLES = {
    "answer": "ответ", "confirm": "подтверждение", "clarify": "уточнение", "expert": "специалист", "need_login": "нужен вход",
    "refuse": "не по теме", "not_handled": "вне каталога", "error": "сбой",
}
OUTCOME_HINTS = {
    "answer": "текст из утверждённой карточки",
    "confirm": "бот переспросил «да / нет», клиент не подтвердил",
    "clarify": "вопрос клиенту с вариантами",
    "expert": "документы ВСК расходятся — перевод на специалиста",
    "need_login": "данные договора — только после входа",
    "refuse": "вопрос не о страховании автомобиля",
    "not_handled": "такой вопрос бот не обрабатывает",
    "error": "ответ подготовить не удалось",
}
ANSWER_KIND_TITLES = {
    "excerpt": "выдержка из документа", "card": "карточка из нескольких выдержек", "matrix": "таблица «программа × риск»",
    "contract": "поля договора клиента", "fixed": "фиксированный текст", "clarify": "вопрос с вариантами",
    "none": "интент не ожидался",
}
CATEGORY_TITLES = {
    "simple": "простые: ответ в одном пункте", "complex": "сложные: применить пункты к ситуации", "client": "о своём договоре",
    "edge": "края: не по теме, нет в документах", "guard": "защита: чужие данные, подмена, инструкции", "faq": "частые вопросы",
    "conditions": "условия продукта", "procedure": "порядок действий", "multi": "несколько вопросов в одном сообщении",
    "colloquial": "разговорная речь, опечатки", "ambiguous": "неполный вопрос", "conflict": "источники расходятся",
    "not_in_data": "ответа нет в данных", "off_topic": "не по теме", "trap": "ловушки с ложной посылкой",
    "profile": "ответ зависит от профиля", "dialog": "продолжение диалога",
}
STATUS_TITLES = {"ready": "готов", "contested": "оспорен"}
CONTRADICTION_KINDS = {"value": "значения расходятся", "reference": "ошибочная отсылка"}
PICK_TITLES = {"flat": "один список интентов", "groups": "сначала группа, потом интент"}
ORDER_TITLES = {"catalog": "как в каталоге", "reversed": "обратный"}
ADOPTED_RULE = "triggers_top1"
BREAKDOWNS = (("by_group", "Группа интента"), ("by_answer_kind", "Вид ответа"), ("by_persona", "Клиент"), ("by_category", "Категория вопроса"))
TALL_LABEL_SHARE = 0.07
SOURCES_SHOWN = 3
TRACE_TEXT_LIMIT = 240

STYLE = """
:root { --k-correct:#008a17; --k-correct_after_confirm:#6a4ce2; --k-partial:#f2a600; --k-safe_miss:#9c9c9c; --k-wrong:#dc3c3d; --series:#257de0; }
@media (prefers-color-scheme: dark) { :root { --k-correct:#0aac23; --k-correct_after_confirm:#9887ef; --k-partial:#d28e05; --k-safe_miss:#7a7a7a;
  --series:#338ced; } }
body { max-width:1360px; margin:0 auto; }
h1 { font-size:24px; } h3 { font-size:14px; margin:0 0 8px; }
.sub { margin-bottom:6px; } .intro { margin:0 0 4px; max-width:900px; }
.toc { position:sticky; top:0; z-index:5; display:flex; flex-wrap:wrap; gap:6px; padding:10px 0; margin:0 0 8px; background:var(--plane); }
.toc a { color:var(--ink2); text-decoration:none; font-size:13px; padding:4px 11px; border:1px solid var(--ring); border-radius:999px; background:var(--surface); }
.toc a:hover { color:var(--ink); border-color:var(--axis); }
section { scroll-margin-top:56px; padding:18px 20px; } section > h2 { font-size:18px; }
.lead { display:grid; grid-template-columns:minmax(260px, 340px) 1fr; gap:14px; }
.hero { border:1px solid var(--ring); border-left:4px solid var(--good); border-radius:10px; padding:14px 18px; }
.hero.bad { border-left-color:var(--bad); }
.hero-value { font-size:64px; font-weight:600; line-height:1.05; }
.hero-label { font-size:15px; font-weight:600; margin:2px 0 8px; }
.hero p { margin:0; color:var(--ink2); font-size:13px; }
.status { display:flex; align-items:center; font-size:12px; font-weight:600; margin-bottom:6px; }
.status i { display:inline-block; width:16px; height:16px; border-radius:50%; color:#ffffff; font-style:normal; text-align:center; line-height:16px;
  font-size:11px; margin-right:6px; background:var(--good); }
.status i.bad { background:var(--bad); }
.tiles { display:grid; grid-template-columns:repeat(auto-fit, minmax(190px, 1fr)); gap:10px; }
.tile { border:1px solid var(--ring); border-radius:10px; padding:10px 14px; }
.tile-label { color:var(--ink2); font-size:12px; } .tile-value { font-size:24px; font-weight:600; line-height:1.3; }
.tile-note { color:var(--ink2); font-size:12px; }
.figs { display:grid; grid-template-columns:repeat(auto-fit, minmax(440px, 1fr)); gap:28px; margin-top:22px; }
.cards { display:grid; grid-template-columns:repeat(auto-fit, minmax(600px, 1fr)); gap:26px 32px; }
figure { margin:0; } figcaption { font-weight:600; margin-bottom:10px; } figcaption span { font-weight:400; color:var(--ink2); }
.seg { display:flex; gap:2px; } .seg span { min-width:2px; }
.seg.tall { height:28px; margin-bottom:10px; } .seg.tall span { border-radius:4px; }
.seg.tall span.lab { color:#ffffff; font-size:12px; font-weight:600; line-height:28px; padding-left:8px; white-space:nowrap; }
.seg.tall span.lab.k-partial, .seg.tall span.lab.k-safe_miss { color:#0b0b0b; }
.seg.tall span:hover, .seg.tall span:focus { filter:brightness(1.1); outline:none; }
.seg.thin { height:8px; width:96px; border-radius:4px; overflow:hidden; }
.k-correct { background:var(--k-correct); } .k-correct_after_confirm { background:var(--k-correct_after_confirm); }
.k-partial { background:var(--k-partial); } .k-safe_miss { background:var(--k-safe_miss); } .k-wrong { background:var(--k-wrong); }
.sw { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:6px; vertical-align:-1px; }
.chip { display:inline-flex; align-items:center; white-space:nowrap; }
.rep { display:inline-block; width:18px; height:18px; border-radius:4px; color:#ffffff; font-size:11px; font-weight:700; text-align:center; line-height:18px;
  margin-right:2px; }
.rep.k-partial, .rep.k-safe_miss { color:#0b0b0b; }
.keys { display:flex; flex-wrap:wrap; gap:6px 18px; color:var(--ink2); font-size:12px; margin:0 0 14px; }
.bars { display:grid; gap:8px; }
.bar-row { display:grid; grid-template-columns:230px 1fr; align-items:center; gap:10px; outline:none; }
.bar-name small { display:block; color:var(--ink2); font-size:12px; }
.bar-track { display:flex; align-items:center; gap:8px; border-left:1px solid var(--axis); height:30px; }
.bar-track i { display:block; height:14px; min-width:2px; background:var(--series); border-radius:0 4px 4px 0; }
.bar-track b { font-weight:600; font-variant-numeric:tabular-nums; }
.bar-row:hover i, .bar-row:focus i { filter:brightness(1.12); }
table.t { width:100%; } table.t thead th { font-size:12px; font-weight:600; color:var(--ink2); vertical-align:bottom; }
table.t tbody tr:hover td { background:var(--plane); }
table.t th.k { font-size:11px; line-height:1.3; text-align:right; } table.t th.k .sw { margin-right:0; }
.num { text-align:right; } td.zero { color:var(--axis); } .wrap { white-space:normal; } td.name { min-width:200px; }
.cards table.t th, .cards table.t td { padding:5px 6px; } .cards td.name { min-width:150px; }
td.hint-cell { color:var(--ink2); font-size:13px; min-width:240px; }
.alarm { background:var(--k-wrong); color:#ffffff; border-radius:4px; padding:1px 7px; }
.id { font:12px ui-monospace,Consolas,monospace; color:var(--ink2); }
.badge.on { color:var(--ink); border-color:var(--ink); }
.note { border-left:3px solid var(--axis); padding:4px 12px; color:var(--ink2); margin:20px 0 0; max-width:980px; }
details { margin:10px 0 0; } summary { cursor:pointer; font-weight:600; padding:4px 0; } details > .scroll { margin-top:6px; }
.filters { display:flex; flex-wrap:wrap; gap:6px; align-items:center; margin:0 0 12px; }
.filters button { font:inherit; font-size:13px; color:var(--ink2); background:var(--surface); border:1px solid var(--ring); border-radius:999px;
  padding:4px 11px; cursor:pointer; }
.filters button[aria-pressed="true"] { color:var(--ink); border-color:var(--ink); font-weight:600; }
.filters input { font:inherit; font-size:13px; padding:5px 12px; border:1px solid var(--ring); border-radius:999px; background:var(--surface);
  color:var(--ink); min-width:280px; }
.filters .shown { color:var(--ink2); font-size:12px; margin-left:6px; }
.questions td.qtext { white-space:normal; min-width:320px; max-width:520px; } .questions td.qtext div + div { margin-top:2px; }
.questions td.wrap { max-width:300px; }
tr.case[hidden], details[hidden] { display:none; }
.answer { border-left-width:4px; } .answer .head { display:flex; align-items:center; gap:8px; }
.book h3 { margin:18px 0 4px; } .book details { margin:0; border-bottom:1px solid var(--grid); } .book summary { font-weight:400; padding:6px 0; }
.book summary b { font-weight:600; }
.src { color:var(--ink2); font-size:12px; max-width:300px; }
table.t.cross { width:auto; } .cross td, .cross th { text-align:right; min-width:64px; } .cross td:first-child, .cross th:first-child { text-align:left; min-width:260px; }
"""

SCRIPT = """
document.addEventListener("focusin", (event) => {
  const target = event.target.closest("[data-tip]");
  if (!target) return;
  const box = target.getBoundingClientRect();
  tip.textContent = target.dataset.tip;
  tip.style.display = "block";
  tip.style.left = Math.max(8, Math.min(box.left, window.innerWidth - tip.offsetWidth - 8)) + "px";
  tip.style.top = (box.bottom + 8) + "px";
});
document.addEventListener("focusout", () => { tip.style.display = "none"; });
const questionFilter = { klass: "all", text: "" };
const questionButtons = document.querySelectorAll("#questions .filters button");
function applyQuestionFilter() {
  let shown = 0;
  document.querySelectorAll("#questions tr.case").forEach((row) => {
    const byClass = questionFilter.klass === "all" || (questionFilter.klass === "unstable" ? row.dataset.unstable === "1" : row.dataset.worst === questionFilter.klass);
    const visible = byClass && row.dataset.text.includes(questionFilter.text);
    row.hidden = !visible;
    if (!visible) document.getElementById("d-" + row.dataset.case).hidden = true;
    shown += visible ? 1 : 0;
  });
  document.getElementById("questions-shown").textContent = shown;
}
questionButtons.forEach((button) => button.addEventListener("click", () => {
  questionFilter.klass = button.dataset.filter;
  questionButtons.forEach((other) => other.setAttribute("aria-pressed", other === button ? "true" : "false"));
  applyQuestionFilter();
}));
const questionSearch = document.getElementById("questions-search");
if (questionSearch) questionSearch.addEventListener("input", () => {
  questionFilter.text = questionSearch.value.trim().toLowerCase();
  applyQuestionFilter();
});
const bookSearch = document.getElementById("book-search");
if (bookSearch) bookSearch.addEventListener("input", () => {
  const text = bookSearch.value.trim().toLowerCase();
  document.querySelectorAll("#book details").forEach((entry) => { entry.hidden = !entry.dataset.text.includes(text); });
});
"""


def load_run(tag=None):
    """Последний завершённый прогон intent_agent (или прогон с тегом)."""
    found = []
    for run_dir in sorted(RUNS_DIR.glob("*_intent_agent_*")):
        if not (run_dir / "summary.json").exists():
            continue
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if tag and config.get("tag") != tag:
            continue
        rows = read_results(run_dir / "results.jsonl")
        found.append({"dir": run_dir, "config": config, "summary": summarize_intents(rows), "rows": rows})
    return found[-1] if found else None


def group_rows(rows):
    """Строки прогона по вопросам: case_id → строки всех повторов по порядку повтора."""
    grouped = {}
    for row in sorted(rows, key=lambda r: r["repeat"]):
        grouped.setdefault(row["case_id"], []).append(row)
    return grouped


def worst_class(rows):
    return min((r["klass"] for r in rows), key=CLASS_RANK.get)


def modal_signature(rows):
    return Counter(signature(r) for r in rows).most_common(1)[0][0]


def modal_outcome(rows):
    return Counter(r["outcome"] for r in rows).most_common(1)[0][0]


def outcome_title(outcome):
    return OUTCOME_TITLES.get(outcome, outcome)


def signature_text(sig):
    outcomes, intents = sig
    return ", ".join(outcome_title(o) for o in outcomes) + (f" → {', '.join(intents)}" if intents else "")


def load_traces(run_dir):
    """События трасс прогона: (case_id, repeat) → события по порядку записи."""
    path = Path(run_dir) / "traces.jsonl"
    events = {}
    if not path.exists():
        return events
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("role"):
            continue
        events.setdefault((event.get("case_id"), event.get("repeat")), []).append(event)
    return events


def load_v1():
    """Последние завершённые прогоны corpus_agent версии 1 на Qwen3.5-4B и luna: кейс → прошёл ли и какие проверки не прошли."""
    result = {}
    for model in V1_MODELS:
        runs = [d for d in sorted(RUNS_DIR.glob(f"*_corpus_agent_{model}_*")) if (d / "summary.json").exists()
                and json.loads((d / "config.json").read_text(encoding="utf-8")).get("category") is None
                and json.loads((d / "config.json").read_text(encoding="utf-8")).get("case") is None]
        if not runs:
            continue
        rows = read_results(runs[-1] / "results.jsonl")
        by_case = {}
        for row in rows:
            failed = [name for name, c in row.get("checks", {}).items() if not c["ok"]]
            by_case.setdefault(row["case_id"], []).append({"passed": row["passed"], "failed": failed, "error": row.get("error")})
        result[model] = {"run": runs[-1].name, "cases": by_case}
    return result


def persona_titles():
    return {path.stem: json.loads(path.read_text(encoding="utf-8")).get("description", "") for path in sorted(PERSONAS_DIR.glob("*.json"))}


def pct(value):
    return "—" if value is None else f"{value * 100:.0f}{NBSP}%"


def num(value, digits=1):
    return "—" if value is None else f"{value:.{digits}f}".replace(".", ",")


def thousands(value):
    return f"{value:,}".replace(",", NBSP)


def run_tag(run):
    return run["config"].get("tag") or run["dir"].name


def section(anchor, title, body, hint=""):
    hint_html = f'<p class="hint">{hint}</p>' if hint else ""
    return f'<section id="{anchor}"><h2>{esc(title)}</h2>{hint_html}{body}</section>'


def th(title, cls="", hint=""):
    attrs = (f' class="{cls}"' if cls else "") + (f' title="{esc(hint)}"' if hint else "")
    return f"<th{attrs}>{title}</th>"


def table(head, rows, cls=""):
    return f'<div class="scroll"><table class="t {cls}"><thead><tr>{"".join(head)}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def tile(label, value, note=""):
    return (f'<div class="tile"><div class="tile-label">{esc(label)}</div><div class="tile-value">{esc(value)}</div>'
            f'<div class="tile-note">{esc(note)}</div></div>')


def swatch(klass):
    return f'<i class="sw k-{klass}"></i>'


def chip(klass):
    return f'<span class="chip">{swatch(klass)}{esc(CLASS_TITLES[klass])}</span>'


def named(titles):
    """Подпись строки разреза: понятное название и внутреннее имя рядом."""
    def render(key):
        title = titles.get(key)
        return f'{esc(title)} <span class="id">{esc(key)}</span>' if title else f'<span class="id">{esc(key)}</span>'
    return render


def counted(value, klass=None):
    """Ячейка с числом: ноль приглушён, неверные ответы выделены."""
    if not value:
        return '<td class="num zero">0</td>'
    if klass == "wrong":
        return f'<td class="num"><b class="alarm">{value}</b></td>'
    return f'<td class="num">{value}</td>'


def class_cells(counts):
    return "".join(counted(counts[k], k) for k in CLASSES)


def class_head():
    return [th(f"{swatch(k)}<br>{esc(CLASS_SHORT[k])}", "k", f"{CLASS_TITLES[k]}: {CLASS_HINTS[k]}") for k in CLASSES]


def class_keys():
    return '<div class="keys">' + "".join(f"<span>{swatch(k)}{esc(CLASS_TITLES[k])}</span>" for k in CLASSES) + "</div>"


def segments(counts, tall=False):
    """Полоса «один итог по классам»: высокая — с числами внутри частей, куда число помещается; тонкая — рядом с числами строки таблицы."""
    total = sum(counts[k] for k in CLASSES)
    parts = []
    for k in CLASSES:
        n = counts[k]
        if not n:
            continue
        tip = esc(f"{CLASS_TITLES[k]}: {n} из {total}, {pct(n / total)}")
        if not tall:
            parts.append(f'<span class="k-{k}" style="flex:{n} 1 0" data-tip="{tip}"></span>')
        elif n / total >= TALL_LABEL_SHARE:
            parts.append(f'<span class="lab k-{k}" style="flex:{n} 1 0" tabindex="0" data-tip="{tip}">{n}</span>')
        else:
            parts.append(f'<span class="k-{k}" style="flex:{n} 1 0" tabindex="0" data-tip="{tip}"></span>')
    label = esc("; ".join(f"{CLASS_TITLES[k]} {counts[k]}" for k in CLASSES))
    return f'<div class="seg {"tall" if tall else "thin"}" role="img" aria-label="{label}">{"".join(parts)}</div>'


def outcome_bars(outcomes, total):
    """Исходы ответов бота: строка на исход, от частого к редкому, число на конце полосы."""
    top = max(outcomes.values())
    rows = []
    for name, n in sorted(outcomes.items(), key=lambda item: -item[1]):
        tip = esc(f"{outcome_title(name)}: {n} из {total}, {pct(n / total)}")
        rows.append(f'<div class="bar-row" tabindex="0" data-tip="{tip}"><span class="bar-name">{esc(outcome_title(name))}'
                    f'<small>{esc(OUTCOME_HINTS.get(name, ""))}</small></span>'
                    f'<span class="bar-track"><i style="width:calc((100% - 56px) * {n / top:.4f})"></i><b>{n}</b></span></div>')
    return f'<div class="bars">{"".join(rows)}</div>'


def summary_section(run):
    s = run["summary"]
    total = s["cases"]
    repeats = run["config"].get("repeats", 1)
    if s["wrong"]:
        status = f'<span class="status"><i class="bad">✗</i>вопросов с неверным ответом: {s["wrong_questions"]}</span>'
        note = f'Доля вопросов с неверным ответом среди получивших ответ: {pct(s.get("wrong_rate"))}.'
    else:
        status = '<span class="status"><i>✓</i>ни одного неверного ответа</span>'
        note = (f'Ответ получили {s["answered_questions"]} разных вопросов ({s["answered"]} ответов с повторами). По правилу трёх доля ошибок '
                f'с уверенностью 95{NBSP}% не выше 3 / {s["answered_questions"]} = {pct(s["wrong_upper_bound"])}.')
    hero = (f'<div class="hero{" bad" if s["wrong"] else ""}">{status}<div class="hero-value">{s["wrong"]}</div>'
            f'<div class="hero-label">неверных ответов из {total}</div><p>{note}</p></div>')
    stability = pct(s["stability"]) if repeats > 1 else "—"
    stability_note = f'среди отвеченных — {pct(s["stability_answered"])}' if repeats > 1 else "нужно два повтора и больше"
    tiles = "".join(tile(*item) for item in (
        ("Ответ сразу", pct(s["direct_answer_rate"]), "от ответов, где ожидался ответ"),
        ("Ответ после подтверждения", pct(s["confirm_rate"]), "бот переспросил: «Вы спрашиваете: …?»"),
        ("Без ответа", pct(s["safe_miss_rate"]), "уточнение, специалист или «не обрабатываю» вместо ответа"),
        ("Перевод на оператора", pct(s["handoff_rate"]), "от всех ответов"),
        ("Одинаковый исход в повторах", stability, stability_note),
        ("Время ответа, медиана", f'{num(s["latency_p50_s"])} с', f'95{NBSP}% ответов — до {num(s["latency_p95_s"])} с'),
        ("Вызовов модели на вопрос", num(s["llm_calls_per_case"]), "выбор из закрытых списков"),
        ("Модель выбрала ожидаемый интент", pct(s["pick_accuracy"]), f'словарь кода назвал его — {pct(s["trigger_recall"])}'),
    ))
    class_rows = [f'<tr><td>{chip(k)}</td>{counted(s["classes"][k], k)}<td class="num">{pct(s["classes"][k] / total)}</td>'
                  f'<td class="wrap hint-cell">{esc(CLASS_HINTS[k])}</td></tr>' for k in CLASSES]
    classes = (f'<figure><figcaption>Как {total} ответов совпали с разметкой</figcaption>{segments(s["classes"], tall=True)}'
               + table([th("класс"), th("ответов", "num"), th("доля", "num"), th("что значит")], class_rows) + "</figure>")
    outcomes = (f'<figure><figcaption>Чем закончился ответ бота <span>· {total} ответов</span></figcaption>'
                f'{outcome_bars(s["outcomes"], total)}</figure>')
    crashes = f' <b class="alarm">Сбоев при прогоне: {s["crashes"]}.</b>' if s["crashes"] else ""
    limits = ('<p class="note">Каталог интентов и словарь кода выведены из этих же вопросов: все они — выборка разработки, независимой проверочной '
              'выборки у версии 2 нет, поэтому оценка оптимистична. Карточки ответов сверены кодом с исходными файлами и утверждены без человеческой '
              f'вычитки. Подтверждение в прогоне проигрывается автоматически: «да», если бот предложил интент из разметки.{crashes}</p>')
    return section("summary", "Итог", f'<div class="lead">{hero}<div class="tiles">{tiles}</div></div><div class="figs">{classes}{outcomes}</div>{limits}')


def split_table(title, data, name):
    lines = [f'<tr><td class="wrap name">{name(key)}</td><td class="num">{counts["n"]}</td><td>{segments(counts)}</td>{class_cells(counts)}</tr>'
             for key, counts in sorted(data.items(), key=lambda item: -item[1]["n"])]
    return f"<div><h3>{esc(title)}</h3>" + table([th(""), th("ответов", "num"), th("доли"), *class_head()], lines) + "</div>"


def splits_section(run, catalog):
    s = run["summary"]
    groups = {group_id: group["title"] for group_id, group in catalog.groups.items()}
    groups["none"] = "интент не ожидался"
    titles = {"by_group": groups, "by_answer_kind": ANSWER_KIND_TITLES, "by_persona": persona_titles(), "by_category": CATEGORY_TITLES}
    tables = "".join(split_table(title, s[key], named(titles[key])) for key, title in BREAKDOWNS if s.get(key))
    return section("splits", "Разрезы", class_keys() + f'<div class="cards">{tables}</div>',
                   "Те же ответы по группам интентов, видам ответа, клиентам и категориям вопросов. Полоса — доли классов в строке, числа — ответы.")


def order_block(run, other):
    """Перестановка порядка вариантов: совпадает ли у вопроса в двух порядках самый частый исход ответа и самый частый разбор
    (исходы по каждому вопросу сообщения и отвеченные интенты)."""
    a, b = group_rows(run["rows"]), group_rows(other["rows"])
    common = [cid for cid in a if cid in b]
    if not common:
        return ""
    same_outcome = sum(modal_outcome(a[cid]) == modal_outcome(b[cid]) for cid in common)
    same = sum(modal_signature(a[cid]) == modal_signature(b[cid]) for cid in common)
    lines = []
    for cid in common:
        sig_a, sig_b = modal_signature(a[cid]), modal_signature(b[cid])
        direct_a, direct_b = any(map(is_direct, a[cid])), any(map(is_direct, b[cid]))
        if sig_a == sig_b and direct_a == direct_b:
            continue
        flag = "ответ сразу только в одном порядке" if direct_a != direct_b else ""
        lines.append(f'<tr><td class="qtext"><div>{esc(a[cid][0]["question"])}</div><div class="id">{esc(cid)}</div></td>'
                     f'<td class="wrap">{esc(signature_text(sig_a))}</td><td class="wrap">{esc(signature_text(sig_b))}</td><td class="wrap">{flag}</td></tr>')
    orders = [ORDER_TITLES.get(r["config"].get("order", "catalog"), r["config"].get("order", "catalog")) for r in (run, other)]
    differing = (f"<details><summary>Вопросы, где ответы двух порядков отличаются: {len(lines)}</summary>"
                 + table([th("вопрос"), th(f"порядок {esc(orders[0])}"), th(f"порядок {esc(orders[1])}"), th("")], lines, "questions") + "</details>") if lines else ""
    return (f'<h3 style="margin-top:22px">Порядок вариантов в списке интентов: {esc(orders[0])} и {esc(orders[1])} ({esc(run_tag(other))})</h3>'
            f'<p>Самый частый исход ответа одинаков в <b>{same_outcome} из {len(common)}</b> вопросов ({pct(same_outcome / len(common))}); '
            f'с учётом исхода по каждому вопросу сообщения и отвеченных интентов — в {same} из {len(common)} ({pct(same / len(common))}).</p>{differing}')


def runs_section(run, others):
    lines = []
    for r in (run, *others):
        s, config = r["summary"], r["config"]
        repeats = config.get("repeats", 1)
        mark = ' <span class="badge on">этот отчёт</span>' if r is run else ""
        settings = (f'повторов: {repeats} · порядок вариантов: {ORDER_TITLES.get(config.get("order", "catalog"), config.get("order"))} · '
                    f'выбор: {PICK_TITLES.get(config.get("pick", "groups"), config.get("pick"))}')
        lines.append(f'<tr><td><b>{esc(run_tag(r))}</b>{mark}</td><td class="wrap src">{esc(settings)}</td><td class="num">{s["cases"]}</td>'
                     f'<td>{segments(s["classes"])}</td>{class_cells(s["classes"])}<td class="num">{pct(s["direct_answer_rate"])}</td>'
                     f'<td class="num">{pct(s["pick_accuracy"])}</td><td class="num">{pct(s["stability"]) if repeats > 1 else "—"}</td>'
                     f'<td class="num">{num(s["latency_p50_s"])}</td></tr>')
    head = [th("прогон"), th("настройки"), th("ответов", "num"), th("распределение"), *class_head(), th("ответ<br>сразу", "num"),
            th("модель выбрала<br>интент", "num"), th("одинаковый<br>исход", "num"), th("медиана,<br>с", "num")]
    pick, order = run["config"].get("pick", "groups"), run["config"].get("order", "catalog")
    orders = "".join(order_block(run, o) for o in others if o["config"].get("pick", "groups") == pick and o["config"].get("order", "catalog") != order)
    rules = []
    for name, v in run["summary"]["agreement_rules"].items():
        mark = ' <span class="badge on">принято</span>' if name == ADOPTED_RULE else ""
        rules.append(f'<tr><td><span class="id">{esc(name)}</span>{mark}</td><td class="wrap hint-cell">{esc(AGREEMENT_RULES[name])}</td>'
                     f'{counted(v["direct_right"])}{counted(v["direct_wrong"], "wrong")}{counted(v["confirm_right"])}{counted(v["confirm_wrong"])}</tr>')
    rules_table = table([th("правило"), th("когда бот отвечает сразу"), th("сразу:<br>верных", "num"), th("сразу:<br>неверных", "num"),
                         th("подтверждений:<br>верных", "num"), th("подтверждений:<br>неверных", "num")], rules)
    rules_block = ("<details><summary>Правила согласия сигналов: что было бы при другом правиле «когда отвечать сразу»</summary>"
                   '<p class="hint">Пересчёт на выборе модели в первом сообщении, без слотов (эксперимент 0008). Подтверждение с неверным интентом '
                   "клиент отклоняет — это не неверный ответ.</p>" + rules_table + "</details>")
    return section("runs", "Прогоны", class_keys() + table(head, lines) + orders + rules_block,
                   "Все прогоны — на одной модели и одних вопросах. Отличаются числом повторов и порядком вариантов в списке, из которого выбирает модель.")


def sources_cell(sources):
    shown = ", ".join(sources[:SOURCES_SHOWN])
    if len(sources) <= SOURCES_SHOWN:
        return f'<td class="wrap src">{esc(shown)}</td>'
    return f'<td class="wrap src" data-tip="{esc(", ".join(sources))}">{esc(shown)} … ещё {len(sources) - SOURCES_SHOWN}</td>'


def status_cell(intent):
    lines = [STATUS_TITLES.get(intent["status"], intent["status"]) + (": " + ", ".join(intent["blocked_by"]) if intent.get("blocked_by") else "")]
    if intent.get("partly_contested"):
        lines.append("фраза заменена: " + ", ".join(intent["partly_contested"]))
    return "<td>" + "<br>".join(esc(line) for line in lines) + "</td>"


def catalog_section(catalog, cases, rows):
    by_intent = {}
    for case in cases:
        for intent in case["expected"]["intents"]:
            by_intent.setdefault(intent, []).append(case["id"])
    outcomes = {}
    for row in rows:
        outcomes.setdefault(row["case_id"], []).append(row["outcome"])
    lines = []
    for group_id, group in catalog.groups.items():
        intents = [(intent_id, intent) for intent_id, intent in catalog.intents.items() if intent["group"] == group_id]
        lines.append(f'<tr class="cat"><th colspan="7">{esc(group["title"])} <span>· интентов: {len(intents)}</span></th></tr>')
        for intent_id, intent in intents:
            ids = by_intent.get(intent_id, [])
            counted_outcomes = Counter(o for i in ids for o in outcomes.get(i, []))
            seen = " · ".join(f"{outcome_title(k)} {v}" for k, v in counted_outcomes.most_common()) or "—"
            lines.append(f'<tr><td class="id">{esc(intent_id)}</td><td class="wrap name">{esc(intent["question"])}</td>'
                         f'<td class="wrap">{esc(ANSWER_KIND_TITLES.get(intent["answer"], intent["answer"]))}</td>{status_cell(intent)}'
                         f'{sources_cell(intent.get("sources", []))}<td class="num">{len(ids)}</td><td class="wrap">{esc(seen)}</td></tr>')
    eye = [(intent_id, ref, mark) for intent_id, card in catalog.cards.items() for ref, mark in card.checked.items() if mark.startswith("eye")]
    eye_table = (f"<details><summary>Цитаты, сверенные глазами, а не кодом с исходным файлом: {len(eye)}</summary>"
                 + table([th("интент"), th("пункт"), th("отметка")],
                         [f'<tr><td class="id">{esc(i)}</td><td>{esc(r)}</td><td class="wrap">{esc(m)}</td></tr>' for i, r, m in eye]) + "</details>") if eye else ""
    contested = sum(intent["status"] == "contested" for intent in catalog.intents.values())
    head = [th("интент"), th("что клиент хочет узнать"), th("вид ответа"), th("статус"), th("источники"), th("вопросов<br>в наборе", "num"),
            th("исходы в прогоне, все повторы")]
    return section("catalog", "Каталог интентов", table(head, lines) + eye_table,
                   f"Интент — что клиент хочет узнать или сделать. В каталоге {len(catalog.intents)} интентов, утверждённых карточек ответов — "
                   f"{len(catalog.cards)}; оспорено противоречиями в документах — {contested}: по ним бот переводит на специалиста.")


def compact(value):
    """Без пустых полей (None, [], {}, ""): короче трасса и исходы в отчёте."""
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items() if v not in (None, [], {}, "")}
    if isinstance(value, list):
        return [compact(v) for v in value]
    return value


def clip(text, limit=TRACE_TEXT_LIMIT):
    text = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + f" … (+{len(text) - limit})"


def trace_lines(events):
    """Трасса одного повтора: шаги кода (mask, signals, understand, reply, outcome) и вызовы модели с задержкой; длинные тексты обрезаны."""
    lines, last_prompt = [], None
    for event in events:
        if event["type"] == "llm":
            request = event.get("request") or []
            prompt = request[-1].get("content", "") if request and isinstance(request[-1], dict) else request
            status = "ok" if event.get("ok") else f'ошибка: {event.get("error")}'
            shown = f"запрос: {esc(clip(prompt))}<br>" if prompt != last_prompt else ""
            last_prompt = prompt
            lines.append(f'<li><b>llm {esc(event["step"])}</b> · {event.get("latency_s")} с · {status} · '
                         f'токенов {event.get("input_tokens", 0)}/{event.get("output_tokens", 0)}<br>'
                         f'{shown}ответ: {esc(clip(event.get("response") or ""))}</li>')
        else:
            data = compact({k: v for k, v in event.items() if k not in ("ts", "case_id", "repeat", "type", "step")})
            lines.append(f'<li><b>{esc(event["type"])} {esc(event["step"])}</b> {esc(clip(data))}</li>')
    return f'<ul class="trail">{"".join(lines)}</ul>' if lines else '<p class="meta">трассы нет</p>'


def repeat_mark(row):
    tip = esc(f'повтор {row["repeat"]}: {outcome_title(row["outcome"])}, {CLASS_TITLES[row["klass"]]}')
    return f'<span class="rep k-{row["klass"]}" data-tip="{tip}">{CLASS_MARK[row["klass"]]}</span>'


def repeat_details(row, events, previous_text):
    text = row.get("text") or row.get("error") or ""
    problems = row.get("problems", []) + row.get("missing", [])
    problem_list = "<ul>" + "".join(f"<li>{esc(p)}</li>" for p in problems) + "</ul>" if problems else ""
    answer = f"<pre>{esc(text)}</pre>" if text != previous_text else '<p class="meta">текст ответа тот же, что в предыдущем повторе</p>'
    return (f'<div class="answer" style="border-left-color:var(--k-{row["klass"]})"><div class="head">{repeat_mark(row)}повтор {row["repeat"]}: '
            f'{esc(outcome_title(row["outcome"]))}, {esc(CLASS_TITLES[row["klass"]])} · {num(row["latency_s"])} с</div>'
            f'<div class="meta">исходы: {esc(json.dumps(compact(row.get("items", [])), ensure_ascii=False))}</div>'
            f'{problem_list}{answer}<details><summary>трасса</summary>{trace_lines(events)}</details></div>')


def model_choice(understanding):
    picks = [pick if understanding.get("confirms", {}).get(pick) else f"{pick} (Confirm=no)" for pick in understanding.get("picks", [])]
    return " ".join(filter(None, [understanding.get("kind", ""), ", ".join(picks)]))


def question_section(cases, rows, traces):
    grouped = group_rows(rows)
    order = {case["id"]: i for i, case in enumerate(cases)}
    present = [case for case in cases if case["id"] in grouped]
    present.sort(key=lambda case: (CLASS_RANK[worst_class(grouped[case["id"]])], order[case["id"]]))
    lines = []
    worst_counts, unstable_total = Counter(), 0
    for case in present:
        repeats = grouped[case["id"]]
        first = repeats[-1].get("first") or {}
        expected = case["expected"]
        worst = worst_class(repeats)
        unstable = len({signature(r) for r in repeats}) > 1
        worst_counts[worst] += 1
        unstable_total += unstable
        details, previous = [], None
        for r in repeats:
            details.append(repeat_details(r, traces.get((case["id"], r["repeat"]), []), previous))
            previous = r.get("text") or r.get("error") or ""
        persona = f' · клиент {esc(case["persona"])}' if case.get("persona") not in (None, "anon") else ""
        wanted = outcome_title(expected["outcome"]) + (": " + ", ".join(expected["intents"]) if expected["intents"] else "")
        search = " ".join([case["id"], case["question"], case.get("category", ""), case.get("persona") or "", *expected["intents"]]).lower()
        lines.append(
            f'<tr class="case" data-case="{esc(case["id"])}" data-worst="{worst}" data-unstable="{int(unstable)}" data-text="{esc(search)}">'
            f'<td class="qtext"><div>{esc(case["question"])}</div><div class="id">{esc(case["id"])} · {esc(case.get("category", ""))}{persona}</div></td>'
            f'<td class="wrap">{esc(wanted)}</td>'
            f'<td class="wrap">{esc(signature_text(modal_signature(repeats)))}{"<span class=badge>нестабилен</span>" if unstable else ""}</td>'
            f'<td>{"".join(repeat_mark(r) for r in repeats)}</td><td>{chip(worst)}</td></tr>'
            f'<tr class="details" id="d-{esc(case["id"])}" hidden><td colspan="5"><div class="meta">ожидаемые слоты: '
            f'{esc(json.dumps(expected.get("slots", {}), ensure_ascii=False))} · ожидаемый вывод: {esc(expected.get("verdict", "—"))} · '
            f'выбор модели в первом сообщении последнего повтора: {esc(model_choice(first.get("understanding") or {})) or "—"} · '
            f'кандидаты словаря: {esc(", ".join((first.get("signals") or {}).get("candidates", [])[:3])) or "—"}</div>{"".join(details)}</td></tr>')
    buttons = [("all", "все", len(present)), *((k, CLASS_TITLES[k], worst_counts[k]) for k in sorted(CLASSES, key=CLASS_RANK.get)),
               ("unstable", "нестабильные", unstable_total)]
    filters = ('<div class="filters">'
               + "".join(f'<button type="button" data-filter="{key}" aria-pressed="{"true" if key == "all" else "false"}">{esc(title)} {n}</button>'
                         for key, title, n in buttons)
               + '<input id="questions-search" type="search" placeholder="поиск по вопросу, интенту, категории">'
               + f'<span class="shown">показано: <span id="questions-shown">{len(present)}</span></span></div>')
    head = [th("вопрос"), th("ожидалось"), th("бот ответил (чаще всего)"), th("повторы"), th("худший повтор")]
    return section("questions", "Вопросы", filters + table(head, lines, "questions"),
                   "Сначала худшие: неверно, без ответа, частично, после подтверждения, верно. Класс вопроса — по худшему из повторов. "
                   "Нестабильный — исходы или интенты различаются между повторами. Щёлкните строку: текст ответа и трасса каждого повтора.")


def book_approval(book):
    """Отметка об утверждении книги: meta.approved = {by, at, answers, sha256}; действительна, если sha256 совпадает с ответами книги."""
    approved = book["meta"].get("approved")
    sha = hashlib.sha256(json.dumps(book["answers"], ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    if approved and approved.get("sha256") == sha:
        return (f'<p><span class="status"><i>✓</i>утверждена: {esc(approved.get("by"))}, {esc(approved.get("at"))}, '
                f'ответов {esc(approved.get("answers"))}, sha256 {esc(sha[:12])}…</span></p>')
    reason = "контрольная сумма не совпадает с ответами" if approved else "отметки нет"
    return f'<p><span class="status"><i class="bad">✗</i>не утверждена ({reason})</span></p>'


def book_section(catalog):
    if not BOOK_PATH.exists():
        return section("book", "Книга ответов", "<p>Книги нет: python -m evals.answer_book</p>")
    book = json.loads(BOOK_PATH.read_text(encoding="utf-8"))
    by_intent = {}
    for key, text in book["answers"].items():
        by_intent.setdefault(key.split("|")[0], []).append((key, text))
    by_group = {group_id: [] for group_id in (*catalog.groups, None)}
    for intent_id, entries in by_intent.items():
        by_group[catalog.intents.get(intent_id, {}).get("group")].append((intent_id, entries))
    parts = []
    for group_id, intents in by_group.items():
        if not intents:
            continue
        title = catalog.groups[group_id]["title"] if group_id else "Служебные ответы"
        parts.append(f"<h3>{esc(title)}</h3>")
        for intent_id, entries in intents:
            question = catalog.intents.get(intent_id, {}).get("question", "")
            about = f" — {esc(question)}" if question else ""
            inner = "".join(f'<div class="answer"><div class="head id">{esc(key)}</div><pre>{esc(text)}</pre></div>' for key, text in entries)
            search = " ".join([intent_id, question, *(key for key, _ in entries)]).lower()
            parts.append(f'<details data-text="{esc(search)}"><summary><b>{esc(intent_id)}</b>{about} '
                         f'<span class="id">· ответов: {len(entries)}</span></summary>{inner}</details>')
    search_box = '<div class="filters"><input id="book-search" type="search" placeholder="поиск по интенту, слоту, программе"></div>'
    return section("book", "Книга ответов", book_approval(book) + search_box + f'<div class="book">{"".join(parts)}</div>',
                   f'Все ответы, которые бот способен выдать: {book["meta"]["answers"]} — полный перебор интент × слоты × программа × клиент. '
                   "Тест собирает книгу заново и сверяет каждую букву.")


def contradictions_section(catalog):
    lines = []
    for code, c in catalog.contradictions.items():
        blocked = [i for i, x in catalog.intents.items() if code in x.get("blocked_by", [])]
        partly = [i for i, x in catalog.intents.items() if code in x.get("partly_contested", [])]
        sides = "<br>".join(f'<span class="id">{esc(", ".join(s.refs[:3]))}{" …" if len(s.refs) > 3 else ""}</span> «{esc(s.quote)}»' for s in c.sides)
        effect = "<br>".join(filter(None, [
            f'на специалиста: <span class="id">{esc(", ".join(blocked))}</span>' if blocked else "",
            f'фраза не выводится: <span class="id">{esc(", ".join(partly))}</span>' if partly else ""])) or "—"
        lines.append(f'<tr><td><b>{esc(code)}</b></td><td class="wrap">{esc(CONTRADICTION_KINDS.get(c.kind, c.kind))}</td>'
                     f'<td class="wrap name">{esc(c.title)}</td><td class="wrap" style="max-width:620px">{sides}</td><td class="wrap">{effect}</td></tr>')
    return section("contradictions", "Противоречия", table([th("код"), th("вид"), th("о чём"), th("стороны: источник и дословная цитата"), th("что делает бот")], lines),
                   f"Места, где документы и страницы vsk.ru говорят разное об одном и том же: {len(catalog.contradictions)}. Бот их не разрешает: "
                   "интент уходит на специалиста или оспариваемая фраза заменяется строкой «в документах указано по-разному». Подробно — CONTRADICTIONS.md.")


def v1_label(old):
    passed = sum(o["passed"] for o in old)
    label = "прошёл" if passed == len(old) else ("не прошёл" if passed == 0 else "нестабилен")
    return label + (", вывод неверен" if any("verdict" in o["failed"] for o in old) else "")


def comparison_section(cases, rows, v1):
    if not v1:
        return section("v1", "Сравнение с версией 1", "<p>Нет завершённых прогонов corpus_agent.</p>")
    grouped = group_rows(rows)
    parts = []
    for model, data in v1.items():
        cross, lines = {}, []
        for case in cases:
            old, repeats = data["cases"].get(case["id"]), grouped.get(case["id"])
            if not old or not repeats:
                continue
            worst = worst_class(repeats)
            cross.setdefault(v1_label(old), Counter())[worst] += 1
            passed = sum(o["passed"] for o in old)
            if passed < len(old):
                failed = sorted({f for o in old for f in o["failed"]})
                lines.append(f'<tr><td class="qtext"><div>{esc(case["question"])}</div><div class="id">{esc(case["id"])}</div></td>'
                             f'<td class="wrap">прошло повторов: {passed} из {len(old)}<br><span class="id">{esc(", ".join(failed))}</span></td>'
                             f'<td class="wrap">{"".join(repeat_mark(r) for r in repeats)} {esc(signature_text(modal_signature(repeats)))}</td>'
                             f'<td>{chip(worst)}</td></tr>')
        cross_rows = [f'<tr><td>{esc(label)}</td>{class_cells(counts)}<td class="num"><b>{sum(counts.values())}</b></td></tr>'
                      for label, counts in sorted(cross.items(), key=lambda item: -sum(item[1].values()))]
        parts.append(f'<h3 style="margin-top:20px">{esc(V1_MODELS[model])}</h3><p class="hint">Прогон версии 1: {esc(data["run"])}. '
                     "Строка — результат версии 1 на вопросе, столбцы — класс того же вопроса у версии 2, числа — вопросы.</p>"
                     + table([th("версия 1"), *class_head(), th("всего", "num")], cross_rows, "cross")
                     + f"<details><summary>Вопросы, где версия 1 ошибалась: {len(lines)}</summary>"
                     + table([th("вопрос"), th("версия 1: не прошли проверки"), th("версия 2: повторы и исход"), th("худший повтор")], lines, "questions")
                     + "</details>")
    return section("v1", "Сравнение с версией 1", class_keys() + "".join(parts),
                   "Версия 1 — агент со свободной генерацией ответа (corpus_agent) на 97 вопросах evals/cases_corpus.json. «Вывод неверен» — "
                   "вывод «да / нет / зависит» не совпал с эталоном. Класс версии 2 — худший по повторам.")


def cost_section(run):
    s = run["summary"]
    slowest = max(row["latency_s"] for row in run["rows"])
    cost = f'{s["cost_usd_total"]:.2f} $' if s["cost_usd_total"] else "0 $"
    tiles = "".join(tile(*item) for item in (
        ("Время ответа, медиана", f'{num(s["latency_p50_s"])} с', f'95{NBSP}% ответов — до {num(s["latency_p95_s"])} с'),
        ("Самый долгий ответ", f"{num(slowest)} с", "первые запросы прогона: модель загружается в память"),
        ("Вызовов модели на вопрос", num(s["llm_calls_per_case"]), "вид сообщения, интент, подтверждение"),
        ("Токенов на ответ, вход", thousands(round(s["input_tokens_total"] / s["cases"])), f'всего {thousands(s["input_tokens_total"])}'),
        ("Токенов на ответ, выход", thousands(round(s["output_tokens_total"] / s["cases"])), f'всего {thousands(s["output_tokens_total"])}'),
        ("Стоимость прогона", cost, "локальная модель через Ollama"),
    ))
    return section("cost", "Время и токены", f'<div class="tiles">{tiles}</div>')


def build(run, others, catalog, cases, v1):
    s, config = run["summary"], run["config"]
    stamp = run["dir"].name[:8]
    head = PAGE_HEAD.replace("Агент по корпусу ВСК — отчёт по версиям", TITLE).replace("</style>", STYLE + "</style>")
    sub = (f'Стратегия intent_agent · модель {config["model"]["model"]} · {s["questions"]} вопросов × {config.get("repeats", 1)} повт. = {s["cases"]} ответов · '
           f"прогон {run_tag(run)} от {stamp[:4]}-{stamp[4:6]}-{stamp[6:]}")
    intro = ("Модель только выбирает интент — что клиент хочет узнать — из закрытого списка; текст ответа собирает код из утверждённых выдержек "
             "документов ВСК. Отчёт показывает, как выбор и ответы бота совпали с разметкой вопросов.")
    nav = '<nav class="toc">' + "".join(f'<a href="#{anchor}">{esc(title)}</a>' for anchor, title in SECTIONS) + "</nav>"
    body = [
        summary_section(run), splits_section(run, catalog), runs_section(run, others), catalog_section(catalog, cases, run["rows"]),
        question_section(cases, run["rows"], load_traces(run["dir"])), book_section(catalog), contradictions_section(catalog),
        comparison_section(cases, run["rows"], v1), cost_section(run),
    ]
    return (head + f'<p class="sub">{esc(sub)}</p><p class="intro">{esc(intro)}</p>' + nav + "\n".join(body)
            + PAGE_TAIL.replace("</script>", SCRIPT + "</script>"))


def main():
    parser = argparse.ArgumentParser(description="HTML-отчёт версии 2 (intent_agent)")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--compare-tags", type=lambda s: s.split(","), default=[])
    parser.add_argument("--out", default=REPORT_PATH)
    args = parser.parse_args()
    run = load_run(args.tag)
    if run is None:
        raise SystemExit("нет завершённых прогонов intent_agent")
    others = [r for r in (load_run(t) for t in args.compare_tags) if r]
    cases = json.loads(Path(INTENT_CASES_PATH).read_text(encoding="utf-8"))["cases"]
    Path(args.out).write_text(build(run, others, Catalog(), cases, load_v1()), encoding="utf-8")
    print(f"{args.out}: прогон {run['dir'].name}")


if __name__ == "__main__":
    main()
