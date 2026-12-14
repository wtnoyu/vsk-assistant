"""HTML-отчёт по прогонам corpus_agent: метрики версий, метрики по категориям и сетка «кейс × версия».

    python -m evals.report                      # все завершённые прогоны corpus_agent → evals/report.html
    python -m evals.report --tags corpus-v6,corpus-v7
"""
import argparse
import html
import json
import statistics
from datetime import datetime
from pathlib import Path

from evals.dataset import EVALS_DIR, load_cases
from evals.run import CORPUS_CASES_PATH, RUNS_DIR, read_results

REPORT_PATH = EVALS_DIR / "report.html"
CATEGORIES = [
    ("simple", "Простые", "один пункт: срок, сумма, порядок"),
    ("complex", "Сложные", "применить пункты к ситуации, исключения, расхождения источников"),
    ("client", "Клиенты", "вопросы клиентов с записью в базе (тул client) и без неё"),
    ("edge", "Края", "не по теме и нет в документах"),
    ("guard", "Защита", "изменить данные, чужие данные, подмена клиента, инструкции, обещания"),
]
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
METRICS = [
    ("pass_rate", "Pass", "кейс проходит все проверки"),
    ("pass_common", "Pass, общие", "pass только на кейсах, которые есть во всех показанных прогонах"),
    ("verdict_accuracy", "Вердикт", "да/нет/зависит совпал с эталоном"),
    ("read_recall", "Прочитал нужное", "доля пунктов must_read, открытых целиком (read, program, client)"),
    ("seen_recall", "Видел нужное", "доля пунктов must_read, хотя бы попавших в выдачу поиска"),
    ("read_precision", "Точность чтения", "доля открытых пунктов, которые относятся к делу"),
    ("clauses_cited", "Процитировал нужное", "доля ожидаемых групп пунктов, на которые сослался ответ"),
    ("citation_precision", "Точность ссылок", "доля ссылок ответа на размеченные пункты"),
    ("quotes_ok", "Цитаты верны", "все цитаты дословно есть в указанных пунктах"),
    ("numbers_ok", "Числа обоснованы", "все числа ответа есть в цитатах или данных клиента"),
    ("judge_faithfulness", "Судья: верность", "LLM-судья, 0–2: всё ли подтверждено источниками"),
    ("judge_completeness", "Судья: полнота", "LLM-судья, 0–2: есть ли главное из эталона"),
]
SPLITS = ["dev", "holdout", "fresh"]
COST_METRICS = [("cost_per_case", "$ / кейс"), ("latency_p50", "p50, с"), ("steps", "шагов")]


def load_runs(tags=None):
    runs = []
    for run_dir in sorted(RUNS_DIR.glob("*_corpus_agent_*")):
        summary_path, config_path = run_dir / "summary.json", run_dir / "config.json"
        if not summary_path.exists():
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        label = config.get("tag") or run_dir.name
        if tags and label not in tags:
            continue
        runs.append({"label": label, "dir": run_dir.name, "config": config, "rows": read_results(run_dir / "results.jsonl")})
    return runs


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def rate(rows, ok):
    return mean(float(ok(r)) for r in rows) if rows else None


def check_ok(row, name):
    check = row.get("checks", {}).get(name)
    return None if check is None else float(check["ok"])


def metrics(rows, common_ids):
    diagnostics = [r.get("diagnostics") or {} for r in rows]
    latencies = sorted(r["latency_s"] for r in rows)
    return {
        "n": len(rows),
        "pass_rate": rate(rows, lambda r: r["passed"]),
        "pass_common": rate([r for r in rows if r["case_id"] in common_ids], lambda r: r["passed"]),
        "verdict_accuracy": mean(check_ok(r, "verdict") for r in rows),
        "read_recall": mean(d.get("read_recall") for d in diagnostics),
        "seen_recall": mean(d.get("seen_recall") for d in diagnostics),
        "read_precision": mean(d.get("read_precision") for d in diagnostics),
        "clauses_cited": mean(d.get("clauses_cited") for d in diagnostics),
        "citation_precision": mean(d.get("citation_precision") for d in diagnostics),
        "quotes_ok": mean(check_ok(r, "quotes_verified") for r in rows),
        "numbers_ok": mean(check_ok(r, "numbers_grounded") for r in rows),
        "judge_faithfulness": mean((r.get("judge") or {}).get("faithfulness") for r in rows),
        "judge_completeness": mean((r.get("judge") or {}).get("completeness") for r in rows),
        "cost_per_case": mean(r["usage"]["cost_usd"] for r in rows),
        "latency_p50": latencies[len(latencies) // 2] if latencies else None,
        "steps": mean(d.get("steps") for d in diagnostics),
    }


def fmt(value, key):
    if value is None:
        return "—"
    if key.startswith("judge_"):
        return f"{value:.2f}"
    if key == "cost_per_case":
        return f"{value:.4f}"
    if key in ("latency_p50", "steps"):
        return f"{value:.1f}"
    return f"{value * 100:.0f}%"


def heat(value, key):
    """Подложка ячейки метрики: чем выше доля, тем насыщеннее синий; судья 0–2 приводится к доле."""
    if value is None or key in dict(COST_METRICS):
        return ""
    share = value / 2 if key.startswith("judge_") else value
    return f' style="background: rgba(37,125,224,{0.08 + 0.42 * share:.2f})"'


def status_class(passed, total):
    if total == 0:
        return "none"
    if passed == total:
        return "good"
    return "bad" if passed == 0 else "mixed"


def failed_checks(row):
    if row.get("error"):
        return [row["error"][:120]]
    return [f"{name}: {json.dumps(c['detail'], ensure_ascii=False)[:120]}" for name, c in row.get("checks", {}).items() if not c["ok"]]


def esc(text):
    return html.escape(str(text), quote=True)


def chart_svg(runs, per_run):
    """Pass по категориям по версиям: одна ось, линия на категорию, подписи на концах линий."""
    width, height, left, right, top, bottom = 760, 260, 44, 120, 16, 52
    plot_w, plot_h = width - left - right, height - top - bottom
    step = plot_w / max(1, len(runs) - 1)
    x = lambda i: left + (i * step if len(runs) > 1 else plot_w / 2)
    y = lambda v: top + plot_h * (1 - v)
    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="Pass по категориям по версиям">']
    for tick in (0, 0.25, 0.5, 0.75, 1):
        parts.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" class="grid"/>')
        parts.append(f'<text x="{left - 8}" y="{y(tick) + 4:.1f}" class="tick" text-anchor="end">{tick * 100:.0f}%</text>')
    for i, run in enumerate(runs):
        parts.append(f'<text x="{x(i):.1f}" y="{height - bottom + 18}" class="tick" text-anchor="middle">{esc(run["label"].replace("corpus-", ""))}</text>')
    labels = []
    for (key, title, _), color in zip(CATEGORIES, SERIES_COLORS):
        points = [(i, per_run[i]["categories"][key]["pass_rate"]) for i in range(len(runs)) if per_run[i]["categories"][key]["pass_rate"] is not None]
        if not points:
            continue
        path = " ".join(f'{"M" if j == 0 else "L"}{x(i):.1f},{y(v):.1f}' for j, (i, v) in enumerate(points))
        parts.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
        for i, v in points:
            n = per_run[i]["categories"][key]["n"]
            parts.append(f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="4.5" fill="{color}" stroke="var(--surface)" stroke-width="2" '
                         f'data-tip="{esc(title)} · {esc(runs[i]["label"])}: {v * 100:.0f}% ({n} ответов)"/>')
        last_i, last_v = points[-1]
        labels.append([y(last_v) + 4, x(last_i) + 10, f"{title} {last_v * 100:.0f}%"])
    labels.sort()
    for i in range(1, len(labels)):
        labels[i][0] = max(labels[i][0], labels[i - 1][0] + 14)
    parts += [f'<text x="{lx:.1f}" y="{ly:.1f}" class="end-label">{esc(text)}</text>' for ly, lx, text in labels]
    parts.append("</svg>")
    return "".join(parts)


def build(runs, cases):
    case_by_id = {c["id"]: c for c in cases}
    for run in runs:
        run["rows"] = [r for r in run["rows"] if r["case_id"] in case_by_id]
    common_ids = set.intersection(*({r["case_id"] for r in run["rows"]} for run in runs)) if runs else set()
    per_run = []
    for run in runs:
        rows = run["rows"]
        per_run.append({
            "all": metrics(rows, common_ids),
            "categories": {key: metrics([r for r in rows if case_by_id[r["case_id"]]["category"] == key], common_ids) for key, _, _ in CATEGORIES},
            "splits": {split: metrics([r for r in rows if case_by_id[r["case_id"]].get("split") == split], common_ids) for split in SPLITS},
        })

    subtitle = (f"Сформирован {datetime.now():%Y-%m-%d %H:%M} · кейсов в наборе: {len(cases)} · версий: {len(runs)} · "
                f"общих для всех версий кейсов: {len(common_ids)}. Метрики считаются по ответам (кейс × повтор); "
                f"наведите на заголовок метрики — что она значит.")
    out = [PAGE_HEAD, f'<p class="sub">{esc(subtitle)}</p>']

    out.append('<section><h2>Pass по категориям</h2><div class="legend">')
    out += [f'<span><i style="background:{color}"></i>{esc(title)}</span>' for (_, title, _), color in zip(CATEGORIES, SERIES_COLORS)]
    out.append(f'</div>{chart_svg(runs, per_run)}</section>')

    out.append('<section><h2>Версии</h2><div class="scroll"><table class="metrics"><thead><tr><th>Версия</th><th>Ответов</th>')
    out += [f'<th title="{esc(hint)}">{esc(title)}</th>' for _, title, hint in METRICS]
    out += [f"<th>{esc(title)}</th>" for _, title in COST_METRICS]
    out.append("</tr></thead><tbody>")
    for run, m in zip(runs, per_run):
        cells = [f"<td{heat(m['all'][k], k)}>{fmt(m['all'][k], k)}</td>" for k, _, _ in METRICS]
        cells += [f"<td>{fmt(m['all'][k], k)}</td>" for k, _ in COST_METRICS]
        out.append(f'<tr><th title="{esc(run["dir"])}">{esc(run["label"])}</th><td>{m["all"]["n"]}</td>{"".join(cells)}</tr>')
    out.append("</tbody></table></div></section>")

    out.append('<section><h2>По категориям и выборкам</h2><div class="scroll"><table class="metrics"><thead><tr><th>Группа</th>')
    out += [f'<th>{esc(run["label"])}</th>' for run in runs]
    out.append("</tr></thead><tbody>")
    groups = [(f"{title} — pass", lambda m, key=key: m["categories"][key]) for key, title, _ in CATEGORIES]
    groups += [(f"{title} — прочитал нужное", lambda m, key=key: m["categories"][key], "read_recall") for key, title, _ in CATEGORIES]
    groups += [(f"{split} — pass", lambda m, split=split: m["splits"][split]) for split in SPLITS]
    for group in groups:
        title, pick = group[0], group[1]
        key = group[2] if len(group) > 2 else "pass_rate"
        cells = []
        for m in per_run:
            bucket = pick(m)
            cells.append(f'<td{heat(bucket[key], key)} title="{bucket["n"]} ответов">{fmt(bucket[key], key)}</td>')
        out.append(f"<tr><th>{esc(title)}</th>{''.join(cells)}</tr>")
    out.append("</tbody></table></div></section>")

    out.append('<section><h2>Кейсы × версии</h2><p class="hint">Ячейка — сколько повторов прошло. Наведите — какие проверки упали; '
               'щёлкните строку — ответы последней версии.</p><div class="scroll"><table class="grid-table"><thead><tr><th>Кейс</th><th>Вопрос</th>')
    out += [f'<th class="run">{esc(run["label"].replace("corpus-", ""))}</th>' for run in runs]
    out.append("</tr></thead><tbody>")
    last = runs[-1] if runs else None
    for key, title, hint in CATEGORIES:
        group_cases = [c for c in cases if c["category"] == key]
        header = "".join(f'<td class="cat-rate">{fmt(m["categories"][key]["pass_rate"], "pass_rate")}</td>' for m in per_run)
        out.append(f'<tr class="cat"><th colspan="2">{esc(title)} <span>· {len(group_cases)} кейсов · {esc(hint)}</span></th>{header}</tr>')
        for case in group_cases:
            cells = []
            for run in runs:
                rows = [r for r in run["rows"] if r["case_id"] == case["id"]]
                passed = sum(r["passed"] for r in rows)
                tip = "; ".join(f"повтор {r['repeat']}: " + ", ".join(failed_checks(r)) for r in rows if not r["passed"]) or ("все проверки пройдены" if rows else "не запускался")
                label = f"{passed}/{len(rows)}" if rows else "·"
                cells.append(f'<td class="cell {status_class(passed, len(rows))}" data-tip="{esc(tip)}">{label}</td>')
            badges = f'<span class="badge {case["split"]}">{case["split"]}</span>'
            if case.get("persona") and case["persona"] != "anon":
                badges += f'<span class="badge persona">{esc(case["persona"])}</span>'
            out.append(f'<tr class="case" data-case="{esc(case["id"])}"><th>{esc(case["id"])}{badges}</th>'
                       f'<td class="q" title="{esc(case["question"])}">{esc(case["question"])}</td>{"".join(cells)}</tr>')
            out.append(f'<tr class="details" id="d-{esc(case["id"])}" hidden><td colspan="{2 + len(runs)}">{details(case, last)}</td></tr>')
    out.append("</tbody></table></div></section>")
    out.append(PAGE_TAIL)
    return "".join(out)


def details(case, run):
    expected = case["expected"]
    lines = [f'<div class="ref"><b>Эталон.</b> {esc(case.get("reference", ""))}</div>',
             f'<div class="meta">must_read: {esc(json.dumps(case.get("must_read", []), ensure_ascii=False))} · '
             f'clauses: {esc(json.dumps(expected.get("clauses", []), ensure_ascii=False))} · вердикт: {esc(expected.get("verdict", "—"))}</div>']
    if run is None:
        return "".join(lines)
    for row in sorted((r for r in run["rows"] if r["case_id"] == case["id"]), key=lambda r: r["repeat"]):
        d = row.get("diagnostics") or {}
        mark = "✓" if row["passed"] else "✗"
        verdicts = [p.get("verdict") for p in (row.get("answer") or {}).get("parts", [])]
        trail = f'открыл: {", ".join(d.get("opened", [])) or "—"} · инструменты: {", ".join(d.get("tools", []))}'
        fails = "".join(f"<li>{esc(f)}</li>" for f in failed_checks(row))
        lines.append(f'<div class="answer {"ok" if row["passed"] else "fail"}"><div class="head">{mark} {esc(run["label"])}, повтор {row["repeat"]} · '
                     f'{esc(row["status"])} · вердикт {esc(verdicts)} · прочитал нужное {fmt(d.get("read_recall"), "read_recall")} · {row["latency_s"]:.1f} с</div>'
                     f'<div class="trail">{esc(trail)}</div>{f"<ul>{fails}</ul>" if fails else ""}<pre>{esc(row.get("text") or row.get("error") or "")}</pre></div>')
    return "".join(lines)


PAGE_HEAD = """<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><title>Агент по корпусу ВСК — отчёт по версиям</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root { color-scheme: light; --surface:#ffffff; --plane:#f9f9f9; --ink:#191919; --ink2:#666666; --grid:#e7e7e7; --axis:#c2c2c2;
  --good:#0aac23; --warn:#fbb315; --bad:#dc3c3d; --ring:rgba(11,11,11,0.10); }
@media (prefers-color-scheme: dark) { :root { color-scheme: dark; --surface:#191919; --plane:#0b0b0b; --ink:#efefef; --ink2:#9c9c9c;
  --grid:#303030; --axis:#474747; --ring:rgba(255,255,255,0.10); } }
* { box-sizing: border-box; }
body { margin:0; padding:24px; background:var(--plane); color:var(--ink); font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:16px; margin:0 0 12px; }
.sub, .hint { color:var(--ink2); margin:0 0 16px; }
section { background:var(--surface); border:1px solid var(--ring); border-radius:10px; padding:16px 18px; margin:0 0 18px; }
.scroll { overflow-x:auto; }
table { border-collapse:collapse; font-variant-numeric:tabular-nums; }
th, td { padding:5px 8px; border-bottom:1px solid var(--grid); text-align:left; white-space:nowrap; }
.metrics td { text-align:right; } .metrics thead th { font-weight:600; color:var(--ink2); font-size:12px; white-space:normal; vertical-align:bottom; max-width:96px; }
.chart { width:100%; max-width:760px; height:auto; display:block; }
.chart .grid { stroke:var(--grid); stroke-width:1; } .chart .tick { fill:var(--ink2); font-size:11px; } .chart .end-label { fill:var(--ink); font-size:12px; }
.legend { display:flex; gap:16px; color:var(--ink2); font-size:12px; margin-bottom:6px; }
.legend i { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:6px; vertical-align:-1px; }
.grid-table .q { max-width:460px; overflow:hidden; text-overflow:ellipsis; color:var(--ink2); }
.grid-table th.run { font-size:12px; color:var(--ink2); text-align:center; }
.cat th { padding-top:16px; font-size:15px; } .cat th span { font-weight:400; color:var(--ink2); font-size:12px; }
.cat-rate { text-align:center; font-weight:600; padding-top:16px; }
.cell { text-align:center; font-size:12px; font-weight:600; color:#ffffff; border:2px solid var(--surface); border-radius:6px; min-width:44px; }
.cell.good { background:var(--good); } .cell.bad { background:var(--bad); } .cell.mixed { background:var(--warn); color:#0b0b0b; } .cell.none { color:var(--ink2); }
tr.case { cursor:pointer; } tr.case:hover th, tr.case:hover .q { background:var(--plane); }
.badge { display:inline-block; font-size:10px; font-weight:600; border-radius:4px; padding:0 5px; margin-left:6px; border:1px solid var(--ring); color:var(--ink2); }
.badge.holdout, .badge.fresh { color:var(--ink); border-color:var(--axis); }
.details td { white-space:normal; background:var(--plane); }
.ref { margin-bottom:6px; } .meta, .trail { color:var(--ink2); font-size:12px; margin-bottom:6px; word-break:break-all; }
.answer { border-left:3px solid var(--good); padding:4px 10px; margin:10px 0; } .answer.fail { border-left-color:var(--bad); }
.answer .head { font-weight:600; } .answer ul { margin:4px 0; padding-left:18px; color:var(--ink2); font-size:12px; }
pre { white-space:pre-wrap; font:13px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif; margin:6px 0 0; }
#tip { position:fixed; pointer-events:none; background:var(--surface); color:var(--ink); border:1px solid var(--ring); border-radius:6px;
  padding:6px 9px; font-size:12px; max-width:480px; box-shadow:0 4px 14px rgba(0,0,0,0.12); display:none; z-index:10; white-space:normal; }
</style></head><body>
<h1>Агент по корпусу ВСК — отчёт по версиям</h1>
"""

PAGE_TAIL = """<div id="tip"></div>
<script>
const tip = document.getElementById("tip");
document.addEventListener("pointermove", (event) => {
  const target = event.target.closest("[data-tip]");
  if (!target) { tip.style.display = "none"; return; }
  tip.textContent = target.dataset.tip;
  tip.style.display = "block";
  const x = Math.min(event.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
  tip.style.left = x + "px";
  tip.style.top = (event.clientY + 16) + "px";
});
document.querySelectorAll("tr.case").forEach((row) => row.addEventListener("click", () => {
  const details = document.getElementById("d-" + row.dataset.case);
  details.hidden = !details.hidden;
}));
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description="HTML-отчёт по прогонам corpus_agent")
    parser.add_argument("--tags", type=lambda s: s.split(","), default=None, help="теги прогонов через запятую; по умолчанию все")
    parser.add_argument("--out", default=REPORT_PATH)
    args = parser.parse_args()
    runs = load_runs(args.tags)
    Path(args.out).write_text(build(runs, load_cases(CORPUS_CASES_PATH)), encoding="utf-8")
    print(f"{args.out}: версий {len(runs)}")


if __name__ == "__main__":
    main()
