import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from corpus.build import OUT_DIR, apply_text_fixes, clause_family_key, Document, render_rows
from corpus.diff import diff_facts
from corpus.facts import find_facts, substitute
from corpus.meta import clause_refs, doc_type, kid_based_on, kid_program, rules_meta, rules_version
from corpus.pack import FileEntry, TextFix, load_pack, rule_numbers, select_files
from corpus.pdf import fill_merged, join_fractions, join_lines, paragraphs, repeated_edge_lines, strip_editorial, table_rows, vocabulary
from corpus.structure import plausible_next, segment


def facts_of(text):
    return [(f.kind, f.value, f.unit, f.qualifier) for f in find_facts(text)]


def test_money_with_words_scale_and_range():
    assert facts_of("франшиза 15 000 (пятнадцать тысяч) рублей") == [("money", 15000, "RUB", None)]
    assert facts_of("лимит 400 тыс. руб. и 1,5 млн ₽") == [("money", 400000, "RUB", None), ("money", 1500000, "RUB", None)]
    assert facts_of("от 100 000 до 1 500 000 рублей") == [("money", 100000, "RUB", "min"), ("money", 1500000, "RUB", "max")]


def test_durations_and_qualifiers():
    text = "Не позднее 2 рабочих дней с момента события и не более 30 дней по риску несчастный случай; лица старше 18 лет"
    assert facts_of(text) == [
        ("duration", 2, "working_day", "max"),
        ("duration", 30, "day", "max"),
        ("duration", 18, "year", "min"),
    ]


def test_durations_in_words_and_lengths():
    text = "не позднее одного месяца с даты уведомления; в течение пятнадцати рабочих дней; 5 (пяти) рабочих дней; длиной до 5 см и менее 5 мм"
    assert facts_of(text) == [
        ("duration", 1, "month", "max"),
        ("duration", 15, "working_day", "max"),
        ("duration", 5, "working_day", None),
        ("length", 5, "cm", "max"),
        ("length", 5, "mm", "max"),
    ]


def test_years_clause_numbers_and_zero_hours_are_not_facts():
    assert facts_of("2.1.52. Термин введён в 2023 года с 00 часов") == []


def test_dates_and_act_dates():
    text = "Указанием Банка России от 20 ноября 2015 года № 3854-У; введены в действие 22.01.2025"
    assert facts_of(text) == [("date", "2015-11-20", None, "act"), ("date", "2025-01-22", None, None)]


def test_percent():
    assert facts_of("не более 10% от страховой суммы и 12,5 процентов") == [("percent", 10, "%", "max"), ("percent", 12.5, "%", None)]


def test_substitute_replaces_value_in_place():
    text = "Возврат премии в течение 14 календарных дней."
    fact = find_facts(text)[0]
    record = {"id": "f1", "start": fact.start, "end": fact.end}
    assert substitute(text, [record], {"f1": "30 календарных дней"}) == "Возврат премии в течение 30 календарных дней."


def test_plausible_next():
    assert plausible_next((4, 1), (4, 2))
    assert plausible_next((4, 1), (4, 1, 1))
    assert plausible_next((4, 2, 3), (5,))
    assert plausible_next((4, 2, 3), (5, 1))
    assert not plausible_next((9, 35), (12, 1))
    assert not plausible_next((4, 2), (4, 1))


def para(*texts):
    return [(t, 1, "text") for t in texts]


def test_segment_rejects_amounts_and_cross_references():
    clauses = segment(para(
        "1. ОБЩИЕ ПОЛОЖЕНИЯ",
        "1.1. Срок выплаты:",
        "10. рабочих дней со дня получения документов",
        "11.1 Закона об ОСАГО применяется к европротоколу",
        "1.2. Следующий пункт",
    ))
    assert [c.id for c in clauses] == ["1", "1.1", "1.2"]
    assert "11.1 Закона" in clauses[1].text


def test_segment_recovers_out_of_order_clause():
    clauses = segment(para("1. РИСКИ", "1.1. Исключения", "1.1.1. Первое", "1.2. Другое", "1.2.1. Пункт", "1.1.2. Пропущенное вёрсткой", "1.2.2. Дальше"))
    assert [c.id for c in clauses] == ["1", "1.1", "1.1.1", "1.2", "1.2.1", "1.1.2", "1.2.2"]
    assert next(c for c in clauses if c.id == "1.1.2").parent == "1.1"


def test_segment_splits_combined_rules_by_page_headers():
    paragraphs_ = [
        ("Правила комбинированного страхования автотранспортных средств №171.5 от 31.03.2023 | стр. 1", 1, "header"),
        ("1. ОБЩИЕ ПОЛОЖЕНИЯ", 1, "text"),
        ("1.1. Текст", 1, "text"),
        ("2. ПРОЧЕЕ", 1, "text"),
        ("Правила страхования непредвиденных расходов владельцев транспортных средств №172.3 от 31.03.2023 | стр. 1", 2, "header"),
        ("1. ОБЩИЕ ПОЛОЖЕНИЯ", 2, "text"),
        ("1.1. Текст второй части", 2, "text"),
        ("Приложение № 1 к Правилам страхования № 172.3", 3, "text"),
        ("1. ТАРИФЫ", 3, "text"),
    ]
    ids = [c.id for c in segment(paragraphs_)]
    assert ids == ["r171.5/1", "r171.5/1.1", "r171.5/2", "r172.3/1", "r172.3/1.1", "r172.3/app1/title", "r172.3/app1/1"]


def test_segment_law_articles():
    clauses = segment(para("Глава I. ОБЩИЕ ПОЛОЖЕНИЯ", "Статья 12. Порядок выплаты", "1. Потерпевший вправе", "2. Второй", "Глава II. ДРУГОЕ"))
    assert [c.id for c in clauses] == ["глI", "st12/title", "st12/1", "st12/2", "глII"]


def test_long_article_heading_with_body_opens_article():
    body = "Статья 7. Страховая сумма (в ред. закона) Страховая сумма, в пределах которой страховщик обязуется возместить вред, составляет " + "очень длинный текст " * 20
    clauses = segment(para("Статья 6. Объект", "1. Первое", body))
    assert [c.id for c in clauses] == ["st6/title", "st6/1", "st7/title"]


def test_paragraphs_join_hyphenation_and_drop_running_headers():
    words = ["Водитель", "Пассажир", "Страхователь", "Выгодоприобретатель"]
    page = lambda n: [[f"Правила № 171.6 комбинированного страхования | стр. {n}"], [f"2.1.{n}. {words[n - 1]} застрахованного ТС (да-", f"лее — «{words[n - 1]}»)."]]
    pages = [page(n) for n in range(1, 5)]
    assert repeated_edge_lines(pages)
    texts = [t for t, _, kind in paragraphs(pages) if kind == "text"]
    assert texts[0] == "2.1.1. Водитель застрахованного ТС (далее — «Водитель»)."
    assert join_lines("Северо-", "Западный") == "Северо-Западный"


def test_stacked_fraction_keeps_denominator():
    assert join_fractions(["ДП = (П2 − П1) × М ,", "12", "где:"]) == ["ДП = (П2 − П1) × М / 12,", "где:"]
    assert join_fractions(["Итого по разделу,", "12"]) == ["Итого по разделу,", "12"]
    assert join_fractions(["Сумма = премия", "12"]) == ["Сумма = премия", "12"]


def test_line_join_keeps_hyphen_of_compound_words_only():
    known = vocabulary(["о дорожно-транспортном происшествии из-за", "страхова-ния", "договор страхования"])
    assert join_lines("в результате дорожно-", "транспортного происшествия", known) == "в результате дорожно-транспортного происшествия"
    assert join_lines("из-", "за дождя", known) == "из-за дождя"
    assert join_lines("договор страхова-", "ния", known) == "договор страхования"
    assert join_lines("договор страхо-", "вания", known) == "договор страхования"
    assert join_lines("в результате дорожно-", "транспортного") == "в результате дорожнотранспортного"
    pages = [[["Страхование при дорожно-транспортном происшествии и при дорожно-", "транспортном происшествии за рубежом."]]]
    assert paragraphs(pages)[0][0] == "Страхование при дорожно-транспортном происшествии и при дорожно-транспортном происшествии за рубежом."


def test_strip_editorial_insertions_of_law():
    text = (
        "4. Страховщик вправе (в ред. Федерального закона от 01.05.2019 N 88-ФЗ) потребовать.\n"
        "(п. 4 введен Федеральным законом от 21.07.2014 N 223-ФЗ; в ред. Федерального закона от 28.03.2017 N 49-ФЗ)\n"
        "КонсультантПлюс: примечание.\nБланки, изготовленные до 01.10.2024, могут использоваться до 01.01.2025.\n"
        "абзац второй (пп. \"г\" в ред. Указания Банка России от 10.06.2026 N 7368-У);\n"
        "(далее - Федеральный закон N 40-ФЗ) остаётся"
    )
    assert strip_editorial(text) == "4. Страховщик вправе потребовать.\nабзац второй;\n(далее - Федеральный закон N 40-ФЗ) остаётся"


def test_segment_drops_own_heading_repeated_on_next_page():
    heading = "1.1. «Природные и техногенные факторы» («ПТФ»)."
    clauses = segment([
        ("1. РИСКИ", 6, "text"),
        (heading, 6, "text"),
        ("• удар молнии;", 6, "text"),
        (heading, 7, "text"),
        ("• воздействие животных.", 7, "text"),
    ])
    assert [c.id for c in clauses] == ["1", "1.1"]
    assert clauses[-1].text == heading + "\n• удар молнии;\n• воздействие животных."
    assert clauses[-1].page_end == 7
    same_page = segment([("1. РИСКИ", 6, "text"), ("1.1. Заголовок", 6, "text"), ("1.1. Заголовок", 6, "text")])
    assert same_page[-1].text.count("1.1. Заголовок") == 2
    parent = segment([("1. РИСКИ", 8, "text"), ("1.1. «ПНПС».", 8, "text"), ("1.1.1. Повреждение по рискам:", 8, "text"), ("1.1. «ПНПС».", 9, "text"), ("• не более одного раза.", 9, "text")])
    assert parent[-1].text == "1.1.1. Повреждение по рискам:\n• не более одного раза."


def test_segment_lettered_clauses_open_inside_their_parent():
    clauses = segment(para(
        "1. РИСКИ", "1.1. Риски:", "1.1.1. «ПДТЛ».", "1.1.1.А. Не является страховым случаем:", "1.1.1.А.1. Повреждение капота.",
        "1.1.2. «Мошенничество».", "При этом:", "1.1.А. События по п. 1.1.Б. оформлены органами.", "1.1.Б. Не являются страховыми случаями.",
        "1.1.Б. Повтор номера.", "1.2. Исключения", "1.3.А. Без родителя", "2. ПРОЧЕЕ", "2.А. Общее условие.",
    ))
    assert [(c.id, c.parent) for c in clauses] == [
        ("1", None), ("1.1", "1"), ("1.1.1", "1.1"), ("1.1.1.А", "1.1.1"), ("1.1.1.А.1", "1.1.1.А"), ("1.1.2", "1.1"),
        ("1.1.А", "1.1"), ("1.1.Б", "1.1"), ("1.2", "1"), ("2", None), ("2.А", "2"),
    ]
    texts = {c.id: c.text for c in clauses}
    assert texts["1.1.2"] == "1.1.2. «Мошенничество».\nПри этом:"
    assert texts["1.1.А"] == "1.1.А. События по п. 1.1.Б. оформлены органами."
    assert texts["1.1.Б"].endswith("\n1.1.Б. Повтор номера.")
    assert texts["1.2"].endswith("\n1.3.А. Без родителя")


def test_paragraphs_split_at_lettered_clause_numbers():
    pages = [[["4.А. События оформлены органами. 4.Б. Ссылка в строке.", "4.Б. Не являются страховыми случаями.", "4.В соответствии с договором."]]]
    texts = [t for t, _, kind in paragraphs(pages) if kind == "text"]
    assert texts == ["4.А. События оформлены органами. 4.Б. Ссылка в строке.", "4.Б. Не являются страховыми случаями. 4.В соответствии с договором."]


def test_text_fixes_apply_and_fail_when_stale():
    fix = TextFix(find="сдаты заключения", replace="с даты заключения", note="опечатка в файле")
    assert apply_text_fixes(para("прошло сдаты заключения"), [fix], "x") == para("прошло с даты заключения")
    with pytest.raises(ValueError):
        apply_text_fixes(para("другой текст"), [fix], "x")
    assert load_pack().text_fixes["055c5e4d"][0].replace == "с даты заключения"


def fake_table(rows, texts):
    return SimpleNamespace(
        extract=lambda: texts,
        rows=[SimpleNamespace(bbox=(0, top, 100, bottom), cells=cells) for (top, bottom), cells in rows],
    )


def test_table_rows_repeat_vertically_merged_cell():
    table = fake_table(
        [
            ((0, 10), [(0, 0, 100, 10), None]),
            ((10, 20), [(0, 10, 50, 20), (50, 10, 100, 40)]),
            ((20, 30), [(0, 20, 50, 30), None]),
            ((30, 40), [(0, 30, 50, 40), None]),
            ((40, 50), [(0, 40, 100, 50), None]),
        ],
        [["Раздел V. ВОЗВРАТ", None], ["Отказ в течение 14 дней", "100% от стра-\nховой премии"], ["Погашение кредита", None], ["Иное", None], ["В иных случаях не возвращается.", None]],
    )
    rows = table_rows(table)
    assert rows == [
        ["Раздел V. ВОЗВРАТ"], ["Отказ в течение 14 дней", "100% от страховой премии"], ["Погашение кредита", "100% от страховой премии"],
        ["Иное", "100% от страховой премии"], ["В иных случаях не возвращается."],
    ]
    assert table_rows(table, repeat=False)[2] == ["Погашение кредита"]
    assert render_rows([["Основание", "Сумма"], *rows[1:4], rows[4]]).split("\n") == [
        "| Основание | Сумма |", "| --- | --- |", "| Отказ в течение 14 дней | 100% от страховой премии |",
        "| Погашение кредита | 100% от страховой премии |", "| Иное | 100% от страховой премии |", "В иных случаях не возвращается.",
    ]


def test_fill_merged_repeats_only_vertical_numbers():
    table = [["Tб", "Европа", "РФ"], ["A", "4,08", "3,91"], ["B", "4,78", None], ["C", None, None]]
    assert fill_merged(table) == [["Tб", "Европа", "РФ"], ["A", "4,08", "3,91"], ["B", "4,78", "3,91"], ["C", "4,78", "3,91"]]
    assert fill_merged([["", "Класс", None], ["A", None, "Городские"]]) == [["", "Класс", ""], ["A", "", "Городские"]]


def test_rule_numbers_and_version():
    assert rule_numbers("Правила 171.5 +172.3 + 173.3 Комбинированное страхование") == ["171.5", "172.3", "173.3"]
    assert rule_numbers("Правила № 171.1 ... от 27.10.2016") == ["171.1"]
    assert rules_version("Правила № 173 страхования … 173.2 от 14.02.2020", "") == ["173.2"]
    assert rules_version("Правила № 159/5 Страхования", "") == ["159.5"]


def test_doc_types():
    assert doc_type("Ключевой информационный документ об условиях договора КАСКО Компакт") == "kid"
    assert doc_type("Тарифные ставки по добровольному страхованию") == "tariff"
    assert doc_type("Правила проведения акции «Бонусные опции»") == "promo"
    assert doc_type("Правила № 171.6 Комбинированного страхования") == "rules"
    assert doc_type("Извещение о дорожно-транспортном происшествии (образец)") == "form"


def test_kid_based_on_and_clause_refs():
    head = ("КАСКО Компакт подготовлен на основании Правил комбинированного страхования автотранспортных средств "
            "№171.6 от 20.12.2024 (далее – Правила КАСКО); Правил страхования непредвиденных расходов №172.3 от 31.03.2023 (далее – Правила СНПР).")
    based_on = kid_based_on(head)
    assert based_on == [
        {"number": "171.6", "date": "2024-12-20", "alias": "Правила КАСКО"},
        {"number": "172.3", "date": "2023-03-31", "alias": "Правила СНПР"},
    ]
    text = "Исключения указаны в пунктах 4.2, 4.3.3 Правил КАСКО. По Правилам НСиБ: В соответствии с пунктами 6.4.1 - 6.4.3."
    refs = clause_refs(text, {"КАСКО": "171.6", "НСиБ": "168"})
    assert [(r["number"], r["clauses"]) for r in refs] == [("171.6", ["4.2", "4.3.3"]), ("168", ["6.4.1", "6.4.3"])]
    assert kid_program("Ключевой информационный документ об условиях договора добровольного страхования «Медицинская помощь при ДТП ВИП»") == "Медицинская помощь при ДТП ВИП"


def test_rules_meta_from_title_page():
    head = "УТВЕРЖДЕНЫ приказом САО «ВСК» от 20 декабря 2024 года № 00-104 /900-ОД Введены в действие 22 января 2025 года"
    assert rules_meta(head) == {"approved_at": "2024-12-20", "effective_from": "2025-01-22", "order": "00-104/900-ОД"}


def test_pack_selection_rules():
    pack = load_pack()
    entry = lambda title, sections, sources=(): FileEntry("a" * 64, Path("x.pdf"), title, list(sources), sections)
    files = [
        entry("Правила № 172.1 страхования непредвиденных расходов", ["pravila-i-tarify:archive"]),
        entry("Правила № 168 добровольного страхования (по программе «Спортсмен»)", ["pravila-i-tarify:pravila"]),
        entry("Правила № 159/5 Страхования предпринимательских рисков", ["pravila-i-tarify:pravila"]),
        entry("Правила № 159/4 Страхования предпринимательских рисков", ["pravila-i-tarify:archive"]),
        entry("Правила № 12/7 страхования каско водных судов", ["pravila-i-tarify:pravila"]),
        entry("Размеры базовых тарифных ставок", ["pravila-i-tarify:tarifi"]),
    ]
    for i, f in enumerate(files):
        f.sha = str(i) * 64
    heads = {files[5].sha: "Приложение № 1 к Правилам комбинированного страхования автотранспортных средств № 171"}
    chosen = {f.title: sorted(f.products) for f in select_files(pack, files, lambda e: heads.get(e.sha, ""))}
    assert chosen == {
        "Правила № 172.1 страхования непредвиденных расходов": ["snpr"],
        "Правила № 159/5 Страхования предпринимательских рисков": ["finrisk"],
        "Размеры базовых тарифных ставок": ["kasko"],
    }


def test_clause_family_key_aligns_editions():
    single = Document("rules/171.6", "rules", "", [], [], meta={"family": "rules/171"})
    combined = Document("rules/171.5+172.3", "rules", "", [], [], meta={"family": "rules/171"})
    assert clause_family_key(single, "4.2.1") == "rules/171#4.2.1"
    assert clause_family_key(combined, "r172.3/4.1") == "rules/172#4.1"


def test_diff_facts():
    facts = [
        {"doc_id": "a", "key": "k1", "value": 14}, {"doc_id": "b", "key": "k1", "value": 30},
        {"doc_id": "a", "key": "k2", "value": 1}, {"doc_id": "b", "key": "k3", "value": 2},
    ]
    result = diff_facts(facts, "a", "b")
    assert [(o["value"], n["value"]) for o, n in result["changed"]] == [(14, 30)]
    assert [f["key"] for f in result["removed"]] == ["k2"] and [f["key"] for f in result["added"]] == ["k3"]


built = pytest.mark.skipif(not (OUT_DIR / "catalog.json").exists(), reason="корпус не собран: python main.py corpus")


def read_jsonl(name):
    with open(OUT_DIR / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@built
def test_built_facts_point_to_their_text():
    clauses = {(c["doc_id"], c["id"]): c["text"] for c in read_jsonl("clauses.jsonl")}
    for fact in read_jsonl("facts.jsonl"):
        assert clauses[(fact["doc_id"], fact["clause_id"])][fact["start"]:fact["end"]] == fact["raw"], fact["id"]


@built
def test_built_catalog_is_consistent():
    catalog = json.loads((OUT_DIR / "catalog.json").read_text(encoding="utf-8"))
    ids = [d["id"] for d in catalog["documents"]]
    assert len(ids) == len(set(ids))
    for relation in read_jsonl("relations.jsonl"):
        assert relation["source"] in ids and relation["target"] in ids
    for doc_id in ids:
        assert (OUT_DIR / "docs" / f"{doc_id}.md").exists()
    latest = defaultdict(int)
    for family in catalog["families"]:
        latest[family["id"]] = sum(v["latest"] for v in family["versions"])
    assert set(latest.values()) == {1}
    by_id = {d["id"]: d for d in catalog["documents"]}
    assert by_id["rules/171.6"]["meta"]["latest_in_family"]
    assert by_id["kid/kasko-kompakt"]["meta"]["based_on"][0]["number"] == "171.6"


@built
def test_built_kid_citations_resolve():
    cites = [r for r in read_jsonl("relations.jsonl") if r["type"] == "cites"]
    found = sum(len(r["clauses"]) for r in cites)
    missing = sum(len(r["missing"]) for r in cites)
    assert found > 1000 and missing / (found + missing) < 0.02


def built_clauses(*refs):
    wanted = set(refs)
    return {f"{c['doc_id']}#{c['id']}": c["text"] for c in read_jsonl("clauses.jsonl") if f"{c['doc_id']}#{c['id']}" in wanted}


@built
def test_built_extraction_fixes():
    texts = built_clauses("rules/171.6#5.8", "rules/171.6#6.20.12", "rules/171.6#4.1.4", "kid/kasko-klassika#V")
    assert "ДП = (П2 − П1) × М / 12, где:" in texts["rules/171.6#5.8"]
    assert "с даты заключения договора страхования до даты отказа" in texts["rules/171.6#6.20.12"] and "сдаты" not in texts["rules/171.6#6.20.12"]
    assert texts["rules/171.6#4.1.4"].count("«Природные и техногенные факторы»") == 1
    assert "| Полное (досрочное) погашение кредита (займа), в обеспечение которого заключен договор добровольного страхования " \
        "| 100% от страховой премии за вычетом части страховой премии" in texts["kid/kasko-klassika#V"]


@built
def test_built_lettered_clauses_of_rules_171_6():
    texts = built_clauses("rules/171.6#4.1.10", "rules/171.6#4.1.А", "rules/171.6#4.1.Б", "rules/171.6#4.1.В", "rules/171.6#4.1.Г",
                          "rules/171.6#4.1.5", "rules/171.6#4.1.5.А", "rules/171.5#4.Б")
    assert len(texts) == 8
    assert texts["rules/171.6#4.1.10"].endswith("(по обстоятельствам, предусмотренным настоящим риском).\nПри этом:")
    assert texts["rules/171.6#4.1.А"].startswith("4.1.А. События, предусмотренные перечисленными рисками (кроме риска 4.1.8. «ПНПС»")
    assert texts["rules/171.6#4.1.Б"].startswith("4.1.Б. Не являются страховыми случаями по рискам")
    assert texts["rules/171.6#4.1.Б"].endswith("бродов, ледовых переправ и зимников, обозначенных соответствующими знаками.")
    assert "4.1.5.А" not in texts["rules/171.6#4.1.5"]
    parents = {f"{c['doc_id']}#{c['id']}": c["parent"] for c in read_jsonl("clauses.jsonl") if c["doc_id"] == "rules/171.6"}
    assert [parents[f"rules/171.6#4.1.{x}"] for x in "АБВГ"] == ["4.1"] * 4
    assert parents["rules/171.6#4.1.5.А.1"] == "4.1.5.А"


@built
def test_built_law_without_editorial_insertions_and_merged_compounds():
    for clause in read_jsonl("clauses.jsonl"):
        if clause["doc_id"] in ("law/40-fz", "regulation/837-p"):
            assert "(в ред." not in clause["text"] and "КонсультантПлюс: примечание" not in clause["text"], clause["id"]
            assert "дорожнотранспорт" not in clause["text"].lower(), clause["id"]


@built
def test_built_kid_premium_tables_come_from_pdfplumber():
    catalog = json.loads((OUT_DIR / "catalog.json").read_text(encoding="utf-8"))
    kids = [d for d in catalog["documents"] if d["type"] == "kid" and d["source"]["extraction"].startswith("text")]
    assert kids and all(d["meta"]["premium_table"] == "pdfplumber" for d in kids)
