"""Таблица «программа × риск» в data/kb/programs.yaml: строится кодом из раздела I КИД по словарю рисков.

    python -m agents.intents.programs     перезаписать разделы programs и unparsed (словарь risks не меняется)

Перечень рисков КАСКО — текст раздела I после «По Правилам КАСКО:» (или «По Правилам 1:», если так в КИД названы
Правила КАСКО) до следующего «По Правилам» или конца раздела; в КИД только по Правилам КАСКО — текст после «Страховые риски:».
Перечень делится по «;», каждое название ищется в kid_names словаря точным совпадением после схлопывания пробелов.
Хоть одно название не нашлось — КИД уходит в unparsed: угадывания нет, бот по такой программе переводит на специалиста.
Исключения раздела II по Правилам КАСКО, которых нет у большинства КИД, пишутся в narrowed: строка с пометкой «применяется только
в отношении риска 4.1.1» — к этому риску, строка перечня без такой пометки («событие, в результате которого ТС признано полностью
погибшим») — ко всем рискам программы. По такому риску бот показывает их рядом с перечнем и не делает вывод «входит».
Строка раздела II, которую так не разобрать, или строка, которая не сверяется с файлом, — КИД уходит в unparsed.
Название программы — из каталога; если в тексте КИД оно же написано с пробелами («КАСКО T&L Стандарт» при «КАСКО T&LСтандарт»),
первым идёт написание КИД, название каталога остаётся вторым (для поиска в сообщении).
"""
import re

import yaml

from agents.intents.catalog import KB_DIR, Catalog, quote_problem

RULES_KEYS = {"171": "kasko", "172": "snpr", "173": "gap", "156": "sop", "168": "ns", "159": "spfr"}
KASKO_RULES = "171"
MAIN = {"kasko-klassika", "kasko-kompakt"}
RISKS_HEAD = "Страховые риски:"
NEXT_RULES_RE = re.compile(r"По Правилам")
SECTION_TITLE_RE = re.compile(r"^Раздел [IVX]+\.[^\n]*\n")
NAMED_RISK_RE = re.compile(r"риск(?:ом|ов|а|ам|и)?\s*:?\s*«")
NARROWED_RE = re.compile(r"в отношении риск(?:а|ов)\s+((?:4\.1\.\d+[\s,и]*)+)")
REFERENCE_RE = re.compile(r"^(?:Полный перечень исключений|Основания для отказа)")
ITEM_RE = re.compile(r"^[-•]\s*")


def collapse(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def program_id(kid):
    return kid.removeprefix("kid/").replace("@", "-")


def rules_of(doc):
    """{kasko: "171.6", snpr: "172.3", …} по номерам правил из meta.based_on; None — правила без ключа в RULES_KEYS."""
    rules = {}
    for basis in doc["meta"].get("based_on", []):
        key = RULES_KEYS.get(basis["number"].split(".")[0])
        if key is None:
            return None
        rules[key] = basis["number"]
    return rules


def kasko_heads(doc):
    """Заголовки перечня по Правилам КАСКО: «По Правилам КАСКО:» и названия, которыми КИД называет правила 171.x."""
    heads = ["По Правилам КАСКО:"]
    for basis in doc["meta"].get("based_on", []):
        alias = basis.get("alias") or ""
        if basis["number"].startswith(KASKO_RULES + ".") and alias.startswith("Правила "):
            heads.append("По Правилам " + alias.removeprefix("Правила ") + ":")
    return list(dict.fromkeys(heads))


def kasko_block(text, doc):
    """(цитата перечня с заголовком, перечень без заголовка) из текста раздела I; None — перечня по Правилам КАСКО нет."""
    for head in kasko_heads(doc):
        start = text.find(head)
        if start >= 0:
            rest = text[start + len(head):]
            end = NEXT_RULES_RE.search(rest)
            block = rest[:end.start()] if end else rest
            return collapse(head + " " + block), block
    based_on = doc["meta"].get("based_on", [])
    if len(based_on) == 1 and based_on[0]["number"].startswith(KASKO_RULES + ".") and "По Правилам" not in text and RISKS_HEAD in text:
        block = text[text.find(RISKS_HEAD) + len(RISKS_HEAD):]
        return collapse(RISKS_HEAD + " " + block), block
    return None


def risk_names(block):
    """Названия рисков перечня; пустое после «;» в конце перечня — не название."""
    names = [collapse(name).rstrip(".").strip() for name in block.split(";")]
    return [name for name in names if name]


def territory(corpus, kid):
    """Раздел III КИД без заголовка, если он дословно сверяется с файлом; иначе None."""
    clause = corpus.by_key.get(f"{kid}#III")
    if clause is None:
        return None
    quote = collapse(SECTION_TITLE_RE.sub("", clause["text"], count=1))
    source = corpus.source_text(f"{kid}#III")
    if not quote or (source is not None and quote_problem(quote, source)):
        return None
    return quote


def display_names(corpus, kid, title):
    """[написание КИД, название каталога], если в начале КИД название стоит с пробелами, которых нет в каталоге; иначе [название каталога]."""
    if not title:
        return []
    clause = corpus.by_key.get(f"{kid}#0")
    if clause is None:
        return [title]
    found = re.search(r"\s*".join(re.escape(ch) for ch in title.replace(" ", "")), clause["text"])
    name = collapse(found.group(0)) if found else title
    return [name, title] if name.count(" ") > title.count(" ") else [title]


def exclusion_lines(corpus, kid, doc):
    """Строки раздела II по Правилам КАСКО (без заголовка раздела, строка-продолжение склеена с предыдущей); None — блока по Правилам КАСКО нет."""
    clause = corpus.by_key.get(f"{kid}#II")
    if clause is None:
        return []
    text = SECTION_TITLE_RE.sub("", clause["text"], count=1)
    block = None
    for head in kasko_heads(doc):
        head = head.rstrip(":")
        start = text.find(head)
        if start >= 0:
            rest = text[start + len(head):].lstrip(": ")
            end = NEXT_RULES_RE.search(rest)
            block = rest[:end.start()] if end else rest
            break
    based_on = doc["meta"].get("based_on", [])
    if block is None and len(based_on) == 1 and based_on[0]["number"].startswith(KASKO_RULES + ".") and "По Правилам" not in text:
        block = text
    if block is None:
        return None
    lines = []
    for line in block.split("\n"):
        line = line.strip()
        if not line:
            continue
        if lines and lines[-1][-1:] not in (".", ";", ":"):
            lines[-1] = f"{lines[-1]} {line}"
        else:
            lines.append(line)
    return lines


def line_key(line):
    return re.sub(r"\W", "", line.lower())


def common_exclusions(corpus):
    """Строки раздела II по Правилам КАСКО, которые стоят больше чем у половины КИД: общие исключения, а не условия программы."""
    counts, blocks = {}, 0
    for kid, doc in corpus.docs.items():
        if doc["type"] != "kid":
            continue
        lines = exclusion_lines(corpus, kid, doc)
        if not lines:
            continue
        blocks += 1
        for key in {line_key(line) for line in lines}:
            counts[key] = counts.get(key, 0) + 1
    return {key for key, count in counts.items() if count * 2 > blocks}


def narrowed(corpus, kid, doc, risks, risks_by_clause, common):
    """Исключения раздела II КИД по Правилам КАСКО, которых нет у большинства КИД: {риск: [строки дословно]}.
    Строка с пометкой «в отношении риска 4.1.1» — к этому риску; строка перечня без пометки и без названия риска — ко всем рискам
    программы; строка, которая называет риск словами («…риском: «Дорожное происшествие…»»), — не разбирается (программа в unparsed).
    Ссылки на пункты Правил («Полный перечень исключений…», «Основания для отказа…») — не исключения.
    None — строку не разобрать, она не сверяется с файлом или пункт риска не в словаре (тогда программа не разбирается)."""
    lines = exclusion_lines(corpus, kid, doc)
    if lines is None:
        return None
    source = corpus.source_text(f"{kid}#II")
    result = {}
    for line in lines:
        if line_key(line) in common or REFERENCE_RE.match(line):
            continue
        found = NARROWED_RE.search(line)
        if found:
            numbers = re.findall(r"4\.1\.\d+", found.group(1))
            targets = [risks_by_clause.get(f"rules/171.6#{number}") for number in numbers]
        elif ITEM_RE.match(line) and NAMED_RISK_RE.search(line):
            return None
        elif ITEM_RE.match(line):
            targets = list(risks)
        else:
            return None
        if None in targets:
            return None
        quote = collapse(ITEM_RE.sub("", line)).rstrip(";.").strip()
        if source is not None and quote_problem(quote, source):
            return None
        for risk_id in targets:
            result.setdefault(risk_id, []).append(quote)
    return {risk_id: result[risk_id] for risk_id in [*risks, *result] if risk_id in result}


def build(catalog):
    """Разделы programs и unparsed по всем КИД каталога корпуса: {"programs": […], "unparsed": […]}."""
    corpus = catalog.corpus
    index = {collapse(name): risk_id for risk_id, risk in catalog.programs.risks.items() for name in risk.kid_names}
    risks_by_clause = {risk.clause: risk_id for risk_id, risk in catalog.programs.risks.items()}
    common = common_exclusions(corpus)
    programs, unparsed = [], []
    for kid, doc in corpus.docs.items():
        if doc["type"] != "kid":
            continue
        title = doc["meta"].get("program")
        rules = rules_of(doc)
        if rules is None:
            unparsed.append({"kid": kid, "program": title, "reason": "правила без ключа в RULES_KEYS"})
            continue
        if "kasko" not in rules:
            unparsed.append({"kid": kid, "program": title, "reason": "КИД не по Правилам КАСКО"})
            continue
        section = corpus.by_key.get(f"{kid}#I")
        found = kasko_block(section["text"], doc) if section else None
        if found is None or not risk_names(found[1]):
            unparsed.append({"kid": kid, "program": title, "reason": "в разделе I нет перечня рисков по Правилам КАСКО"})
            continue
        quote, block = found
        listed = risk_names(block)
        missing = [name for name in listed if name not in index]
        if missing:
            unparsed.append({"kid": kid, "program": title, "reason": "названия рисков нет в словаре", "names": missing})
            continue
        source = corpus.source_text(f"{kid}#I")
        problem = quote_problem(quote, source) if source is not None else None
        if problem:
            unparsed.append({"kid": kid, "program": title, "reason": f"risks_quote не сверяется с файлом КИД: {problem}"})
            continue
        program = {
            "id": program_id(kid), "kid": kid, "names": display_names(corpus, kid, title), "rules": rules,
            "risks": list(dict.fromkeys(index[name] for name in listed)), "risks_quote": quote,
        }
        territory_quote = territory(corpus, kid)
        if territory_quote:
            program["territory_quote"] = territory_quote
        limits = narrowed(corpus, kid, doc, program["risks"], risks_by_clause, common)
        if limits is None:
            unparsed.append({"kid": kid, "program": title, "reason": "исключения раздела II по Правилам КАСКО не разобраны"})
            continue
        if limits:
            program["narrowed"] = limits
        program["source"] = corpus.doc_sha(kid)
        if program["id"] in MAIN:
            program["main"] = True
        programs.append(program)
    return {"programs": programs, "unparsed": unparsed}


def write(result, path):
    """Перезаписать разделы programs и unparsed, оставив всё до них (шапку и словарь risks) как есть."""
    text = path.read_text(encoding="utf-8")
    head = re.split(r"(?m)^(?:programs|unparsed):", text, maxsplit=1)[0]
    body = yaml.safe_dump(result, allow_unicode=True, sort_keys=False, width=1000, default_flow_style=None)
    path.write_text(head.rstrip() + "\n\n" + body, encoding="utf-8")


def main():
    catalog = Catalog()
    result = build(catalog)
    write(result, KB_DIR / "programs.yaml")
    reasons = {}
    for entry in result["unparsed"]:
        key = entry["reason"].split(":")[0]
        reasons[key] = reasons.get(key, 0) + 1
    print(f"программ: {len(result['programs'])}, unparsed: {len(result['unparsed'])}")
    for reason, count in reasons.items():
        print(f"  {reason}: {count}")


if __name__ == "__main__":
    main()
