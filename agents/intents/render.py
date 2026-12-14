"""Сборка ответа из типизированных частей и проверка перед отправкой (plans/v2-architecture.md, шаги 6–7).

Часть — фиксированная рамка, блок утверждённой карточки, поле договора, результат вычисления или строка источника.
Один и тот же набор (интент, слоты, программа, запись клиента, дата) всегда даёт один и тот же текст.
"""
import re
from dataclasses import dataclass, field
from datetime import date
from types import SimpleNamespace

from agents.intents.catalog import contains_phrase, numbers, quote_pattern
from agents.schema import source_lines

CHECKED_KINDS = {"header", "frame", "field", "lead", "calc", "contested", "outcome"}
GAP_BEFORE = {"field", "lead", "label", "contested", "source_head", "outcome"}
PROGRAM_QUOTES = {"I": "risks_quote", "III": "territory_quote"}


@dataclass
class Part:
    """kind: header | frame | field | lead | label | quote | calc | contested | outcome | source_head | source | frame_gap.
    numbers — числа, которые часть вносит из базы клиента или вычисления (поля договора, дни, величина из сообщения)."""
    kind: str
    text: str
    numbers: tuple = ()
    refs: tuple = ()


@dataclass
class Rendered:
    parts: list = field(default_factory=list)
    refs: list = field(default_factory=list)
    handoff: bool = False
    verdict: str | None = None

    def text(self):
        """Части по строкам; пустая строка — перед новым смысловым куском: поля договора, выдержкой, источниками, вторым интентом."""
        lines, previous = [], None
        for part in self.parts:
            if part.kind == "frame_gap":
                previous = None
                if lines:
                    lines.append("")
                continue
            gap = previous is not None and (
                previous == "header" or part.kind in GAP_BEFORE or (part.kind == "frame" and previous in ("quote", "calc", "contested"))
            )
            if (part.kind == "label" and previous == "lead") or (part.kind == previous == "outcome"):
                gap = False
            if gap:
                lines.append("")
            lines.append(part.text)
            previous = part.kind
        return "\n".join(lines).strip()


def ru_date(value):
    return value.strftime("%d.%m.%Y") if isinstance(value, date) else str(value)


def money(amount):
    return f"{amount:,}".replace(",", " ") + " ₽"


class Renderer:
    def __init__(self, catalog):
        self.catalog = catalog
        self.texts = catalog.texts
        self.corpus = catalog.corpus

    def t(self, section, name, **values):
        return self.texts[section][name].format(**values)

    def doc_label(self, ref):
        """Подпись выдержки: «Правила № 171.6, п. 11.3.1», «КИД «КАСКО Компакт», Раздел I. …», «КАСКО: частые вопросы, раздел «…»»."""
        source = self.corpus.source(ref)
        doc = self.corpus.docs[ref.split("#")[0]]
        labels = self.texts.get("doc_labels") or {}
        if doc["id"] in labels:
            name = labels[doc["id"]]
        elif doc["type"] == "rules":
            name = f"Правила № {doc['meta']['version'][0]}"
        elif doc["type"] == "kid":
            name = f"КИД «{doc['meta'].get('program') or doc['title']}»"
        else:
            name = doc["title"]
        return f"{name}, {source['place']}" if source["place"] else name

    # --- поля договора ---

    def field_value(self, contract, name):
        codes = self.texts["codes"]
        if name == "term":
            return self.t("fields", "term", start=ru_date(contract.start), end=ru_date(contract.end))
        value = getattr(contract, name, None)
        if name == "program":
            program = self.catalog.programs.by_id(value) if value else None
            value = program.names[0] if program else None
        elif name in ("status", "territory", "payment_form", "beneficiary"):
            value = codes[name].get(value) if value is not None else None
        elif name == "credit":
            value = codes["credit"].get(value) if value is not None else None
        elif name == "concluded_at":
            value = ru_date(value)
        elif name == "car":
            value = f"{value.model}, {value.year}" if value else None
        elif name == "sum_insured":
            value = money(value) if value is not None else None
        elif name == "deductible":
            if contract.product != "kasko":
                return None
            value = codes["deductible"]["none"] if value is None else codes["deductible"][value.kind].format(
                amount=money(value.amount), risk=self.risk_title(value.risk))
        elif name == "risks":
            value = "; ".join(self.risk_title(r) for r in value) if value else None
        elif name == "drivers":
            value = ", ".join(value) if value else None
        if value in (None, ""):
            return None
        return self.t("fields", name, value=value)

    def risk_title(self, risk_id):
        risk = self.catalog.programs.risks.get(risk_id)
        return risk.title if risk else risk_id

    def kasko_program(self, contract):
        """Программа договора КАСКО из таблицы программ; None — договор не КАСКО, программы нет в таблице или её КИД изменился
        после построения таблицы (тогда выдержки программы не показываются: остаётся общая выдержка карточки)."""
        if contract is None or contract.product != "kasko" or not contract.program:
            return None
        program = self.catalog.programs.by_id(contract.program)
        if program is None or program.source != self.corpus.doc_sha(program.kid):
            return None
        return program

    def contract_names(self, contract, names):
        """Поля договора для строки. У договора КАСКО с программой из таблицы вместо кода территории — программа:
        территорию показывает выдержка раздела III КИД этой программы (код базы «Российская Федерация» шире её)."""
        program = self.kasko_program(contract)
        if program is None or not program.territory_quote:
            return names
        return list(dict.fromkeys("program" if n == "territory" else n for n in names))

    def contract_part(self, contract, names):
        values = [v for v in (self.field_value(contract, n) for n in self.contract_names(contract, names)) if v]
        if not values:
            return None
        text = self.t("frame", "contract_intro", number=contract.number, fields="; ".join(values))
        return Part("field", text, numbers=tuple(numbers(text)))

    # --- ответ по карточке ---

    def header(self, intent_id):
        return Part("header", self.t("frame", "header", question=self.catalog.intents[intent_id]["question"]))

    def blocks(self, blocks, rendered, calcs=None):
        """Подпись и выдержка на блок. Блок того же пункта и уточнения, что предыдущий, без связки и вычислений между ними —
        продолжение выдержки: подпись не повторяется, цитата остаётся отдельной частью."""
        previous = None
        for i, block in enumerate(blocks):
            if block.lead:
                rendered.parts.append(Part("lead", block.lead))
            if block.lead or (block.ref, block.scope) != previous:
                label = self.doc_label(block.ref)
                if block.scope:
                    label = f"{label} — {block.scope}"
                rendered.parts.append(Part("label", f"{label}:", refs=(block.ref,)))
            elif not self.follows(blocks[i - 1], block):
                rendered.parts.append(Part("frame", self.t("frame", "gap")))
            rendered.parts.append(Part("quote", f"«{block.quote}»", refs=(block.ref,)))
            rendered.refs.append(block.ref)
            extra = (calcs or {}).get(i, [])
            rendered.parts += extra
            previous = None if extra else (block.ref, block.scope)

    def follows(self, first, second):
        """Выдержка second идёт в источнике сразу за first (между ними только пробелы); иначе между ними пропуск."""
        source = self.corpus.source_text(first.ref)
        if source is None:
            return False
        before = re.search(quote_pattern(first.quote), source)
        after = re.compile(quote_pattern(second.quote)).search(source, before.end()) if before else None
        return bool(after) and not source[before.end():after.start()].strip()

    def program_blocks(self, blocks, program):
        """Выдержка раздела КИД из карточки (раздел I или III) — по КИД программы клиента, если у программы в таблице есть эта выдержка."""
        if program is None:
            return list(blocks)
        result = []
        for block in blocks:
            doc_id, _, section = block.ref.partition("#")
            field = PROGRAM_QUOTES.get(section) if (self.corpus.docs.get(doc_id) or {}).get("type") == "kid" else None
            quote = getattr(program, field) if field else None
            result.append(block.model_copy(update={"ref": f"{program.kid}#{section}", "quote": quote, "lead": None}) if quote else block)
        return result

    def territory_parts(self, program, rendered):
        ref = f"{program.kid}#III"
        rendered.parts.append(Part("label", self.t("frame", "territory_head", program=program.names[0]), refs=(ref,)))
        rendered.parts.append(Part("quote", f"«{program.territory_quote}»", refs=(ref,)))
        rendered.refs.append(ref)

    def no_contract_part(self, typed, product):
        """Строка вместо данных договора: не вошёл — войти в личный кабинет; вошёл без договоров; договоры есть, но не этого продукта."""
        if typed is None:
            return Part("frame", self.t("frame", "personal_login"))
        if not typed.contracts:
            return Part("outcome", self.t("outcomes", "no_contracts"))
        return Part("outcome", self.t("outcomes", "no_contract_product", product=self.texts["codes"]["product"][product]))

    def calc_parts(self, card, contract, quantities, today):
        """Вычисления рядом с цитатой порога: дни с даты заключения договора и сравнение величины из сообщения с порогом карточки."""
        result = {}
        for calc in card.calc:
            value = card.value(calc.value)
            limit = int(value.value) if float(value.value).is_integer() else value.value
            if calc.kind == "days_since_concluded":
                if contract is None or today is None:
                    continue
                days = (today - contract.concluded_at).days
                relation = self.t("calc", "relation_le" if days <= limit else "relation_gt")
                text = self.t("calc", "days_since_concluded", concluded_at=ru_date(contract.concluded_at), today=ru_date(today), days=days,
                              relation=relation, limit=limit, unit=value.unit)
                result.setdefault(value.block, []).append(Part("calc", text, numbers=(*numbers(ru_date(contract.concluded_at)), *numbers(ru_date(today)), str(days))))
            if calc.kind == "compare":
                quantity = self.matching_quantity(calc.quantity, value.unit, quantities)
                if quantity is None:
                    continue
                relation = self.t("calc", "relation_le" if quantity["value"] <= limit else "relation_gt")
                text = self.t("calc", "compare", amount=quantity["raw"], relation=relation, limit=f"{limit:,}".replace(",", " "), unit=value.unit)
                result.setdefault(value.block, []).append(Part("calc", text, numbers=tuple(numbers(quantity["raw"]))))
        return result

    @staticmethod
    def matching_quantity(kind, unit, quantities):
        """Величина из сообщения для сравнения с порогом — только если такая в сообщении одна: из двух сумм код не угадывает, какая про ущерб."""
        found = []
        for quantity in quantities:
            if kind == "money" and quantity["kind"] == "money" and quantity["unit"] == "RUB":
                found.append(quantity)
            if kind == "days" and quantity["kind"] == "duration" and quantity["unit"] in ("day", "calendar_day", "working_day"):
                working = "рабоч" in unit
                if quantity["unit"] == "day" or (quantity["unit"] == "working_day") == working:
                    found.append(quantity)
        return found[0] if len(found) == 1 else None

    def card_answer(self, item, typed, quantities, today):
        from agents.intents.decide import contract_for

        card = self.catalog.cards[item.intent]
        intent = self.catalog.intents[item.intent]
        rendered = Rendered(parts=[self.header(item.intent)])
        contract = contract_for(typed, card.applies.product) if card.applies.product != "any" else None
        if card.personal and contract is not None:
            part = self.contract_part(contract, card.personal)
            if part:
                rendered.parts.append(part)
        program = self.kasko_program(contract)
        self.blocks(self.program_blocks(card.blocks, program), rendered, self.calc_parts(card, contract, quantities, today))
        if card.variants:
            chosen = [v for slot, v in item.slots.items() if v]
            names = [n for n in card.variants if n in chosen] or list(card.variants)
            for name in names:
                if len(names) > 1:
                    slot_titles = next(iter((intent.get("slots") or {}).values()), {})
                    title = slot_titles.get(name, {}).get("title", name)
                    rendered.parts.append(Part("frame", self.t("frame", "variant_head", title=title[:1].upper() + title[1:])))
                self.blocks(self.program_blocks(card.variants[name].blocks, program), rendered)
        self.contested_lines(card.omit, rendered)
        self.contested_lines([code for code, field in card.omit_when.items() if contract is not None and getattr(contract, field)], rendered)
        if card.personal and contract is None:
            rendered.parts.append(self.no_contract_part(typed, card.applies.product))
        if card.policy_note:
            rendered.parts.append(Part("frame", self.t("frame", "policy_note")))
        return rendered

    def contested_lines(self, codes, rendered):
        for code in codes:
            contradiction = self.catalog.contradictions.get(code)
            if contradiction and contradiction.replacement:
                rendered.parts.append(Part("contested", self.t("outcomes", "contested_line", replacement=contradiction.replacement)))

    # --- «программа × риск» ---

    def matrix_answer(self, item, typed):
        card = self.catalog.cards[item.intent]
        programs = self.catalog.programs
        risk_id = item.slots.get("risk")
        rendered = Rendered(parts=[self.header(item.intent)])
        if item.program:
            shown = [programs.by_id(item.program)]
            frame = "program_from_contract" if item.program_source == "contract" else "program_from_message"
            rendered.parts.append(Part("frame", self.t("frame", frame, program=shown[0].names[0])))
        else:
            shown = [p for p in programs.programs if p.main]
            rendered.parts.append(Part("frame", self.t("frame", "program_unknown")))
        for program in shown:
            ref = f"{program.kid}#I"
            rendered.parts.append(Part("label", self.t("frame", "risk_list_head", program=program.names[0]), refs=(ref,)))
            rendered.parts.append(Part("quote", f"«{program.risks_quote}»", refs=(ref,)))
            rendered.refs.append(ref)
            if risk_id:
                self.risk_lines(program, risk_id, rendered)
            else:
                self.narrowed_lines(program, rendered)
        if risk_id:
            if item.program:
                rendered.verdict = self.verdict(shown[0], risk_id)
            blocks = self.variant_blocks(card.variants[risk_id].blocks, risk_id, shown)
            if not blocks[0].lead:
                rendered.parts.append(Part("frame", self.t("frame", "risk_definition")))
            self.blocks(blocks, rendered)
        else:
            rendered.parts.append(Part("frame", self.t("frame", "risk_unknown")))
        if card.policy_note:
            rendered.parts.append(Part("frame", self.t("frame", "policy_note")))
        return rendered

    def variant_blocks(self, blocks, risk_id, shown):
        """Блоки варианта риска без выдержек определения другого риска, которого нет ни в одной показанной программе
        (вариант «гидроудар» цитирует п. 4.1.1 — для «КАСКО Компакт» без этого риска он лишний). Риски из partly_in остаются:
        на их определение указывает строка о части событий."""
        risks = self.catalog.programs.risks
        clauses = {risk.clause: other for other, risk in risks.items() if other != risk_id and other not in risks[risk_id].partly_in}
        kept = [b for b in blocks if b.ref not in clauses or any(clauses[b.ref] in p.risks for p in shown)]
        return kept or list(blocks)

    def verdict(self, program, risk_id):
        """covered / not_covered по таблице программ; None, если КИД сужает риск или часть событий относится к другому риску программы."""
        risk = self.catalog.programs.risks[risk_id]
        if risk_id in program.risks:
            return None if risk_id in program.narrowed else "covered"
        return None if set(risk.partly_in) & set(program.risks) else "not_covered"

    def narrowed_lines(self, program, rendered):
        """Риск не известен: все исключения раздела II КИД программы из её рисков — общие для всех рисков одной группой, остальные по риску."""
        ref = f"{program.kid}#II"
        found = list(dict.fromkeys(q for quotes in program.narrowed.values() for q in quotes))
        everywhere = [q for q in found if all(q in program.narrowed.get(r, []) for r in program.risks)]
        groups = [(self.t("frame", "risk_narrowed_all", program=program.names[0]), everywhere)] if everywhere else []
        for risk_id, quotes in program.narrowed.items():
            own = [q for q in quotes if q not in everywhere]
            if own:
                groups.append((self.t("frame", "risk_narrowed_named", program=program.names[0], risk=self.risk_title(risk_id)), own))
        for text, quotes in groups:
            rendered.parts.append(Part("frame", text, refs=(ref,)))
            rendered.parts += [Part("quote", f"«{quote}»", refs=(ref,)) for quote in quotes]
        if groups:
            rendered.refs.append(ref)

    def risk_lines(self, program, risk_id, rendered):
        programs = self.catalog.programs
        risk = programs.risks[risk_id]
        place = self.doc_label(risk.clause)
        if risk_id in program.risks:
            rendered.parts.append(Part("frame", self.t("frame", "risk_in", risk=risk.title, place=place, program=program.names[0]), numbers=tuple(numbers(place))))
            if program.narrowed.get(risk_id):
                ref = f"{program.kid}#II"
                rendered.parts.append(Part("frame", self.t("frame", "risk_narrowed", program=program.names[0]), refs=(ref,)))
                for quote in program.narrowed[risk_id]:
                    rendered.parts.append(Part("quote", f"«{quote}»", refs=(ref,)))
                rendered.refs.append(ref)
            for other in risk.partly_in:
                if other not in program.risks:
                    other_place = self.doc_label(programs.risks[other].clause)
                    text = self.t("frame", "risk_partly_out", other=programs.risks[other].title, other_place=other_place, program=program.names[0])
                    rendered.parts.append(Part("frame", text, numbers=tuple(numbers(other_place))))
            return
        other = next((r for r in risk.partly_in if r in program.risks), None)
        if other:
            other_place = self.doc_label(programs.risks[other].clause)
            text = self.t("frame", "risk_partly", risk=risk.title, place=place, program=program.names[0],
                          other=programs.risks[other].title, other_place=other_place)
            rendered.parts.append(Part("frame", text, numbers=(*numbers(place), *numbers(other_place))))
            if program.narrowed.get(other):
                ref = f"{program.kid}#II"
                rendered.parts.append(Part("frame", self.t("frame", "risk_narrowed_named", program=program.names[0], risk=programs.risks[other].title), refs=(ref,)))
                rendered.parts += [Part("quote", f"«{quote}»", refs=(ref,)) for quote in program.narrowed[other]]
                rendered.refs.append(ref)
            return
        rendered.parts.append(Part("frame", self.t("frame", "risk_out", risk=risk.title, place=place, program=program.names[0]), numbers=tuple(numbers(place))))
        for other in risk.related:
            if other in program.risks:
                other_place = self.doc_label(programs.risks[other].clause)
                text = self.t("frame", "risk_out_related", other=programs.risks[other].title, other_place=other_place, program=program.names[0])
                rendered.parts.append(Part("frame", text, numbers=tuple(numbers(other_place)), refs=(programs.risks[other].clause,)))
                rendered.refs.append(programs.risks[other].clause)

    # --- данные договора ---

    def contract_answer(self, item, typed):
        from agents.intents.decide import contract_for

        rendered = Rendered(parts=[self.header(item.intent)])
        contracts = sorted(typed.contracts, key=lambda c: c.status != "active")
        if item.intent == "my.claims":
            if not typed.claims:
                rendered.parts.append(Part("outcome", self.t("outcomes", "no_claims")))
                return rendered
            rendered.parts.append(Part("frame", self.t("outcomes", "claims_head")))
            for claim in typed.claims:
                text = self.t("fields", "claim", date=ru_date(claim.date), contract=claim.contract, event=claim.event,
                              status=self.texts["codes"]["claim_status"][claim.status])
                rendered.parts.append(Part("field", text, numbers=tuple(numbers(text))))
            return rendered
        if not contracts:
            rendered.parts.append(Part("outcome", self.t("outcomes", "no_contracts")))
            return rendered
        if item.intent == "my.franchise":
            contract = contract_for(typed, "kasko")
            if contract is None:
                rendered.parts.append(self.no_contract_part(typed, "kasko"))
            else:
                rendered.parts.append(self.contract_part(contract, ["program", "status", "term", "deductible"]))
            return rendered
        names = {
            "my.policy.term": ["status", "term"],
            "my.policy.conditions": ["program", "status", "term", "car", "sum_insured", "deductible", "risks", "territory", "drivers",
                                     "payment_form", "beneficiary", "credit"],
        }[item.intent]
        for contract in contracts:
            label = self.texts["codes"]["product"][contract.product]
            part = self.contract_part(contract, names)
            if part:
                part.text = f"{label}. {part.text}"
                rendered.parts.append(part)
            program = self.kasko_program(contract)
            if "territory" in names and program is not None and program.territory_quote:
                self.territory_parts(program, rendered)
        return rendered

    # --- исходы без карточки ---

    def outcome(self, item):
        rendered = Rendered()
        if item.outcome == "refuse":
            service = self.texts["service"][item.intent]
            rendered.parts.append(Part("outcome", service["text"]))
            rendered.handoff = bool(service.get("handoff"))
            return rendered
        if item.outcome == "confirm":
            rendered.parts.append(Part("outcome", self.t("outcomes", "confirm", question=self.catalog.intents[item.intent]["question"])))
            return rendered
        if item.outcome == "clarify":
            rendered.parts.append(Part("outcome", self.t("outcomes", "clarify")))
            for i, option in enumerate(item.options, 1):
                question = self.catalog.intents[option]["question"]
                rendered.parts.append(Part("outcome", f"{i}. {question[:1].upper()}{question[1:]}", numbers=(str(i), *numbers(question))))
            other = len(item.options) + 1
            rendered.parts.append(Part("outcome", f"{other}. {self.t('outcomes', 'other_option')}", numbers=(str(other),)))
            return rendered
        if item.intent:
            rendered.parts.append(self.header(item.intent))
        if item.outcome == "expert":
            codes = self.catalog.intents[item.intent].get("blocked_by", []) if item.reason == "contested" else []
            if codes:
                self.contested_lines(codes, rendered)
            elif item.reason == "contested":
                rendered.parts.append(Part("outcome", self.t("outcomes", "expert")))
            elif item.reason == "program_not_applicable" and item.program_source in ("message", "previous"):
                rendered.parts.append(Part("outcome", self.t("outcomes", "expert_program")))
            else:
                rendered.parts.append(Part("outcome", self.t("outcomes", "expert_contract")))
            rendered.handoff = True
        elif item.outcome == "need_login":
            rendered.parts.append(Part("outcome", self.t("outcomes", "need_login")))
        elif item.outcome == "not_handled" and item.reason == "declined":
            rendered.parts.append(Part("outcome", self.t("outcomes", "declined")))
        elif item.outcome == "not_handled":
            rendered.parts.append(Part("outcome", self.t("outcomes", "not_handled")))
            rendered.handoff = True
        else:
            rendered.parts.append(Part("outcome", self.t("outcomes", "error")))
            rendered.handoff = True
        return rendered

    def render(self, item, typed=None, quantities=(), today=None):
        if item.outcome != "answer":
            return self.outcome(item)
        intent = self.catalog.intents[item.intent]
        if intent["answer"] == "contract":
            return self.contract_answer(item, typed)
        if intent["answer"] == "matrix":
            return self.matrix_answer(item, typed)
        return self.card_answer(item, typed, list(quantities), today)

    # --- сообщение целиком ---

    def sources_parts(self, refs):
        """«Источники:» и строка на документ: название, дата утверждения, пункты со страницами, адрес на vsk.ru (source_lines версии 1)."""
        sources = {ref: self.corpus.source(ref) for ref in dict.fromkeys(refs)}
        by_doc = {}
        for ref in sources:
            by_doc.setdefault(ref.split("#")[0], []).append(ref)
        parts = [Part("source_head", self.t("frame", "sources"))]
        for doc_refs in by_doc.values():
            found = {r: sources[r] for r in doc_refs if sources[r]}
            for line in source_lines([SimpleNamespace(ref=r) for r in found], found):
                parts.append(Part("source", line, refs=tuple(doc_refs)))
            if not found:
                parts.append(Part("source", "", refs=tuple(doc_refs)))
        return parts, sources

    def compose(self, rendered_items):
        """Сообщение клиенту: ответы по интентам, у каждого свои источники; строка о переводе на оператора — одна, в конце."""
        parts, sources = [], {}
        for rendered in rendered_items:
            if parts:
                parts.append(Part("frame_gap", ""))
            parts += rendered.parts
            if rendered.refs:
                source_parts, found = self.sources_parts(rendered.refs)
                parts += source_parts
                sources.update(found)
        handoff = any(r.handoff for r in rendered_items)
        if handoff:
            parts.append(Part("frame_gap", ""))
            parts.append(Part("outcome", f"{self.t('outcomes', 'handoff')} {self.texts['contact']['text']}"))
        return Rendered(parts=parts, handoff=handoff), sources

    def verified_quotes(self, intents):
        """Выдержки, которые может содержать ответ по этим интентам, парами (текст части, пункт): блоки утверждённых карточек,
        у интента «программа × риск» — ещё перечни рисков, территория и исключения из рисков по КИД из programs.yaml;
        у карточки с выдержкой раздела I или III КИД — та же выдержка КИД любой программы таблицы; у данных договора — территория по КИД."""
        quotes = set()
        for intent_id in intents:
            card = self.catalog.cards.get(intent_id)
            answer = (self.catalog.intents.get(intent_id) or {}).get("answer")
            sections = set()
            if card is not None and card.approved is not None:
                quotes |= {(f"«{block.quote}»", block.ref) for block in card.all_blocks()}
                sections |= {b.ref.partition("#")[2] for b in card.all_blocks() if (self.corpus.docs.get(b.ref.split("#")[0]) or {}).get("type") == "kid"}
            if answer == "matrix":
                sections |= set(PROGRAM_QUOTES)
            if answer == "contract":
                sections.add("III")
            for program in self.catalog.programs.programs:
                for section in sections & set(PROGRAM_QUOTES):
                    if getattr(program, PROGRAM_QUOTES[section]):
                        quotes.add((f"«{getattr(program, PROGRAM_QUOTES[section])}»", f"{program.kid}#{section}"))
                if answer == "matrix":
                    quotes |= {(f"«{quote}»", f"{program.kid}#II") for found in program.narrowed.values() for quote in found}
        return quotes

    def check(self, rendered, sources, intents=()):
        """Шаг 7: каждая выдержка — блок утверждённой карточки интента или цитата таблицы программ с тем же пунктом; числа подписи —
        из названия документа и пункта; каждое число — из этих выдержек, полей договора, вычислений или формулировки интента; строка источника
        собрана кодом из пунктов ответа (её числа — даты и страницы — другим частям не опора);
        ни одной оспариваемой фразы; каждый источник разрешается в документ, пункт и адрес. Возвращает список нарушений."""
        problems = []
        allowed = set(numbers(self.texts["contact"]["text"]))
        for intent_id in intents:
            allowed |= set(numbers(self.catalog.intents[intent_id]["question"]))
        quotes = self.verified_quotes(intents)
        for part in rendered.parts:
            if part.kind == "quote":
                if len(part.refs) == 1 and (part.text, part.refs[0]) in quotes:
                    allowed |= set(numbers(part.text))
                else:
                    problems.append(f"цитата не из утверждённой карточки или таблицы программ: {part.text[:80]}")
            if part.kind == "label":
                label_numbers = {n for ref in part.refs if self.corpus.source(ref) for n in numbers(self.doc_label(ref))}
                extra = [n for n in numbers(part.text) if n not in label_numbers]
                if extra:
                    problems.append(f"числа подписи не из документа и пункта {extra}: {part.text[:80]}")
                allowed |= label_numbers
            if part.kind == "source" and part.text not in {p.text for p in self.sources_parts(part.refs)[0] if p.kind == "source"}:
                problems.append(f"строка источника не собрана из пунктов ответа: {part.text[:80]}")
            if part.kind not in ("quote", "label", "source", "source_head"):
                allowed |= set(part.numbers)
        for part in rendered.parts:
            if part.kind in CHECKED_KINDS:
                extra = [n for n in numbers(part.text) if n not in allowed]
                if extra:
                    problems.append(f"числа без опоры {extra}: {part.text[:80]}")
        body = "\n".join(p.text for p in rendered.parts if p.kind not in ("source", "source_head"))
        for code, contradiction in self.catalog.contradictions.items():
            for side in contradiction.sides:
                if contains_phrase(body, side.quote):
                    problems.append(f"оспариваемая фраза {code}")
        for part in rendered.parts:
            for ref in part.refs:
                source = sources.get(ref) or self.corpus.source(ref)
                if not source or not source.get("url"):
                    problems.append(f"источник {ref} не разрешается")
        return problems
