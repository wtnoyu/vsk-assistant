"""Версия 2: ассистент на интентах. Модель только понимает вопрос (маршрут, интент, слот, подтверждение) по закрытым спискам;
ответ собирает код из утверждённых карточек, фиксированных текстов и полей договора (plans/v2-architecture.md).

Поток: обезличивание и величины → сигналы кода → понимание моделью → согласие сигналов → разрешение → сборка текста → проверка → трасса.
Любой сбой (модель, данные, проверка) заканчивается фиксированным текстом и переводом на оператора.
"""
import re
from datetime import date

from pydantic import BaseModel

from agents.intents.catalog import Catalog
from agents.intents.decide import (
    Item, Signals, allowed_groups, allowed_intents, contract_for, decide, parse_reply, resolve,
)
from agents.intents.mask import mask, quantities
from agents.intents.render import Renderer
from agents.intents.triggers import Triggers
from agents.intents.understand import Understander, Understanding
from agents.strategies.base import AskResult

ANSWER_OUTCOMES = ("answer",)


class IntentReply(BaseModel):
    """Ответ версии 2: исходы по интентам и текст, собранный кодом. Совместим с AskResult версии 1 (status, to_text, model_dump)."""
    items: list[dict]
    text: str
    handoff: bool
    outcome: str

    @property
    def status(self):
        outcomes = [i["outcome"] for i in self.items]
        if "answer" in outcomes:
            return "answered" if all(o == "answer" for o in outcomes) else "partial"
        if any(o in ("confirm", "clarify") for o in outcomes):
            return "clarify"
        if outcomes and all(o == "refuse" for o in outcomes):
            return "off_topic"
        return "not_found"

    def to_text(self, sources=None):
        return self.text


def overall(items):
    """Общий исход сообщения: ответ, если есть хоть один; иначе первый по важности."""
    order = ["answer", "confirm", "clarify", "expert", "need_login", "refuse", "not_handled", "error"]
    return min((i.outcome for i in items), key=order.index)


def previous_user_message(history):
    for turn in reversed(history or []):
        if turn.get("role") == "user":
            return turn.get("content", "")
    return ""


def parse_today(value):
    return date.fromisoformat(value) if value else date.today()


class IntentAgentStrategy:
    name = "intent_agent"

    def __init__(self, llm, store=None, pick="flat", order="catalog", catalog=None):
        self.llm = llm
        self.catalog = catalog or Catalog()
        self.triggers = Triggers(self.catalog)
        self.understander = Understander(llm, self.catalog, pick=pick, order=order)
        self.renderer = Renderer(self.catalog)

    def contract_intents(self):
        return [i for i, intent in self.catalog.intents.items() if intent["answer"] == "contract"]

    def signals(self, message, previous, state, typed):
        """Шаг 2: продукт (сообщение → предыдущее сообщение → состояние диалога → договоры клиента), программа, кандидаты словаря, слоты, величины."""
        signals = Signals(quantities=quantities(message))
        for source, text in (("message", message), ("previous", previous)):
            products = self.triggers.products(text)
            if products:
                signals.products, signals.product_source = products, source
                break
        if not signals.products and (state or {}).get("product"):
            signals.products, signals.product_source = [state["product"]], "state"
        if not signals.products and typed is not None and typed.contracts:
            signals.products, signals.product_source = list(dict.fromkeys(c.product for c in typed.contracts)), "contracts"
        for source, text in (("message", message), ("previous", previous)):
            program = self.triggers.program(text)
            if program:
                signals.program, signals.program_source = program, source
                break
        groups = allowed_groups(self.catalog, signals.products if signals.product_source != "contracts" else [])
        signals.candidates = self.triggers.candidates(message, allowed=set(allowed_intents(self.catalog, groups)))
        for intent_id in self.catalog.intents:
            for slot in self.catalog.model_slots(intent_id):
                values = self.triggers.slot_values(intent_id, slot, message)
                if values:
                    signals.slot_values.setdefault(intent_id, {})[slot] = values
        return signals, groups

    def answer(self, request, trace):
        """Обезличивание, затем вся обработка; любой сбой после обезличивания — фиксированный текст ошибки с переводом на оператора,
        в трассе — тип исключения."""
        state = dict(request.state or {})
        message, masks = mask(request.question)
        previous, _ = mask(previous_user_message(request.history))
        trace.note("mask", question=message, previous=previous, masks=masks)
        try:
            return self.process(request, state, message, previous, masks, trace)
        except Exception as exc:
            return self.crashed(state, exc, trace)

    def crashed(self, state, exc, trace):
        error = f"{type(exc).__name__}: {exc}"
        item = Item("error", reason=f"crash: {error}")
        reply, sources = self.renderer.compose([self.renderer.render(item)])
        new_state = {"product": state.get("product"), "last_intents": state.get("last_intents", []), "pending": None}
        trace.note("outcome", items=[item.to_dict()], problems=[], state=new_state, crash=type(exc).__name__)
        result = IntentReply(items=[item.to_dict()], text=reply.text(), handoff=reply.handoff, outcome="error")
        return AskResult(answer=result, evidence=[], guard={"ok": False, "problems": [f"crash: {error}"]},
                         stats={"signals": Signals().to_dict(), "understanding": Understanding().to_dict(), "error": error, "groups": []},
                         sources=sources, state=new_state)

    def process(self, request, state, message, previous, masks, trace):
        typed = request.session.typed() if request.session is not None else None
        today = parse_today(request.today)
        signals, groups = self.signals(message, previous, state, typed)
        signals.masks = masks
        trace.note("signals", **signals.to_dict(), groups=groups)

        understanding, error = Understanding(), None
        pending = state.get("pending")
        chosen, parsed = parse_reply(self.catalog, message, pending) if pending else (None, False)
        if parsed:
            stored = (pending.get("slots") or {}).get(chosen, {}) if chosen else {}
            via = "confirmed" if pending["kind"] == "confirm" else "option"
            items = [Item("answer", chosen, slots=dict(stored), via=via)] if chosen else [Item("not_handled", reason="declined")]
            trace.note("reply", pending=pending, chosen=chosen)
        else:
            try:
                product = signals.products[0] if len(signals.products) == 1 and signals.product_source != "contracts" else None
                understanding = self.understander.run(message, previous, product, groups, trace)
                items = decide(self.catalog, understanding, signals)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                items = [Item("error", reason=f"model: {error}")]
            trace.note("understand", **understanding.to_dict(), error=error)
        items = [resolve(self.catalog, item, typed, signals) if item.outcome == "answer" else item for item in items]

        rendered_items = []
        for item in items:
            try:
                rendered = self.renderer.render(item, typed=typed, quantities=signals.quantities, today=today)
            except Exception as exc:
                item.outcome, item.reason = "error", f"render: {type(exc).__name__}: {exc}"
                rendered = self.renderer.render(item)
            item.verdict = rendered.verdict
            rendered_items.append(rendered)
        reply, sources = self.renderer.compose(rendered_items)
        problems = self.renderer.check(reply, sources, intents=[i.intent for i in items if i.intent])
        if problems:
            for item in items:
                item.outcome, item.reason, item.verdict = "error", "check: " + "; ".join(problems), None
            reply, sources = self.renderer.compose([self.renderer.render(Item("error"))])
        new_state = self.next_state(state, items, signals)
        trace.note("outcome", items=[i.to_dict() for i in items], problems=problems, state=new_state)
        result = IntentReply(items=[i.to_dict() for i in items], text=reply.text(), handoff=reply.handoff, outcome=overall(items))
        return AskResult(answer=result, evidence=[], guard={"ok": not problems, "problems": problems},
                         stats={"signals": signals.to_dict(), "understanding": understanding.to_dict(), "error": error, "groups": groups},
                         sources=sources, state=new_state)

    def next_state(self, state, items, signals):
        """Состояние диалога — только перечисления: продукт, последние интенты, ожидаемое подтверждение или варианты уточнения."""
        answered = [i.intent for i in items if i.intent and i.outcome == "answer"]
        products = {self.product_of(i) for i in answered} - {None}
        product = products.pop() if len(products) == 1 else (signals.products[0] if len(signals.products) == 1 else state.get("product"))
        new_state = {"product": product, "last_intents": answered or state.get("last_intents", []), "pending": None}
        for item in items:
            if item.outcome in ("confirm", "clarify") and item.options:
                new_state["pending"] = {"kind": item.outcome, "options": item.options,
                                        "slots": {item.intent: {k: v for k, v in item.slots.items() if v}} if item.intent else {}}
                break
        return new_state

    def product_of(self, intent_id):
        group = self.catalog.intents[intent_id]["group"]
        head = group.split("_")[0]
        return head if head in ("kasko", "osago", "kkm") else None
