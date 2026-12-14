"""Книга ответов версии 2: все ответы, которые бот способен выдать, полным перебором (plans/v2-testing.md, уровень B).

Ответ определяется набором (интент, слоты, программа, запись клиента, дата), таких наборов конечное число. Книга — эталон:
тест собирает ответы заново и сравнивает с файлом; любое изменение текста видно построчно и утверждается заново:

    python -m evals.answer_book                       пересобрать evals/answer_book.json; изменились ответы — утверждение снимается
    python -m evals.answer_book --diff                показать отличия от файла, не записывая
    python -m evals.answer_book --approve --by NAME   утвердить книгу: пересборка совпадает с файлом и проходит проверку перед отправкой

Кроме персон в книге есть синтетические записи (ключи synthetic_*): только для книги, чтобы каждое значение texts.yaml codes
и исходы «правила не те» и «программы нет в таблице» были показаны хотя бы раз.
"""
import argparse
import difflib
import hashlib
import json
from datetime import date
from pathlib import Path

from agents.clients import ClientDB
from agents.intents.catalog import Catalog
from agents.intents.decide import Item, Signals, resolve
from agents.intents.render import Renderer
from agents.intents.triggers import UNPARSED_PREFIX
from evals.dataset import PERSONAS_DIR

BOOK_PATH = Path(__file__).resolve().parent / "answer_book.json"
BOOK_TODAY = date(2026, 12, 12)
SAMPLE_QUANTITIES = {
    "money": [{"kind": "money", "value": 60000, "unit": "RUB", "raw": "60 000 рублей"}, {"kind": "money", "value": 500000, "unit": "RUB", "raw": "500 000 рублей"}],
    "days": [{"kind": "duration", "value": 5, "unit": "day", "raw": "5 дней"}, {"kind": "duration", "value": 40, "unit": "day", "raw": "40 дней"}],
}


def answers_sha(answers):
    return hashlib.sha256(json.dumps(answers, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def synthetic_records():
    """Вымышленные записи только для книги: запись igor_klassika с изменёнными полями.
    synthetic_expired — коды, которых нет у персон (договор закончился и расторгнут, денежная выплата, выгодоприобретатель-собственник,
    продукт ККМ, убытки «рассматривается» и «отказ»); synthetic_old_rules — договор по другим правилам;
    synthetic_unlisted_program — программа договора, которой нет в таблице программ."""
    base = ClientDB(PERSONAS_DIR).session("TEST-1006").typed()
    kasko = next(c for c in base.contracts if c.product == "kasko")
    osago = next(c for c in base.contracts if c.product == "osago")
    claim = base.claims[0]
    expired = base.model_copy(deep=True, update={
        "client_id": "SYNTHETIC-1",
        "contracts": [
            kasko.model_copy(update={"number": "ТЕСТ-КАСКО-9901", "status": "expired", "concluded_at": date(2025, 3, 1), "start": date(2025, 3, 1),
                                     "end": date(2026, 2, 28), "payment_form": "cash", "beneficiary": "owner"}),
            osago.model_copy(update={"product": "kkm", "number": "ТЕСТ-ККМ-9901", "status": "terminated"}),
        ],
        "claims": [
            claim.model_copy(update={"date": date(2026, 11, 2), "contract": "ТЕСТ-ККМ-9901", "status": "open"}),
            claim.model_copy(update={"date": date(2025, 10, 5), "contract": "ТЕСТ-КАСКО-9901", "status": "refused"}),
        ],
    })
    old_rules = base.model_copy(deep=True, update={"client_id": "SYNTHETIC-2", "contracts": [kasko.model_copy(update={"rules": "171.5"})]})
    unlisted = base.model_copy(deep=True, update={"client_id": "SYNTHETIC-3",
                                                  "contracts": [kasko.model_copy(update={"program": "synthetic-unlisted"})]})
    return {"synthetic_expired": expired, "synthetic_old_rules": old_rules, "synthetic_unlisted_program": unlisted}


def personas():
    """Клиенты книги: аноним и каждая вошедшая персона с типизированной записью."""
    db = ClientDB(PERSONAS_DIR)
    result = {"anon": None}
    for path in sorted(PERSONAS_DIR.glob("*.json")):
        persona = json.loads(path.read_text(encoding="utf-8"))
        if persona.get("typed"):
            result[persona["id"]] = db.session(persona["typed"]["client_id"]).typed()
    return result


class Book:
    def __init__(self, catalog=None):
        self.catalog = catalog or Catalog()
        self.renderer = Renderer(self.catalog)
        self.answers = {}
        self.problems = {}
        self.outcomes = {}

    def add(self, key, item, typed=None, quantities=(), signals=None):
        if item.outcome == "answer":
            item = resolve(self.catalog, item, typed, signals or Signals())
        rendered = self.renderer.render(item, typed=typed, quantities=list(quantities), today=BOOK_TODAY)
        reply, sources = self.renderer.compose([rendered])
        problems = self.renderer.check(reply, sources, intents=[item.intent] if item.intent else [])
        if problems:
            self.problems[key] = problems
        self.answers[key] = f"[{item.outcome}{' ' + rendered.verdict if rendered.verdict else ''}]\n{reply.text()}"
        self.outcomes[key] = (item.outcome, item.reason)

    def add_per_persona(self, key, make_item, people, quantities=(), signals=None):
        """Одна запись, если текст не зависит от клиента; иначе — по записи на клиента."""
        texts, outcomes = {}, {}
        for persona_id, typed in people.items():
            sub = Book(self.catalog)
            sub.add(key, make_item(), typed, quantities, signals)
            texts[persona_id], outcomes[persona_id] = sub.answers[key], sub.outcomes[key]
            self.problems.update({f"{key}|{persona_id}": p for p in sub.problems.values()})
        if len(set(texts.values())) == 1:
            self.answers[f"{key}|*"] = next(iter(texts.values()))
            self.outcomes[f"{key}|*"] = next(iter(outcomes.values()))
        else:
            self.answers.update({f"{key}|{p}": t for p, t in texts.items()})
            self.outcomes.update({f"{key}|{p}": o for p, o in outcomes.items()})

    def build(self):
        catalog, people = self.catalog, personas()
        for intent_id, intent in catalog.intents.items():
            if intent["group"] == "service":
                self.add(f"{intent_id}|refuse", Item("refuse", intent_id))
                continue
            self.add(f"{intent_id}|confirm", Item("confirm", intent_id, options=[intent_id]))
            if intent["status"] == "contested":
                self.add(f"{intent_id}|expert", Item("expert", intent_id, reason="contested"))
                continue
            if intent["answer"] == "clarify":
                self.add(f"{intent_id}|clarify", Item("clarify", intent_id, options=list(intent["options"])))
                continue
            if intent["answer"] == "contract":
                for persona_id, typed in people.items():
                    item = Item("need_login", intent_id) if typed is None else Item("answer", intent_id)
                    self.add(f"{intent_id}|{persona_id}", item, typed)
                continue
            if intent["answer"] == "matrix":
                self.matrix(intent_id, people)
                continue
            self.card(intent_id, people)
        self.add("not_handled", Item("not_handled"))
        self.add("declined", Item("not_handled", reason="declined"))
        self.add("error", Item("error"))
        self.add("expert_contract", Item("expert", "kasko.payout.term", reason="rules_not_applicable"))
        self.synthetic()
        return self

    def synthetic(self):
        """Синтетические записи: договорные интенты по записи с редкими кодами; карточка КАСКО и матрица — по записям,
        к которым они не применимы; сбой отрисовки ответа по интенту; программа из списка unparsed, названная в сообщении."""
        records = synthetic_records()
        contract_intents = [i for i, intent in self.catalog.intents.items() if intent["answer"] == "contract"]
        for intent_id in contract_intents:
            self.add(f"{intent_id}|synthetic_expired", Item("answer", intent_id), records["synthetic_expired"])
        card_id = self.kasko_card()
        matrix_ids = [i for i, intent in self.catalog.intents.items() if intent["answer"] == "matrix" and intent["status"] == "ready"]
        for record_id in ("synthetic_old_rules", "synthetic_unlisted_program"):
            if card_id:
                self.add(f"{card_id}|{record_id}", Item("answer", card_id), records[record_id])
            for intent_id in matrix_ids:
                self.add(f"{intent_id}|risk=unknown|contract|{record_id}", Item("answer", intent_id, slots={"risk": None}), records[record_id])
        if card_id:
            self.add(f"error|{card_id}", Item("error", card_id, reason="render"))
        unparsed = next((UNPARSED_PREFIX + u["kid"] for u in self.catalog.programs.unparsed if u.get("program")), None)
        if unparsed:
            message = Signals(program=unparsed, program_source="message")
            if card_id:
                self.add(f"{card_id}|program=unparsed|message", Item("answer", card_id), signals=message)
            for intent_id in matrix_ids:
                self.add(f"{intent_id}|risk=unknown|program=unparsed|message", Item("answer", intent_id, slots={"risk": None}), signals=message)

    def kasko_card(self):
        """Первая готовая карточка КАСКО по правилам без слотов модели: на ней видны исходы «правила не те» и «программы нет в таблице»."""
        for intent_id, intent in self.catalog.intents.items():
            card = self.catalog.cards.get(intent_id)
            if (card and intent["answer"] == "excerpt" and intent["status"] == "ready" and intent["group"] != "service"
                    and card.applies.product == "kasko" and card.applies.rules and not self.catalog.model_slots(intent_id)
                    and not self.catalog.card_state(intent_id)):
                return intent_id
        return None

    def card(self, intent_id, people):
        card = self.catalog.cards.get(intent_id)
        slots = self.catalog.model_slots(intent_id)
        combos = [{}]
        for slot, values in slots.items():
            combos = [{**c, slot: v} for c in combos for v in [*values, None]]
        samples = [()]
        for calc in (card.calc if card else []):
            if calc.kind == "compare":
                samples += [(q,) for q in SAMPLE_QUANTITIES[calc.quantity]]
        for combo in combos:
            for sample in samples:
                key = "|".join([intent_id, *(f"{k}={v or 'unknown'}" for k, v in combo.items()), *(f"q={q['raw']}" for q in sample)])
                self.add_per_persona(key, lambda c=combo: Item("answer", intent_id, slots=dict(c)), people, sample)

    def matrix(self, intent_id, people):
        risks = [*self.catalog.model_slots(intent_id)["risk"], None]
        programs = self.catalog.programs
        for risk in risks:
            tag = f"risk={risk or 'unknown'}"
            self.add_per_persona(f"{intent_id}|{tag}|program=none", lambda r=risk: Item("answer", intent_id, slots={"risk": r}),
                                 {"anon": people["anon"]})
            for persona_id, typed in people.items():
                if typed is not None and any(c.product == "kasko" for c in typed.contracts):
                    self.add(f"{intent_id}|{tag}|contract|{persona_id}", Item("answer", intent_id, slots={"risk": risk}), typed)
            for program in programs.programs:
                signals = Signals(program=program.id, program_source="message")
                self.add(f"{intent_id}|{tag}|message={program.id}", Item("answer", intent_id, slots={"risk": risk}), None, signals=signals)

    def to_json(self, approved=None):
        meta = {"today": BOOK_TODAY.isoformat(), "answers": len(self.answers),
                "note": "Эталон ответов intent_agent: ключ набора (интент|слоты|программа|клиент) → исход и текст. "
                        "Пересобирается python -m evals.answer_book, утверждается python -m evals.answer_book --approve --by NAME."}
        if approved:
            meta["approved"] = approved
        return {"meta": meta, "answers": dict(sorted(self.answers.items()))}


def diff(old, new):
    lines = []
    for key in sorted(set(old) | set(new)):
        if old.get(key) != new.get(key):
            lines += [f"=== {key}", *difflib.unified_diff((old.get(key) or "").splitlines(), (new.get(key) or "").splitlines(), lineterm="", n=1)]
    return lines


def approval(book, stored_answers, by):
    """Утверждение книги: пересобранные ответы совпадают с файлом и проходят проверку перед отправкой; иначе отказ (SystemExit)."""
    if diff(stored_answers, book.answers):
        raise SystemExit("книга не утверждена: пересобранные ответы отличаются от файла — проверь python -m evals.answer_book --diff "
                         "и пересобери python -m evals.answer_book")
    if book.problems:
        raise SystemExit(f"книга не утверждена: ответов с нарушениями проверки перед отправкой — {len(book.problems)}")
    return {"by": by, "at": date.today().isoformat(), "answers": len(book.answers), "sha256": answers_sha(book.answers)}


def kept_approval(meta, answers):
    """Утверждение переживает пересборку, только если ответы не изменились."""
    approved = meta.get("approved")
    return approved if approved and approved.get("sha256") == answers_sha(answers) else None


def main():
    parser = argparse.ArgumentParser(description="Книга ответов intent_agent")
    parser.add_argument("--diff", action="store_true", help="показать отличия от файла, не записывая")
    parser.add_argument("--approve", action="store_true", help="утвердить книгу (нужен --by)")
    parser.add_argument("--by", help="кто утверждает книгу")
    args = parser.parse_args()
    if args.approve and not args.by:
        parser.error("--approve требует --by NAME")
    if args.approve and args.diff:
        parser.error("--diff только показывает отличия: вместе с --approve не используется")
    book = Book().build()
    if book.problems:
        print("\n".join(f"{k}: {p}" for k, p in book.problems.items()))
    stored = json.loads(BOOK_PATH.read_text(encoding="utf-8")) if BOOK_PATH.exists() else {"meta": {}, "answers": {}}
    changes = diff(stored["answers"], book.answers)
    if args.approve:
        approved = approval(book, stored["answers"], args.by)
        BOOK_PATH.write_text(json.dumps(book.to_json(approved), ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"книга утверждена: {args.by}, ответов {len(book.answers)}, sha256 {approved['sha256']}")
        return
    print("\n".join(changes) if changes else "изменений нет")
    if not args.diff:
        keep = kept_approval(stored["meta"], book.answers)
        BOOK_PATH.write_text(json.dumps(book.to_json(keep), ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"записано ответов: {len(book.answers)} -> {BOOK_PATH}")
        print("утверждение сохранено" if keep else "книга не утверждена: python -m evals.answer_book --approve --by NAME")


if __name__ == "__main__":
    main()
