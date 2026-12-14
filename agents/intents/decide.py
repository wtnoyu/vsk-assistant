"""Согласие сигналов и разрешение: (понимание модели, сигналы кода, каталог, запись клиента, состояние диалога) → исходы по интентам.

Ответ выдаётся сразу, только когда модель и словарь кода сошлись (plans/v2-architecture.md, шаг 4). Иначе решение передаётся клиенту:
подтверждение «Вы спрашиваете: …?» или уточнение с вариантами. Разрешение (шаг 5) идёт по порядку правил и останавливается на первом сработавшем.
"""
import re
from dataclasses import dataclass, field

from agents.intents.triggers import UNPARSED_PREFIX
from agents.intents.understand import KIND_INTENTS, SERVICE_GROUP

MAX_OPTIONS = 3
YES_WORDS = {"да", "ага", "верно", "точно", "конечно", "yes", "угу", "правильно", "именно"}
NO_WORDS = {"нет", "не", "неверно", "no", "другое", "иное"}
MIN_OPTION_WORD = 4
MAX_REPLY_WORDS = 4
REPLY_STOP_WORDS = {"про", "насчет", "вопрос", "который", "первый", "второй", "третий"}


@dataclass
class Signals:
    """Сигналы кода: продукты (сообщение, диалог, договоры), программа, интенты-кандидаты словаря, значения слотов по словарю, величины."""
    products: list = field(default_factory=list)
    product_source: str | None = None
    program: str | None = None
    program_source: str | None = None
    candidates: list = field(default_factory=list)
    slot_values: dict = field(default_factory=dict)
    quantities: list = field(default_factory=list)
    masks: list = field(default_factory=list)

    def to_dict(self):
        return dict(self.__dict__)


@dataclass
class Item:
    """Исход по одному интенту сообщения. via: direct — сигналы сошлись; confirmed — клиент подтвердил; option — клиент выбрал вариант уточнения."""
    outcome: str
    intent: str | None = None
    slots: dict = field(default_factory=dict)
    options: list = field(default_factory=list)
    via: str = "direct"
    reason: str | None = None
    program: str | None = None
    program_source: str | None = None
    verdict: str | None = None

    def to_dict(self):
        return dict(self.__dict__)


def group_product(group_id):
    head = group_id.split("_")[0]
    return head if head in ("kasko", "osago", "kkm") else None


def allowed_groups(catalog, products):
    """Группы, из которых выбирает модель: по продуктам сигналов; продукт не известен — все группы."""
    groups = [g for g in catalog.groups if g != SERVICE_GROUP]
    if not products:
        return groups
    return [g for g in groups if group_product(g) is None or group_product(g) in products]


def allowed_intents(catalog, groups):
    return [i for i in catalog.intents if catalog.intents[i]["group"] in groups]


def agree(understanding, candidates):
    """Таблица согласия сигналов (правило triggers_top1, эксперимент 0008): ответ сразу — только если интент модели с Confirm=yes
    стоит первым в списке кандидатов словаря; ниже первого или словарь молчит — подтверждение; словарь назвал другие — уточнение.
    Возвращает (answer — интенты для ответа, confirm — интенты для подтверждения, options — варианты уточнения)."""
    answer, confirm, options = [], [], []
    for intent_id in understanding.picks:
        if not understanding.confirms.get(intent_id, False):
            options += [c for c in candidates if c != intent_id]
        elif candidates[:1] == [intent_id]:
            answer.append(intent_id)
        elif intent_id in candidates or not candidates:
            confirm.append(intent_id)
        else:
            options += [intent_id, *candidates]
    if not understanding.picks:
        options += candidates
    options = [o for o in dict.fromkeys(options) if o not in answer]
    return answer, confirm, options


def agreed_slots(catalog, intent_id, understanding, signals):
    """Слот модели (риск, вид события) принимается, только если словарь кода нашёл ровно то же значение."""
    slots = {}
    for slot in catalog.model_slots(intent_id):
        model_value = understanding.slots.get(intent_id, {}).get(slot)
        code_values = signals.slot_values.get(intent_id, {}).get(slot, [])
        slots[slot] = model_value if model_value and code_values == [model_value] else None
    return slots


def decide(catalog, understanding, signals):
    """Исходы до разрешения: ответ по интентам, где сигналы сошлись, плюс одно подтверждение или одно уточнение."""
    if understanding.kind != "question":
        return [Item("refuse", KIND_INTENTS[understanding.kind])]
    answer, confirm, options = agree(understanding, signals.candidates)
    items = [Item("answer", i, slots=agreed_slots(catalog, i, understanding, signals)) for i in answer]
    if len(confirm) == 1 and not options:
        intent_id = confirm[0]
        items.append(Item("confirm", intent_id, slots=agreed_slots(catalog, intent_id, understanding, signals), options=[intent_id]))
    elif confirm or options:
        items.append(Item("clarify", options=list(dict.fromkeys(confirm + options))[:MAX_OPTIONS]))
    if not items:
        items.append(Item("not_handled"))
    return items


def contract_for(typed, product):
    """Договор клиента по продукту: действующий раньше прочих; несколько договоров одного продукта — первый действующий."""
    if typed is None:
        return None
    contracts = [c for c in typed.contracts if c.product == product]
    contracts.sort(key=lambda c: c.status != "active")
    return contracts[0] if contracts else None


def program_slot(catalog, typed, signals):
    """Программа КАСКО: у вошедшего клиента с договором КАСКО — только из базы; иначе — из точного названия в сообщении."""
    contract = contract_for(typed, "kasko")
    if contract is not None:
        return contract.program, "contract"
    if signals.program:
        return signals.program, signals.program_source or "message"
    return None, None


def resolve(catalog, item, typed, signals):
    """Шаг 5: служебный интент, оспоренный интент, вход, карточка, применимость к договору — по порядку."""
    if item.outcome != "answer":
        return item
    intent = catalog.intents[item.intent]
    if intent["group"] == SERVICE_GROUP:
        item.outcome = "refuse"
        return item
    if intent["status"] == "contested":
        item.outcome, item.reason = "expert", "contested"
        return item
    if intent["answer"] == "clarify":
        item.outcome, item.options = "clarify", list(intent.get("options", []))[:MAX_OPTIONS]
        return item
    if intent["answer"] == "contract":
        if typed is None:
            item.outcome = "need_login"
        return item
    problem = catalog.card_state(item.intent)
    if problem:
        item.outcome, item.reason = "error", problem
        return item
    card = catalog.cards[item.intent]
    if intent["answer"] == "matrix":
        item.program, item.program_source = program_slot(catalog, typed, signals)
        program = catalog.programs.by_id(item.program) if item.program else None
        contract = contract_for(typed, "kasko") if item.program_source == "contract" else None
        if contract is not None and card.applies.rules and contract.rules != card.applies.rules:
            item.outcome, item.reason = "expert", "rules_not_applicable"
        elif item.program and (program is None or program.rules.get("kasko") != card.applies.rules):
            item.outcome, item.reason = "expert", "program_not_applicable"
        else:
            shown = [program] if program else [p for p in catalog.programs.programs if p.main]
            changed = [p.kid for p in shown if p.kid not in catalog.corpus.docs or p.source != catalog.corpus.doc_sha(p.kid)]
            if changed:
                item.outcome, item.reason = "error", f"изменился источник {changed[0]}"
        return item
    contract = contract_for(typed, card.applies.product) if card.applies.product in ("kasko", "osago", "kkm") else None
    if contract is not None and card.applies.rules and contract.rules != card.applies.rules:
        item.outcome, item.reason = "expert", "rules_not_applicable"
    elif contract is not None and card.applies.product == "kasko" and contract.program and catalog.programs.programs and catalog.programs.by_id(contract.program) is None:
        item.outcome, item.reason = "expert", "program_not_applicable"
        item.program, item.program_source = contract.program, "contract"
    elif contract is None and card.applies.product == "kasko" and (signals.program or "").startswith(UNPARSED_PREFIX):
        item.outcome, item.reason = "expert", "program_not_applicable"
        item.program, item.program_source = signals.program, signals.program_source or "message"
    return item


def parse_reply(catalog, message, pending):
    """Ответ клиента на подтверждение или уточнение разбирает код: «да», «нет», номер или слова варианта.
    Возвращает (intent или None, разобран ли ответ)."""
    words = re.findall(r"[а-яa-z0-9]+", message.lower().replace("ё", "е"))
    if not words or not pending:
        return None, False
    options = pending["options"]
    short = len(words) <= MAX_REPLY_WORDS and "?" not in message
    if short and words[0] in NO_WORDS:
        return None, True
    if pending["kind"] == "confirm":
        if short and words[0] in YES_WORDS and not set(words) & NO_WORDS:
            return options[0], True
        return None, False
    number = re.fullmatch(r"\s*(\d+)\s*[.)]?\s*", message)
    if number:
        value = int(number.group(1))
        if 1 <= value <= len(options):
            return options[value - 1], True
        if value == len(options) + 1:
            return None, True
        return None, False
    significant = [w for w in words if len(w) >= MIN_OPTION_WORD and w not in REPLY_STOP_WORDS]
    if not short or not significant:
        return None, False
    matched = []
    for option in options:
        option_words = re.findall(r"[а-яa-z0-9]+", catalog.intents[option]["question"].lower().replace("ё", "е"))
        if all(any(o.startswith(w[:MIN_OPTION_WORD]) for o in option_words) for w in significant):
            matched.append(option)
    return (matched[0], True) if len(matched) == 1 else (None, False)
