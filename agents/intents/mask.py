"""Обезличивание сообщения перед моделью и извлечение величин кодом.

Маски — по шаблонам: телефон, e-mail, номер полиса, идентификатор клиента, VIN, госномер, паспорт, номер карты.
Имена в свободном тексте шаблонами надёжно не маскируются: модель локальная, её вывод клиенту не показывается, в трассу пишется обезличенный текст.
"""
import re

from corpus.facts import find_facts

PATTERNS = [
    ("[e-mail]", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("[карта]", re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")),
    ("[телефон]", re.compile(r"(?<![\w])(?:\+7|8)[\s(-]*\d{3}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}(?!\d)")),
    ("[телефон]", re.compile(r"(?<![\w+])(?:7[\s(-]*)?\(?9\d{2}\)?[\s-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}(?!\d)")),
    ("[СНИЛС]", re.compile(r"(?<!\d)\d{3}-\d{3}-\d{3}[ -]\d{2}(?!\d)")),
    ("[идентификатор]", re.compile(r"(?<![\w])(?:TEST|ТЕСТ|ID|КЛ)-?\d{3,}(?![\w])", re.I)),
    ("[полис]", re.compile(r"(?<![\w])(?:[A-ZА-ЯЁ]{2,6}-){1,3}\d{3,}(?![\w])|(?<![\w])[A-ZА-ЯЁ]{3}[ №]*\d{10}(?!\d)", re.I)),
    ("[VIN]", re.compile(r"(?<![\w])[A-HJ-NPR-Z0-9]{17}(?![\w])")),
    ("[госномер]", re.compile(r"(?<![\w])[АВЕКМНОРСТУХABEKMHOPCTYX]\s?\d{3}\s?[АВЕКМНОРСТУХABEKMHOPCTYX]{2}\s?\d{2,3}(?![\w])", re.I)),
    ("[паспорт]", re.compile(r"(?<!\d)\d{2}\s?\d{2}\s?№?\s?\d{6}(?!\d)")),
    ("[номер]", re.compile(r"(?<![\w.,])\d{9,}(?![\w])")),
]
QUANTITY_KINDS = {"money", "duration", "date", "length", "percent"}


def mask(text):
    """Текст с метками вместо персональных данных и список найденных меток."""
    text = str(text or "")
    found = []
    for label, pattern in PATTERNS:
        if pattern.search(text):
            found.append(label)
            text = pattern.sub(label, text)
    return text, found


def quantities(text):
    """Суммы, сроки, даты, размеры из (обезличенного) сообщения: [{kind, value, unit, raw}]. Модель чисел не извлекает."""
    return [{"kind": f.kind, "value": f.value, "unit": f.unit, "raw": f.raw} for f in find_facts(str(text or "")) if f.kind in QUANTITY_KINDS]
