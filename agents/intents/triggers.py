"""Сигналы кода по словарю data/kb/triggers.yaml: продукт, программа КАСКО, интенты-кандидаты, значения слотов.

Синтаксис слов — как в data/kb/concepts.yaml: фраза — начала слов подряд («сам въех» ~ «сама въехала»),
«$» в конце — последнее слово целиком («скол$» не совпадёт со «сколько»); requires — нужно хотя бы одно из этих слов.
"""
import re

PROGRAM_GENERIC = {"каско", "полис", "программа"}
UNPARSED_PREFIX = "unparsed:"
PROGRAM_WINDOW = 4
NEGATION_WINDOW = 2
PROGRAM_LEADS = ("каско", "программ")
NAME_ENDINGS = {"", "а", "у", "ом", "е", "ы", "и", "ой", "ою", "ем", "я", "ю", "ей"}
NAME_VOWELS = "аяоеиыйь"


def words_of(text):
    return re.findall(r"[а-яa-z0-9&]+", str(text).lower().replace("ё", "е"))


def phrase_at(text, phrase):
    """Позиции слов сообщения, с которых начинается фраза словаря. Слово фразы — начало слова сообщения;
    короткое служебное слово (в, на, не…) не в конце фразы — слово целиком: «в аренду» не совпадёт с «ВСК аренду»."""
    phrase = str(phrase)
    whole = phrase.endswith("$")
    parts = words_of(phrase)
    found = []
    for i in range(len(text) - len(parts) + 1):
        window = text[i:i + len(parts)]
        if parts and all(w == p if len(p) <= 2 and k < len(parts) - 1 else w.startswith(p) for k, (w, p) in enumerate(zip(window, parts))) and (not whole or window[-1] == parts[-1]):
            found.append(i)
    return found


def has(text, phrase):
    return bool(phrase_at(text, phrase))


def score(text, entry):
    """Вес совпадения: сумма длин найденных фраз; 0 — нет совпадения или не выполнено requires."""
    if isinstance(entry, list):
        entry = {"words": entry}
    if entry.get("requires") and not any(has(text, w) for w in entry["requires"]):
        return 0
    return sum(len(str(w).rstrip("$")) for w in entry.get("words", []) if has(text, w))


def name_form(word, name_word):
    """Слово сообщения — форма слова из названия программы: «компактом», «классики», «мастера»; «компании», «мастерской» — нет."""
    if word == name_word or len(name_word) < 5:
        return word == name_word
    stem = name_word.rstrip(NAME_VOWELS) if name_word[-1] in NAME_VOWELS else name_word
    return word.startswith(stem) and word[len(stem):] in NAME_ENDINGS


def name_at(words, parts):
    """Позиции, с которых в сообщении стоит название программы — каждое слово в одной из своих форм."""
    return [i for i in range(len(words) - len(parts) + 1) if all(name_form(w, p) for w, p in zip(words[i:i + len(parts)], parts))]


class Triggers:
    def __init__(self, catalog):
        self.catalog = catalog
        self.data = catalog.triggers or {}
        self.programs = self.program_names()

    def program_names(self):
        """Название программы словами без «КАСКО»: [(id, [слова])], длинные названия первыми («Компакт минимум» раньше «Компакт»).
        КИД без разбора рисков (unparsed) тоже в списке, с id «unparsed:<КИД>»: «Компакт плюс» не должен стать «Компактом»,
        а по такой программе бот переводит на специалиста. У такого КИД есть и название со скобками: «РЕНО Полное (1+2)» —
        не «РЕНО Полное»; при равной длине выигрывает программа из таблицы."""
        names = []
        entries = [(p.id, re.sub(r"\([^)]*\)", " ", name)) for p in self.catalog.programs.programs for name in p.names]
        for u in self.catalog.programs.unparsed:
            if u.get("program"):
                entries += [(UNPARSED_PREFIX + u["kid"], re.sub(r"\([^)]*\)", " ", u["program"])), (UNPARSED_PREFIX + u["kid"], u["program"])]
        for program_id, name in entries:
            parts = [w for w in words_of(name) if w not in PROGRAM_GENERIC]
            if parts and (program_id, parts) not in names:
                names.append((program_id, parts))
        for program_id, aliases in (self.data.get("programs") or {}).items():
            for alias in aliases:
                names.append((program_id, words_of(alias)))
        return sorted(names, key=lambda item: -len(item[1]))

    def products(self, text):
        """Продукты, названные в сообщении: kasko, osago, kkm. «Каско компакт минимум» — только kkm."""
        words = words_of(text)
        found = [product for product, phrases in (self.data.get("products") or {}).items() if any(has(words, p) for p in phrases)]
        if "kkm" in found and "kasko" in found and not self.kasko_outside_kkm(words):
            found.remove("kasko")
        return found

    def kasko_outside_kkm(self, words):
        kkm_spans = {i + k for phrase in (self.data.get("products") or {}).get("kkm", []) for i in phrase_at(words, phrase) for k in range(-1, len(words_of(phrase)) + 1)}
        return any(i not in kkm_spans for phrase in (self.data.get("products") or {}).get("kasko", []) for i in phrase_at(words, phrase))

    def program(self, text):
        """Программа КАСКО, названная в сообщении: название рядом со словом «каско» и без отрицания перед ним.
        «не Компакт, а Классика» → Классика; «мастер на СТОА» без «каско» — не программа; две разные программы — None.
        Название КИД без разбора рисков (unparsed) — только сразу после «каско» или «программа»: среди них есть обычные слова
        («Пробег», «Уверенный», «Техпомощь на дороге»), и «машина с пробегом, каско…» — не программа. Такое слово занимает место
        и рядом с «каско»: более короткое название основной программы внутри него не засчитывается."""
        words = words_of(text)
        kasko = [i for i, w in enumerate(words) if w.startswith("каско")]
        kkm = (self.data.get("products") or {}).get("kkm", [])
        taken, found = {i + k for phrase in kkm for i in phrase_at(words, phrase) for k in range(len(words_of(phrase)))}, []
        for program_id, parts in self.programs:
            for start in name_at(words, parts):
                span = set(range(start, start + len(parts)))
                if span & taken:
                    continue
                taken |= span
                near = any(start - PROGRAM_WINDOW <= k <= start + len(parts) - 1 + PROGRAM_WINDOW for k in kasko)
                if program_id.startswith(UNPARSED_PREFIX):
                    near = start > 0 and words[start - 1].startswith(PROGRAM_LEADS)
                negated = "не" in words[max(0, start - NEGATION_WINDOW):start]
                if near and not negated:
                    found.append(program_id)
        found = list(dict.fromkeys(found))
        return found[0] if len(found) == 1 else None

    def candidates(self, text, allowed=None):
        """Интенты-кандидаты по словарю, от большего веса к меньшему; allowed — ограничить списком интентов."""
        words = words_of(text)
        scored = []
        for intent_id, entry in (self.data.get("intents") or {}).items():
            if allowed is not None and intent_id not in allowed:
                continue
            weight = score(words, entry)
            if weight:
                scored.append((-weight, intent_id))
        return [intent_id for _, intent_id in sorted(scored)]

    def slot_values(self, intent_id, slot, text):
        """Значения слота, слова которых есть в сообщении."""
        words = words_of(text)
        values = ((self.data.get("slots") or {}).get(intent_id) or {}).get(slot) or {}
        return [value for value, entry in values.items() if score(words, entry)]
