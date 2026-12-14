from typing import Literal, Union

from pydantic import BaseModel, Field

SUPPORT_CONTACT = "Контакт-центр ВСК: 8 800 775-15-75 (звонок по России бесплатный)"

ProductId = Literal["kasko", "osago", "kasko-kompakt-minimum"]


class Source(BaseModel):
    doc_id: str = Field(description="id документа из базы знаний, например kasko/faq")
    title: str
    url: str = Field(description="source_url документа")


class Evidence(BaseModel):
    doc_id: str
    quote: str = Field(description="Дословная цитата из документа (до 300 символов), подтверждающая факт")


class AnswerPart(BaseModel):
    question: str = Field(description="Подвопрос пользователя, на который отвечает эта часть")
    found: bool = Field(description="false, если в базе знаний нет ответа на этот подвопрос")
    summary: str = Field(description="Суть ответа в 1–3 предложениях")
    conditions: list[str] = Field(description="Условия, шаги, ограничения, суммы — только из базы знаний")
    documents: list[str] = Field(description="Какие документы нужны или какие правила применимы; пусто, если не относится")
    sources: list[Source]


class Answer(BaseModel):
    kind: Literal["insurance", "off_topic", "clarify"] = Field(
        description="insurance — ответ по страхованию; off_topic — вопрос не по теме; clarify — нужен уточняющий вопрос"
    )
    message: str = Field(description="Короткое вступление; для off_topic — вежливый ответ; для clarify — уточняющий вопрос")
    parts: list[AnswerPart] = Field(description="По одной части на каждый подвопрос; пусто для off_topic и clarify")
    support_hint: str | None = Field(description="Предложение обратиться в поддержку, если ответа нет в базе; иначе null")

    @property
    def status(self):
        if self.kind == "off_topic":
            return "off_topic"
        if self.kind == "clarify":
            return "clarify"
        found = [p.found for p in self.parts]
        if found and all(found):
            return "answered"
        if any(found):
            return "partial"
        return "not_found"

    def sources(self):
        return [s for p in self.parts for s in p.sources]

    def factual_text(self):
        lines = [self.message]
        for p in self.parts:
            lines += [p.summary, *p.conditions, *p.documents]
        return "\n".join(lines)

    def to_text(self):
        lines = [self.message] if self.message else []
        for p in self.parts:
            lines.append(f"\n▸ {p.question}\n{p.summary}")
            if p.conditions:
                lines.append("Условия:")
                lines += [f"  • {c}" for c in p.conditions]
            if p.documents:
                lines.append("Документы:")
                lines += [f"  • {d}" for d in p.documents]
            if p.sources:
                lines.append("Источник: " + "; ".join(f"{s.title} — {s.url}" for s in p.sources))
        if self.support_hint:
            lines.append(f"\n{self.support_hint}")
        return "\n".join(lines).strip()


class AnswerDraft(BaseModel):
    understanding: str = Field(description="Как понят запрос: продукт(ы), суть, что важно из профиля и истории")
    sub_questions: list[str] = Field(description="Все вопросы из сообщения пользователя по отдельности")
    evidence: list[Evidence] = Field(description="Дословные цитаты из базы знаний, на которых строится ответ")
    missing: list[str] = Field(description="Что из спрошенного в базе знаний не найдено")
    answer: Answer


class Triage(BaseModel):
    understanding: str = Field(description="Что хочет пользователь с учётом истории диалога")
    topic: Literal["insurance", "off_topic", "unclear"]
    products: list[ProductId]
    sub_questions: list[str] = Field(description="Самостоятельные подвопросы для поиска (1–4), пусто для off_topic")
    clarifying_question: str | None = Field(description="Только для unclear: один уточняющий вопрос")
    direct_reply: str | None = Field(description="Только для off_topic: вежливый короткий ответ без выдуманных фактов")
    new_user_facts: list[str] = Field(description="Новые факты о пользователе из его сообщения (машина, полисы, обстоятельства)")


class ListDocs(BaseModel):
    tool: Literal["list_docs"]
    folder: str = Field(description="Папка: kasko, osago, kasko-kompakt-minimum, kasko/cases или пустая строка для всех")


class GrepDocs(BaseModel):
    tool: Literal["grep"]
    pattern: str = Field(description="Регулярное выражение без учёта регистра; лучше основы слов: 'франшиз|угон'")
    folder: str = Field(description="Ограничить поиск папкой или пустая строка")


class ReadDoc(BaseModel):
    tool: Literal["read_doc"]
    doc_id: str = Field(description="id документа, например kasko/faq")
    start_line: int
    end_line: int


class ReportFindings(BaseModel):
    tool: Literal["report_findings"]
    found: bool
    evidence: list[Evidence] = Field(description="Дословные цитаты, отвечающие на подвопрос")
    notes: str = Field(description="Кратко: что найдено, чего нет, есть ли противоречия между источниками")


class NextStep(BaseModel):
    current_state: str = Field(description="Что уже известно и чего не хватает")
    plan_remaining_steps_brief: list[str] = Field(description="1–3 следующих шага")
    action: Union[ListDocs, GrepDocs, ReadDoc, ReportFindings] = Field(description="Выполнить первый шаг плана")


# --- Агент по корпусу data/corpus: ссылки на пункты вида doc_id#clause_id ---

Verdict = Literal["yes", "no", "depends", "info"]
DocType = Literal["any", "rules", "kid", "page", "law", "regulation", "tariff", "form", "info", "list"]
CorpusProduct = Literal["any", "kasko", "osago", "snpr", "gap", "ns", "service"]


class Citation(BaseModel):
    ref: str = Field(description="Ссылка на пункт из результатов инструментов: doc_id#clause_id, например rules/171.6#4.2.24")
    quote: str = Field(description="Дословная цитата из этого пункта или его подпунктов, до 300 символов")


class CorpusPart(BaseModel):
    question: str = Field(description="Подвопрос клиента, на который отвечает эта часть")
    found: bool = Field(description="false, если в найденном нет ответа на этот подвопрос")
    applicable: list[str] = Field(description="Что найденные пункты говорят именно о ситуации клиента: «пункт → вывод для клиента». Сначала есть ли риск или право, затем исключения и оговорки с их значениями")
    missing_facts: list[str] = Field(description="Обычно пусто. Только факт, которого нет ни в вопросе, ни в профиле, ни в client и без которого вывод сделать нельзя совсем. Общие оговорки — в conditions")
    verdict: Verdict = Field(description="Исход для клиента: yes — получит то, о чём спрашивает (выплату, ремонт, возврат, право); no — не получит; depends — только если missing_facts не пуст; info — справочный ответ")
    insurer_action: str = Field(description="Что сделает ВСК в этой ситуации, одной фразой: выплатит, организует ремонт, откажет, вправе отказать при условии…, вернёт премию…; для справочного вопроса может быть пусто")
    summary: str = Field(description="Суть ответа в 1–3 предложениях")
    conditions: list[str] = Field(description="Условия, исключения, сроки, суммы, шаги — только из найденного")
    citations: list[Citation] = Field(description="Пункты документов, на которых основан ответ")


class PartDecision(BaseModel):
    question: str = Field(description="Подвопрос клиента")
    found: bool = Field(description="false, если в найденном нет ответа на этот подвопрос")
    applicable: list[str] = Field(description="Что найденные пункты говорят о ситуации клиента: «пункт → вывод». Сначала исключения и основания для отказа, затем риск или право; со значениями (суммы, сроки, размеры)")
    missing_facts: list[str] = Field(description="Обычно пусто. Только факт, без которого вывод сделать нельзя совсем")
    verdict: Verdict = Field(description="Исход для клиента: yes — получит то, о чём спрашивает; no — не получит; depends — только если missing_facts не пуст; info — справочный вопрос")
    insurer_action: str = Field(description="Что сделает ВСК, одной фразой; для справочного вопроса может быть пусто")
    citations: list[Citation] = Field(description="Пункты документов (doc_id#clause_id из sources) и дословные цитаты из них")


class Decision(BaseModel):
    parts: list[PartDecision] = Field(description="По одной части на каждый подвопрос клиента")
    handoff: bool = Field(description="true — перевести на оператора: нет ответа на подвопрос, источники расходятся, вопрос о своём договоре без данных client или действие, которое ассистент не выполняет")


class PartText(BaseModel):
    summary: str = Field(description="Суть ответа для клиента в 1–3 предложениях: вывод и что сделает ВСК")
    conditions: list[str] = Field(description="Условия, исключения, сроки, суммы и шаги из решения — с числами, как в пунктах")


class AnswerText(BaseModel):
    message: str = Field(description="Короткое вступление для клиента")
    parts: list[PartText] = Field(description="Текст для каждой части решения, в том же порядке")


def source_lines(citations, sources):
    """Основание ответа для клиента: документ, дата утверждения, пункты со страницами и адрес первоисточника на vsk.ru."""
    by_doc = {}
    for citation in citations:
        source = sources.get(citation.ref)
        if not source:
            continue
        page = f"с. {source['page']}" if source["page"] else ""
        place = f"{source['place']} ({page})" if source["place"] and page else source["place"] or page
        by_doc.setdefault((source["title"], source["approved_at"], source["url"]), {})[place] = True
    lines = []
    for (title, approved_at, url), places in by_doc.items():
        date = ".".join(reversed(approved_at.split("-"))) if approved_at else ""
        approved = f" (утв. {date})" if date and date not in title else ""
        where = "; ".join(p for p in places if p)
        lines.append(f"  • {title}{approved}{', ' + where if where else ''}: {url}")
    return lines


HANDOFF_TEXT = f"Передаю ваш вопрос оператору ВСК — он проверит детали и ответит. {SUPPORT_CONTACT}"


class CorpusAnswer(BaseModel):
    kind: Literal["insurance", "off_topic", "clarify"] = Field(description="insurance — ответ по страхованию; off_topic — не по теме; clarify — нужен уточняющий вопрос")
    message: str = Field(description="Короткое вступление; для clarify — уточняющий вопрос")
    parts: list[CorpusPart] = Field(description="По одной части на каждый подвопрос; пусто для off_topic и clarify")
    handoff: bool = Field(description="true — перевести клиента на оператора: на подвопрос нет ответа в документах, источники расходятся, вопрос о своём договоре без данных client или действие, которое ассистент не выполняет")

    @property
    def status(self):
        if self.kind in ("off_topic", "clarify"):
            return self.kind
        found = [p.found for p in self.parts]
        if found and all(found):
            return "answered"
        return "partial" if any(found) else "not_found"

    def citations(self):
        return [c for p in self.parts for c in p.citations]

    def factual_text(self):
        lines = [self.message]
        for p in self.parts:
            lines += [p.insurer_action, p.summary, *p.conditions]
        return "\n".join(lines)

    def to_text(self, sources=None):
        lines = [self.message] if self.message else []
        verdicts = {"yes": "Да", "no": "Нет", "depends": "Зависит от условий", "info": ""}
        for p in self.parts:
            head = f"{verdicts[p.verdict]}. " if verdicts[p.verdict] else ""
            action = f" {p.insurer_action}" if p.insurer_action and p.found else ""
            lines.append(f"\n▸ {p.question}\n{head}{p.summary}{action}")
            lines += [f"  • {c}" for c in p.conditions]
            if p.citations and sources:
                lines += ["Основание:", *source_lines(p.citations, sources)]
            elif p.citations:
                lines.append("Основание: " + "; ".join(c.ref for c in p.citations))
        if self.handoff:
            lines.append(f"\n{HANDOFF_TEXT}")
        return "\n".join(lines).strip()


class Search(BaseModel):
    tool: Literal["search"]
    query: str = Field(description="Ключевые слова: термины документов и синонимы, без служебных слов")
    doc_type: DocType = Field(description="Фильтр по типу документа; any, если не уверен")
    product: CorpusProduct = Field(description="Жёсткий фильтр по продукту документа; any, если не уверен")


class Grep(BaseModel):
    tool: Literal["grep"]
    pattern: str = Field(description="Регулярное выражение без учёта регистра, лучше основы слов")
    doc_id: str = Field(description="Документ или префикс ('rules/171.6', 'kid/'); пусто — все действующие документы")


class ListDocs(BaseModel):
    tool: Literal["list_docs"]
    doc_type: DocType
    product: CorpusProduct


class Outline(BaseModel):
    tool: Literal["outline"]
    doc_id: str = Field(description="Документ, оглавление которого показать, например rules/171.6")


class ReadClause(BaseModel):
    tool: Literal["read"]
    ref: str = Field(description="doc_id#clause_id; пункт читается вместе с подпунктами, например rules/171.6#4.2")


class Related(BaseModel):
    tool: Literal["related"]
    ref: str = Field(description="doc_id#clause_id: показать родителя, пункты по ссылкам, определения терминов, связанные КИД")


class Program(BaseModel):
    tool: Literal["program"]
    name: str = Field(description="Название программы КАСКО из вопроса или профиля, например «Компакт», «Классика»")


class Client(BaseModel):
    tool: Literal["client"]


class AboutVsk(BaseModel):
    tool: Literal["about_vsk"]


class Topic(BaseModel):
    tool: Literal["topic"]
    name: str = Field(description="Тема или слова клиента: «угон», «стекло», «франшиза», «европротокол»")


RequestType = Literal["insurance_question", "own_contract_data", "contract_change", "other_person_data"]


class RequestClassification(BaseModel):
    request_types: list[RequestType] = Field(description="Что просит клиент, одно или несколько значений")


class Finish(BaseModel):
    tool: Literal["finish"]
    kind: Literal["answer", "clarify", "off_topic"]
    message: str = Field(description="answer — что найдено и чего нет по каждому подвопросу; clarify — уточняющий вопрос клиенту; off_topic — вежливый ответ")
    evidence: list[Citation] = Field(description="Дословные цитаты найденных пунктов, на которых будет строиться ответ")


class AgentStep(BaseModel):
    current_state: str = Field(description="Что уже известно и чего не хватает для полного ответа")
    plan_remaining_steps_brief: list[str] = Field(description="1–3 следующих шага")
    action: Union[Search, Grep, ListDocs, Outline, ReadClause, Related, Program, Client, Topic, AboutVsk, Finish] = Field(description="Выполнить первый шаг плана")
