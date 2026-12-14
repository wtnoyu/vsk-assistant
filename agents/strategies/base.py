from dataclasses import dataclass, field

from agents.guards import check_answer
from agents.prompts import render_request


@dataclass
class AskRequest:
    question: str
    history: list = field(default_factory=list)
    profile: str | None = None
    memory: str | None = None
    session: object | None = None
    today: str | None = None
    state: dict | None = None

    @property
    def client(self):
        """Запись клиента текущей сессии из базы ВСК (ClientDB, только свои строки). None — клиент не идентифицирован.
        Это единственный источник сведений о клиенте и его договорах: слова клиента о своём договоре не проверены."""
        return self.session.record() if self.session else None

    def context_text(self):
        return render_request(self)


@dataclass
class AskResult:
    answer: object
    evidence: list
    guard: dict
    user_facts: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)
    state: dict | None = None

    def text(self):
        return self.answer.to_text(self.sources) if self.sources else self.answer.to_text()


def finalize(draft, request, store, user_facts=None):
    guard = check_answer(draft.answer, draft.evidence, store, request.context_text())
    return AskResult(answer=draft.answer, evidence=draft.evidence, guard=guard, user_facts=user_facts or [])
