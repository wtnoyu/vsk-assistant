from agents.prompts import FULL_CONTEXT
from agents.schema import AnswerDraft
from agents.strategies.base import finalize


class FullContextStrategy:
    name = "full_context"

    def __init__(self, llm, store):
        self.llm = llm
        self.store = store
        self.system = FULL_CONTEXT.format(corpus=store.full_text())

    def answer(self, request, trace):
        messages = [{"role": "user", "content": request.context_text()}]
        draft = self.llm.complete("full_context.answer", self.system, messages, AnswerDraft, trace)
        return finalize(draft, request, self.store)
