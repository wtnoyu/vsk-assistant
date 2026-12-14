import json
import os

from agents.guards import check_answer, guard_ok
from agents.prompts import COMPOSER, GUARD_FEEDBACK, RESEARCH_FORCE_FINISH, RESEARCHER, TRIAGE
from agents.schema import Answer, AnswerDraft, NextStep, ReportFindings, Triage
from agents.strategies.base import AskResult
from agents.tools import ToolError

DEFAULT_MAX_STEPS = 6
MAX_SUB_QUESTIONS = 4


class AgentStrategy:
    name = "agent"

    def __init__(self, llm, store, max_steps=None):
        self.llm = llm
        self.store = store
        self.max_steps = max_steps or int(os.environ.get("AGENT_MAX_STEPS", DEFAULT_MAX_STEPS))

    def answer(self, request, trace):
        triage = self.llm.complete("triage", TRIAGE.format(catalog=self.store.index_text), [{"role": "user", "content": request.context_text()}], Triage, trace)
        if triage.topic == "off_topic":
            reply = Answer(kind="off_topic", message=triage.direct_reply or "Я помогаю с вопросами по КАСКО и ОСАГО.", parts=[], support_hint=None)
            return AskResult(answer=reply, evidence=[], guard=check_answer(reply, [], self.store, request.context_text()), user_facts=triage.new_user_facts)
        if triage.topic == "unclear" and triage.clarifying_question:
            reply = Answer(kind="clarify", message=triage.clarifying_question, parts=[], support_hint=None)
            return AskResult(answer=reply, evidence=[], guard=check_answer(reply, [], self.store, request.context_text()), user_facts=triage.new_user_facts)

        sub_questions = triage.sub_questions[:MAX_SUB_QUESTIONS] or [request.question]
        findings = [(q, self.research(q, request, trace)) for q in sub_questions]
        draft = self.compose(request, findings, trace, feedback=None)
        guard = check_answer(draft.answer, draft.evidence, self.store, request.context_text())
        if not guard_ok(guard):
            trace.note("guard.failed", **guard)
            draft = self.compose(request, findings, trace, feedback=guard)
            guard = check_answer(draft.answer, draft.evidence, self.store, request.context_text())
        return AskResult(answer=draft.answer, evidence=draft.evidence, guard=guard, user_facts=triage.new_user_facts)

    def research(self, sub_question, request, trace):
        system = RESEARCHER.format(catalog=self.store.index_text)
        task = f"Подвопрос: {sub_question}"
        if request.profile:
            task += f"\n\nПрофиль клиента (для понимания контекста):\n{request.profile}"
        messages = [{"role": "user", "content": task}]
        for step in range(self.max_steps):
            name = f"research[{sub_question[:40]}].step{step}"
            decision = self.llm.complete(name, system, messages, NextStep, trace)
            action = decision.action
            if isinstance(action, ReportFindings):
                return action
            try:
                result, ok = self.store.execute(action), True
            except ToolError as error:
                result, ok = f"Ошибка: {error}", False
            trace.tool_call(name, action.model_dump(), result, ok)
            messages += [
                {"role": "assistant", "content": decision.model_dump_json()},
                {"role": "user", "content": f"Результат {action.tool}:\n{result}"},
            ]
        messages.append({"role": "user", "content": RESEARCH_FORCE_FINISH})
        return self.llm.complete(f"research[{sub_question[:40]}].final", system, messages, ReportFindings, trace)

    def compose(self, request, findings, trace, feedback):
        rendered = [
            {"sub_question": q, "found": f.found, "notes": f.notes, "evidence": [e.model_dump() for e in f.evidence]}
            for q, f in findings
        ]
        system = COMPOSER.format(findings=json.dumps(rendered, ensure_ascii=False, indent=1))
        messages = [{"role": "user", "content": request.context_text()}]
        if feedback:
            messages.append({"role": "user", "content": GUARD_FEEDBACK.format(
                numbers=feedback["ungrounded_numbers"], quotes=feedback["unverified_quotes"], sources=feedback["unknown_sources"],
            )})
        return self.llm.complete("compose" + (".repair" if feedback else ""), system, messages, AnswerDraft, trace)
