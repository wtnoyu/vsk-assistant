STRATEGIES = ("full_context", "agent", "corpus_agent", "intent_agent")
MIN_CONTEXT = {"full_context": 65536, "corpus_agent": 65536, "intent_agent": 4096}


def build_store(name):
    """Агент corpus_agent работает по data/corpus, остальные стратегии — по страницам сайта data/docs.
    intent_agent хранилища не использует: ответ собирается из каталога data/kb."""
    if name == "intent_agent":
        return None
    if name == "corpus_agent":
        from agents.corpus_store import CorpusStore

        return CorpusStore()
    from agents.tools import DocStore

    return DocStore()


def build_strategy(name, llm, store, **options):
    if name == "full_context":
        from agents.strategies.full_context import FullContextStrategy

        return FullContextStrategy(llm, store)
    if name == "agent":
        from agents.strategies.agent import AgentStrategy

        return AgentStrategy(llm, store)
    if name == "corpus_agent":
        from agents.strategies.corpus_agent import CorpusAgentStrategy

        return CorpusAgentStrategy(llm, store)
    if name == "intent_agent":
        from agents.strategies.intent_agent import IntentAgentStrategy

        return IntentAgentStrategy(llm, store, **options)
    raise ValueError(f"Неизвестная стратегия '{name}'. Доступны: {', '.join(STRATEGIES)}")
