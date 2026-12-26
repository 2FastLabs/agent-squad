import pytest

from agent_squad.agents import Agent, AgentOptions, ChainAgent, ChainAgentOptions
from agent_squad.classifiers import Classifier, ClassifierResult
from agent_squad.orchestrator import AgentSquad
from agent_squad.storage import InMemoryChatStorage
from agent_squad.types import ConversationMessage, ParticipantRole


class BlockingFilter(Agent):
    def __init__(self):
        super().__init__(AgentOptions(name="filter", description="blocks SECRET"))

    async def process_request(self, input_text, user_id, session_id, chat_history, additional_params=None):
        if "SECRET" in input_text:
            return None
        return ConversationMessage(
            role=ParticipantRole.ASSISTANT.value,
            content=[{"text": input_text}],
        )


class RecordingAgent(Agent):
    def __init__(self):
        super().__init__(AgentOptions(name="llm", description="records history"))
        self.histories = []

    async def process_request(self, input_text, user_id, session_id, chat_history, additional_params=None):
        self.histories.append(list(chat_history))
        return ConversationMessage(
            role=ParticipantRole.ASSISTANT.value,
            content=[{"text": "answer"}],
        )


class PickChain(Classifier):
    async def process_request(self, input_text, chat_history):
        return ClassifierResult(selected_agent=self.agents["chain"], confidence=1.0)


def _history_text(messages):
    parts = []
    for message in messages:
        for item in message.content or []:
            if isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
    return "\n".join(parts)


@pytest.mark.asyncio
async def test_blocked_input_is_not_stored_or_replayed():
    llm = RecordingAgent()
    chain = ChainAgent(ChainAgentOptions(
        name="chain",
        description="filter then llm",
        agents=[BlockingFilter(), llm],
    ))
    storage = InMemoryChatStorage()
    orchestrator = AgentSquad(storage=storage, classifier=PickChain())
    orchestrator.add_agent(chain)

    await orchestrator.route_request("my SECRET value", "user", "session")

    stored = await storage.fetch_chat("user", "session", "chain")
    assert "SECRET" not in _history_text(stored)
    assert llm.histories == []

    await orchestrator.route_request("hello again", "user", "session")

    assert len(llm.histories) == 1
    assert "SECRET" not in _history_text(llm.histories[0])


@pytest.mark.asyncio
async def test_allowed_input_is_still_stored():
    llm = RecordingAgent()
    chain = ChainAgent(ChainAgentOptions(
        name="chain",
        description="filter then llm",
        agents=[BlockingFilter(), llm],
    ))
    storage = InMemoryChatStorage()
    orchestrator = AgentSquad(storage=storage, classifier=PickChain())
    orchestrator.add_agent(chain)

    await orchestrator.route_request("ordinary question", "user", "session")

    stored = await storage.fetch_chat("user", "session", "chain")
    assert "ordinary question" in _history_text(stored)
    assert len(llm.histories) == 1
