from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from anthropic import types as anthropic_types
from anthropic.types import Message, TextBlock, Usage

from agent_squad.agents import AnthropicAgent, AnthropicAgentOptions
from agent_squad.classifiers import Classifier, ClassifierResult
from agent_squad.orchestrator import AgentSquad
from agent_squad.storage import InMemoryChatStorage
from agent_squad.types import ConversationMessage
from agent_squad.utils.message_content import iter_text_content, to_text_content

ThinkingBlock = getattr(anthropic_types, "ThinkingBlock", None)
REQUIRES_THINKING_BLOCK = pytest.mark.skipif(
    ThinkingBlock is None, reason="Anthropic SDK does not expose ThinkingBlock"
)

# anthropic installs its own ImageBlock response model only through the `anthropic[image]`
# extra. This stand-in has the same shape: `type == "image"`, no `text` attribute.
IMAGE_BLOCK = SimpleNamespace(
    type="image",
    source=SimpleNamespace(type="base64", media_type="image/png", data="iVBORw0KGgo="),
)
MIXED_BLOCKS = [
    TextBlock(type="text", text="Here is the chart."),
    IMAGE_BLOCK,
    TextBlock(type="text", text="  Two panels."),
]
MIXED_HISTORY = [
    {"type": "text", "text": "[testagent] Here is the chart."},
    {"type": "text", "text": "  Two panels."},
]


def sdk_message(content):
    """Build an SDK reply whose content may hold typed blocks the SDK model cannot validate."""
    reply = Message(
        id="msg_test",
        type="message",
        role="assistant",
        content=[block for block in content if isinstance(block, dict)] or [TextBlock(type="text", text="-")],
        model="test-model",
        stop_reason="end_turn",
        stop_sequence=None,
        usage=Usage(input_tokens=1, output_tokens=1),
    )
    reply.content = list(content)
    return reply


def image_only_reply():
    reply = sdk_message([])
    reply.content = [IMAGE_BLOCK]
    return reply


@pytest.fixture
def storage():
    with patch("agent_squad.utils.logger"):
        yield InMemoryChatStorage()


@pytest.fixture
def squad_and_agent():
    agent = AnthropicAgent(AnthropicAgentOptions(name="TestAgent", description="Test agent", api_key="test-api-key"))
    classifier = Mock(classify=AsyncMock(return_value=ClassifierResult(selected_agent=agent, confidence=1)))
    squad = AgentSquad(classifier=classifier)
    squad.add_agent(agent)
    return squad, agent


def test_to_text_content_keeps_text_blocks_in_order():
    assert to_text_content([{"text": "legacy"}, *MIXED_BLOCKS]) == [
        {"type": "text", "text": "legacy"},
        {"type": "text", "text": "Here is the chart."},
        {"type": "text", "text": "  Two panels."},
    ]


def test_to_text_content_drops_non_text_and_non_string_blocks():
    content = [
        {"type": "thinking", "text": "internal"},
        {"type": "text", "text": 7},
        {"text": None},
        IMAGE_BLOCK,
        TextBlock(type="text", text="kept"),
    ]
    assert to_text_content(content) == [{"type": "text", "text": "kept"}]


def test_to_text_content_keeps_cache_control():
    block = {"type": "text", "text": "cached", "cache_control": {"type": "ephemeral"}}
    assert to_text_content([block]) == [{"type": "text", "text": "cached", "cache_control": {"type": "ephemeral"}}]


def test_iter_text_content_skips_image_blocks():
    assert list(iter_text_content(MIXED_BLOCKS)) == ["Here is the chart.", "  Two panels."]


@pytest.mark.asyncio
async def test_fetch_all_chats_merges_sdk_text_blocks_without_mutating_the_record(storage):
    stored = [TextBlock(type="text", text="First"), IMAGE_BLOCK, TextBlock(type="text", text="Second")]
    await storage.save_chat_message("user", "session", "img-agent", ConversationMessage(role="assistant", content=stored))

    for _ in range(2):
        result = await storage.fetch_all_chats("user", "session")
        assert len(result) == 1
        assert result[0].content == [
            {"type": "text", "text": "[img-agent] First"},
            {"type": "text", "text": "Second"},
        ]

    original = await storage.fetch_chat("user", "session", "img-agent")
    assert original[0].content == stored
    assert original[0].content[0] is stored[0]


@pytest.mark.asyncio
async def test_fetch_all_chats_keeps_legacy_dictionary_blocks(storage):
    content = [{"text": "first", "type": "text"}, {"text": "second"}, {"image": "example"}]
    await storage.save_chat_message("user", "session", "agent1", ConversationMessage(role="assistant", content=content))

    for _ in range(2):
        result = await storage.fetch_all_chats("user", "session")
        assert result[0].content == [
            {"type": "text", "text": "[agent1] first"},
            {"type": "text", "text": "second"},
        ]

    stored = await storage.fetch_chat("user", "session", "agent1")
    assert stored[0].content == content


@pytest.mark.asyncio
async def test_fetch_all_chats_omits_a_reply_without_text(storage):
    await storage.save_chat_message("user", "session", "agent1", ConversationMessage(role="user", content=[{"text": "hi"}]))
    await storage.save_chat_message("user", "session", "agent1", ConversationMessage(role="assistant", content=[IMAGE_BLOCK]))

    result = await storage.fetch_all_chats("user", "session")

    assert [message.role for message in result] == ["user", "assistant"]
    assert result[1].content == []


@pytest.mark.asyncio
async def test_route_request_replays_mixed_sdk_blocks_after_two_reads(squad_and_agent):
    squad, agent = squad_and_agent
    replies = [sdk_message(MIXED_BLOCKS), sdk_message([TextBlock(type="text", text="Second reply")])]
    classifier_history = []

    async def classify(input_text, chat_history):
        classifier_history.append(list(chat_history))
        return ClassifierResult(selected_agent=agent, confidence=1)

    squad.classifier = Mock(classify=AsyncMock(side_effect=classify))

    with patch.object(agent.client.messages, "create", side_effect=replies) as create:
        first = await squad.route_request("draw a chart", "user", "session")
        second = await squad.route_request("thank you", "user", "session")

    assert first.output.content == MIXED_BLOCKS
    assert second.output.content == replies[1].content
    assert create.call_count == 2
    # The request is built from the per-agent history, so it carries the SDK objects
    # themselves (text blocks in order, the image block left out).
    assert create.call_args.kwargs["messages"] == [
        {"role": "user", "content": "draw a chart"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "Here is the chart."},
            {"type": "text", "text": "  Two panels."},
        ]},
        {"role": "user", "content": "thank you"},
    ]

    # The classifier sees text only: no image block, no duplicated prefix, order kept.
    turn_two_history = classifier_history[1]
    assert turn_two_history[1].content == MIXED_HISTORY
    assert Classifier.format_messages(turn_two_history) == (
        "user: draw a chart\nassistant: [testagent] Here is the chart."
    )

    # The per-agent record still holds the SDK objects from the first reply.
    stored = await squad.storage.fetch_chat("user", "session", agent.id)
    assert stored[1].content == MIXED_BLOCKS


@REQUIRES_THINKING_BLOCK
@pytest.mark.asyncio
async def test_route_request_does_not_replay_thinking_text(squad_and_agent):
    squad, agent = squad_and_agent
    thinking = ThinkingBlock(type="thinking", thinking="secret chain", signature="sig")
    replies = [
        sdk_message([thinking, TextBlock(type="text", text="Visible answer")]),
        sdk_message([TextBlock(type="text", text="Second reply")]),
    ]
    history_seen = {}

    async def classify(input_text, chat_history):
        history_seen["history"] = chat_history
        return ClassifierResult(selected_agent=agent, confidence=1)

    squad.classifier = Mock(classify=AsyncMock(side_effect=classify))

    with patch.object(agent.client.messages, "create", side_effect=replies) as create:
        await squad.route_request("question", "user", "session")
        await squad.route_request("follow-up", "user", "session")

    assert create.call_args.kwargs["messages"][1] == {
        "role": "assistant",
        "content": "Visible answer",
    }
    assert history_seen["history"][1].content == [{"type": "text", "text": "[testagent] Visible answer"}]
    assert "secret chain" not in repr(history_seen["history"][1].content)
    assert "secret chain" not in Classifier.format_messages(history_seen["history"])


@pytest.mark.asyncio
@pytest.mark.parametrize("blocks", [[], [IMAGE_BLOCK], [{"type": "thinking", "thinking": "private"}]])
async def test_classifier_skips_replies_without_visible_text(storage, blocks):
    question = ConversationMessage(role="user", content=[{"text": "hello"}])
    reply = ConversationMessage(role="assistant", content=blocks)
    await storage.save_chat_message("user", "session", "agent", question)
    await storage.save_chat_message("user", "session", "agent", reply)

    history = await storage.fetch_all_chats("user", "session")
    assert Classifier.format_messages(history) == "user: hello"
