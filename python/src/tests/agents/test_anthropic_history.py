from unittest.mock import AsyncMock, Mock, patch

import pytest
from anthropic import types as anthropic_types
from anthropic.types import Message, TextBlock, Usage

from agent_squad.agents import AnthropicAgent, AnthropicAgentOptions
from agent_squad.classifiers import Classifier, ClassifierResult
from agent_squad.orchestrator import AgentSquad
from agent_squad.types import ConversationMessage


SDK_TEXT_BLOCKS = [
    TextBlock(type="text", text="First\n"),
    TextBlock(type="text", text="  Second"),
    TextBlock(type="text", text="Third"),
]
EXPECTED_TEXT_HISTORY = [
    {"type": "text", "text": "First\n"},
    {"type": "text", "text": "  Second"},
    {"type": "text", "text": "Third"},
]
ThinkingBlock = getattr(anthropic_types, "ThinkingBlock", None)
SDK_THINKING_BLOCKS = [
    ThinkingBlock(type="thinking", thinking="internal", signature="test-signature")
] if ThinkingBlock is not None else []
REQUIRES_THINKING_BLOCK = pytest.mark.skipif(
    ThinkingBlock is None, reason="Anthropic SDK does not expose ThinkingBlock"
)


def blocks_first_text(blocks):
    for block in blocks:
        text = block.get("text") if isinstance(block, dict) else getattr(block, "text", None)
        if isinstance(text, str):
            return text
    return ""


def message(content):
    return Message(
        id="msg_test",
        type="message",
        role="assistant",
        content=content,
        model="test-model",
        stop_reason="end_turn",
        stop_sequence=None,
        usage=Usage(input_tokens=1, output_tokens=1),
    )


@pytest.fixture
def squad_and_agent():
    agent = AnthropicAgent(
        AnthropicAgentOptions(name="TestAgent", description="Test agent", api_key="test-api-key")
    )
    classifier = Mock(classify=AsyncMock(return_value=ClassifierResult(selected_agent=agent, confidence=1)))
    squad = AgentSquad(classifier=classifier)
    squad.add_agent(agent)
    return squad, agent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("blocks", "history_content"),
    [
        pytest.param(SDK_TEXT_BLOCKS, EXPECTED_TEXT_HISTORY, id="ordered-sdk-text-blocks"),
        pytest.param(
            [TextBlock(type="text", text=""), *SDK_TEXT_BLOCKS],
            EXPECTED_TEXT_HISTORY,
            id="leading-empty-text",
        ),
        pytest.param(
            [*SDK_THINKING_BLOCKS, *SDK_TEXT_BLOCKS],
            EXPECTED_TEXT_HISTORY,
            marks=REQUIRES_THINKING_BLOCK,
            id="mixed-sdk-text-and-thinking-blocks",
        ),
        pytest.param([TextBlock(type="text", text="Only text")], "Only text", id="single-sdk-text-block"),
        pytest.param([TextBlock(type="text", text="")], None, id="empty-sdk-text-block"),
        pytest.param([], "No final response generated", id="empty-sdk-response"),
        pytest.param(
            SDK_THINKING_BLOCKS,
            None,
            marks=REQUIRES_THINKING_BLOCK,
            id="nontext-sdk-response",
        ),
    ],
)
async def test_route_request_replays_nonstreaming_anthropic_history(squad_and_agent, blocks, history_content):
    squad, agent = squad_and_agent
    first_message = message(blocks)
    second_message = message([TextBlock(type="text", text="Second reply")])
    with patch.object(agent.client.messages, "create", side_effect=[first_message, second_message]) as create:
        first = await squad.route_request("first question", "user", "session")
        second = await squad.route_request("follow-up", "user", "session")

    expected_output = blocks or [{"text": "No final response generated"}]
    assert first.output.content == expected_output
    assert create.call_count == 2, second.output.content
    assert second.output.content == second_message.content
    expected_messages = [{"role": "user", "content": "first question"}]
    if history_content is not None:
        expected_messages.append({"role": "assistant", "content": history_content})
    expected_messages.append({"role": "user", "content": "follow-up"})
    assert create.call_args.kwargs["messages"] == expected_messages

    history = squad.classifier.classify.call_args.args[1]
    # Shared history is text dictionaries only. The stored reply is merged block by
    # block: every text block becomes {"type": "text", "text": ...}, the agent prefix is
    # added once to the first block, and non-text blocks are left out. The classifier
    # then reads only that first block, so thinking text can never reach it.
    expected_history = []
    for block in blocks or [{"text": "No final response generated"}]:
        if isinstance(block, dict):
            if block.get("type", "text") == "text" and isinstance(block.get("text"), str):
                expected_history.append({"type": "text", "text": block["text"]})
        elif getattr(block, "type", None) == "text" and isinstance(getattr(block, "text", None), str):
            expected_history.append({"type": "text", "text": block.text})
    assert [message.role for message in history] == ["user", "assistant"]
    if not expected_history:
        # Nothing to replay: the merged reply is empty, the message itself is kept.
        assert history[1].content == []
        # Classifier.format_messages still indexes content[0]; an empty merged reply is
        # outside this change, so only the stored shape is pinned here.
        return

    expected_history[0] = {**expected_history[0], "text": f"[{agent.id}] {expected_history[0]['text']}"}
    assert history[1].content == expected_history
    first_text = blocks_first_text(blocks or [{"text": "No final response generated"}])
    assert Classifier.format_messages(history) == f"user: first question\nassistant: [{agent.id}] {first_text}"


@pytest.mark.asyncio
async def test_route_request_replays_legacy_dictionary_history(squad_and_agent):
    squad, agent = squad_and_agent
    await squad.save_message(
        ConversationMessage(role="user", content=[{"text": "first question"}]), "user", "session", agent
    )
    await squad.save_message(
        ConversationMessage(
            role="assistant",
            content=[
                {"text": "First"},
                {"type": "thinking", "text": "internal"},
                {"type": "text", "text": "Second"},
            ],
        ),
        "user",
        "session",
        agent,
    )

    with patch.object(agent.client.messages, "create", return_value=message([])) as create:
        await squad.route_request("follow-up", "user", "session")

    assert create.call_args.kwargs["messages"] == [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": [{"type": "text", "text": "First"}, {"type": "text", "text": "Second"}]},
        {"role": "user", "content": "follow-up"},
    ]
