import pytest

from agents.actor import ActorAgent

from llm.base import (
    BaseLLM,
    Message,
    LLMResponse,
    ToolCall
)

from llm.context_manager import ContextManager
from llm.tool_calling import ToolCallingHandler

from tools.registry import ToolRegistry
from tools.executor import ToolExecutor
from tools.system import register_system_tools


class MockLLM(BaseLLM):

    def __init__(self):

        self.calls = 0

    async def generate(
        self,
        messages: list[Message],
        tools: list[dict] | None = None
    ) -> LLMResponse:

        self.calls += 1

        if self.calls == 1:

            return LLMResponse(
                model="mock-model",
                provider="mock",

                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="get_python_version",
                        arguments="{}"
                    )
                ],

                total_tokens=100
            )

        assert messages[-1].role == "tool"

        return LLMResponse(
            content="Python version retrieved.",
            model="mock-model",
            provider="mock",
            total_tokens=50
        )


@pytest.fixture
def agent():

    registry = ToolRegistry()

    register_system_tools(registry)

    executor = ToolExecutor(registry)

    return ActorAgent(
        llm=MockLLM(),
        system_prompt="You are BackendForge AI.",
        registry=registry,

        tool_handler=ToolCallingHandler(
            executor
        ),

        context_manager=ContextManager()
    )


@pytest.mark.asyncio
async def test_agent_tool_calling(agent):

    response = await agent.run(
        "Check my Python version."
    )

    assert response.content == (
        "Python version retrieved."
    )

    assert agent.llm.calls == 2


@pytest.mark.asyncio
async def test_total_tokens(agent):

    response = await agent.run(
        "Check my Python version."
    )

    assert response.total_tokens == 150


@pytest.mark.asyncio
async def test_tool_message_history(agent):

    await agent.run(
        "Check my Python version."
    )

    roles = [
        message.role
        for message in agent.messages
    ]

    assert roles == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant"
    ]


@pytest.mark.asyncio
async def test_reset(agent):

    await agent.run(
        "Check my Python version."
    )

    agent.reset()

    assert len(agent.messages) == 1


def test_context_manager():

    manager = ContextManager(
        max_characters=500
    )

    messages = [
        Message(
            role="system",
            content="System instructions"
        ),
        Message(
            role="user",
            content="Old question"
        ),
        Message(
            role="assistant",
            content="x" * 1000
        ),
        Message(
            role="user",
            content="Latest question"
        )
    ]

    result = manager.prepare(messages)

    assert len(result) == 2
    assert result[0].role == "system"
    assert result[-1].content == "Latest question"