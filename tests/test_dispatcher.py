import pytest

from agents.base import AgentConfig, AgentRole
from agents.registry import AgentRegistry

from core.dispatcher import AgentDispatcher

from llm.base import LLMResponse, ToolCall

from tools.base import Tool
from tools.registry import ToolRegistry
from tools.executor import ToolExecutor


class MockAgent:

    async def run(self, task):

        return LLMResponse(
            content=f"Completed: {task}",
            model="mock-model",
            provider="mock",
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150
        )


class MockFactory:

    def create(self, config):

        return MockAgent()


@pytest.fixture
def dispatcher():

    registry = AgentRegistry()

    registry.register(
        AgentConfig(
            name="backend_agent",
            display_name="Backend Agent",
            role=AgentRole.BACKEND,
            description="Mock backend agent",
            prompt_file="backend.txt"
        )
    )

    return AgentDispatcher(
        registry=registry,
        factory=MockFactory(),
        max_delegations=2
    )


@pytest.mark.asyncio
async def test_dispatch_agent(dispatcher):

    result = await dispatcher.dispatch(
        "backend_agent",
        "Create a health endpoint"
    )

    assert result.success is True

    assert "Completed" in result.content


@pytest.mark.asyncio
async def test_unknown_agent(dispatcher):

    result = await dispatcher.dispatch(
        "unknown_agent",
        "Test task"
    )

    assert result.success is False


@pytest.mark.asyncio
async def test_delegation_limit(dispatcher):

    await dispatcher.dispatch(
        "backend_agent",
        "Task 1"
    )

    await dispatcher.dispatch(
        "backend_agent",
        "Task 2"
    )

    result = await dispatcher.dispatch(
        "backend_agent",
        "Task 3"
    )

    assert result.success is False

    assert result.error == (
        "Delegation limit reached."
    )


@pytest.mark.asyncio
async def test_token_aggregation(dispatcher):

    await dispatcher.dispatch(
        "backend_agent",
        "Task 1"
    )

    await dispatcher.dispatch(
        "backend_agent",
        "Task 2"
    )

    assert dispatcher.total_tokens == 300


@pytest.mark.asyncio
async def test_reset(dispatcher):

    await dispatcher.dispatch(
        "backend_agent",
        "Task 1"
    )

    dispatcher.reset()

    assert dispatcher.delegation_count == 0

    assert dispatcher.total_tokens == 0


@pytest.mark.asyncio
async def test_empty_task(dispatcher):

    result = await dispatcher.dispatch(
        "backend_agent",
        ""
    )

    assert result.success is False


@pytest.mark.asyncio
async def test_async_tool_execution():

    async def handler():

        return {"message": "Async tool completed"}

    registry = ToolRegistry()

    registry.register(
        Tool(
            name="async_test",
            description="Test async execution",
            parameters={
                "type": "object",
                "properties": {},
                "additionalProperties": False
            },
            handler=handler
        )
    )

    executor = ToolExecutor(
        registry=registry
    )

    result = await executor.execute(
        ToolCall(
            id="call_1",
            name="async_test",
            arguments="{}"
        )
    )

    assert result["success"] is True

    assert result["data"]["message"] == (
        "Async tool completed"
    )