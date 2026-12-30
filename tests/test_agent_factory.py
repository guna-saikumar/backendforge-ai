import pytest

from agents.base import AgentConfig, AgentRole
from agents.factory import AgentFactory

from llm.base import (
    BaseLLM,
    LLMResponse,
    ToolCall
)

from tools.registry import ToolRegistry
from tools.executor import ToolExecutor
from tools.system import register_system_tools


class MockLLM(BaseLLM):

    async def generate(
        self,
        messages,
        tools=None
    ):

        return LLMResponse(
            content="Mock agent response",
            model="mock",
            provider="mock"
        )


@pytest.fixture
def factory(tmp_path):

    prompt_directory = tmp_path / "prompts"

    prompt_directory.mkdir()

    (
        prompt_directory / "backend.txt"
    ).write_text(
        "You are a backend agent.",
        encoding="utf-8"
    )

    registry = ToolRegistry()

    register_system_tools(registry)

    executor = ToolExecutor(
        registry=registry
    )

    return AgentFactory(
        llm=MockLLM(),
        tool_registry=registry,
        tool_executor=executor,
        prompt_directory=prompt_directory
    )


@pytest.fixture
def config():

    return AgentConfig(
        name="backend_agent",
        display_name="Backend Agent",
        role=AgentRole.BACKEND,
        description="Test backend agent",
        prompt_file="backend.txt",
        allowed_tools=[
            "get_python_version"
        ]
    )


def test_create_agent(factory, config):

    agent = factory.create(config)

    assert agent.name == "Backend Agent"


def test_restricted_tools(factory, config):

    agent = factory.create(config)

    assert agent.registry.list_tools() == [
        "get_python_version"
    ]


def test_disabled_agent(factory, config):

    disabled = config.model_copy(
        update={"enabled": False}
    )

    with pytest.raises(PermissionError):

        factory.create(disabled)


def test_unknown_tool(factory, config):

    invalid = config.model_copy(
        update={
            "allowed_tools": [
                "unknown_tool"
            ]
        }
    )

    with pytest.raises(KeyError):

        factory.create(invalid)


def test_prompt_traversal(factory, config):

    invalid = config.model_copy(
        update={
            "prompt_file": "../outside.txt"
        }
    )

    with pytest.raises(PermissionError):

        factory.create(invalid)


def test_recursive_delegation_blocked(
    factory,
    config
):

    invalid = config.model_copy(
        update={
            "allowed_tools": [
                "delegate_task"
            ]
        }
    )

    with pytest.raises(PermissionError):

        factory.create(invalid)


@pytest.mark.asyncio
async def test_unauthorized_execution(
    factory,
    config
):

    agent = factory.create(config)

    result = await agent.tool_handler.executor.execute(
        ToolCall(
            id="call_1",
            name="calculate",
            arguments=(
                '{"operation":"add","a":1,"b":2}'
            )
        )
    )

    assert result["success"] is False


@pytest.mark.asyncio
async def test_shared_execution_counter(
    factory,
    config
):

    first = factory.create(config)

    second = factory.create(config)

    await first.tool_handler.executor.execute(
        ToolCall(
            id="call_1",
            name="get_python_version",
            arguments="{}"
        )
    )

    assert (
        second.tool_handler.executor.execution_count
        == 1
    )