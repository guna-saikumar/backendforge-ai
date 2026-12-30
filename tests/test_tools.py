import pytest

from llm.base import ToolCall

from tools.registry import ToolRegistry
from tools.executor import ToolExecutor
from tools.system import register_system_tools


@pytest.fixture
def executor():

    registry = ToolRegistry()

    register_system_tools(registry)

    return ToolExecutor(registry)


@pytest.mark.asyncio
async def test_python_version(executor):

    result = await executor.execute(
        ToolCall(
            id="call_1",
            name="get_python_version",
            arguments="{}"
        )
    )

    assert result["success"] is True
    assert "version" in result["data"]


@pytest.mark.asyncio
async def test_calculator(executor):

    result = await executor.execute(
        ToolCall(
            id="call_2",
            name="calculate",
            arguments="""
            {
                "operation": "multiply",
                "a": 25,
                "b": 40
            }
            """
        )
    )

    assert result["success"] is True
    assert result["data"]["result"] == 1000


@pytest.mark.asyncio
async def test_unknown_tool(executor):

    result = await executor.execute(
        ToolCall(
            id="call_3",
            name="unknown_tool",
            arguments="{}"
        )
    )

    assert result["success"] is False


@pytest.mark.asyncio
async def test_invalid_arguments(executor):

    result = await executor.execute(
        ToolCall(
            id="call_4",
            name="calculate",
            arguments='{"operation": "add"}'
        )
    )

    assert result["success"] is False


@pytest.mark.asyncio
async def test_division_by_zero(executor):

    result = await executor.execute(
        ToolCall(
            id="call_5",
            name="calculate",
            arguments="""
            {
                "operation": "divide",
                "a": 10,
                "b": 0
            }
            """
        )
    )

    assert result["success"] is False


@pytest.mark.asyncio
async def test_tool_limit(executor):

    executor.max_calls = 1

    call = ToolCall(
        id="call_6",
        name="get_python_version",
        arguments="{}"
    )

    first = await executor.execute(call)
    second = await executor.execute(call)

    assert first["success"] is True
    assert second["success"] is False