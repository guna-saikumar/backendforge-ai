import asyncio
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agents.base import AgentConfig, AgentResult, AgentRole
from agents.registry import AgentRegistry
from core.task_executor import TaskExecutor
from core.task_models import (
    PlannedTask, TaskPlan, TaskReport, TaskStatus, validate_plan
)
from core.task_planner import TaskPlanner
from core.task_store import TaskStore
from llm.base import LLMResponse
from llm.router import ProviderUnavailableError


def task(task_id, dependencies=(), agent="backend_agent"):
    return PlannedTask(
        id=task_id, title=f"Task {task_id}", agent_name=agent,
        description=f"Implement {task_id} in demo/", dependencies=list(dependencies)
    )


def plan(*tasks):
    return TaskPlan(tasks=list(tasks))


def report(success=True):
    return TaskReport(
        success=success, summary="Completed implementation" if success else "Incomplete",
        verification="Mock result", artifacts=["demo/main.py"]
    )


def response(success=True):
    return AgentResult(
        agent_name="backend_agent", success=True, content=report(success).model_dump_json(),
        model="mock", total_tokens=25
    )


class MockDispatcher:
    def __init__(self, answers, max_delegations=10):
        self.answers = iter(answers)
        self.calls = []
        self.max_delegations = max_delegations
        self.max_task_characters = 12000
        self.delegation_count = 0

    def reset(self):
        self.delegation_count = 0

    async def dispatch(self, name, instruction, *, structured_report=False):
        assert structured_report is True
        self.delegation_count += 1
        self.calls.append((name, instruction))
        result = next(self.answers)
        if isinstance(result, BaseException):
            raise result
        return result


@pytest.fixture
def registry():
    registry = AgentRegistry()
    registry.register(AgentConfig(
        name="backend_agent", display_name="Backend Agent", role=AgentRole.BACKEND,
        description="Backend development", prompt_file="backend.txt"
    ))
    registry.register(AgentConfig(
        name="disabled_agent", display_name="Disabled", role=AgentRole.CUSTOM,
        description="Disabled agent", prompt_file="disabled.txt", enabled=False
    ))
    return registry


def coordinator(tmp_path, tasks, answers, max_delegations=10, max_retries=3):
    store = TaskStore(tmp_path / "tasks.db")
    job_id = store.create_job("Build a demo backend", tmp_path, plan(*tasks))
    dispatcher = MockDispatcher(answers, max_delegations)
    tools = SimpleNamespace(execution_count=0, max_calls=50)
    executor = TaskExecutor(store, dispatcher, tools, tmp_path, max_retries=max_retries)
    return store, job_id, executor, dispatcher


@pytest.mark.asyncio
async def test_planner_calls_llm_once_without_tools(registry):
    model = SimpleNamespace(generate=AsyncMock(
        return_value=LLMResponse(
            content=plan(task("T1"), task("T2", ["T1"])).model_dump_json(),
            model="mock", provider="mock"
        )
    ))
    result = await TaskPlanner(model, registry).plan("Create demo")
    assert len(result.tasks) == 2
    model.generate.assert_awaited_once()
    assert model.generate.await_args.kwargs["tools"] is None
    assert "disabled_agent" not in model.generate.await_args.args[0][0].content


@pytest.mark.parametrize("tasks,match", [
    ([task("T1"), task("T1")], "unique"),
    ([task("T1", ["T9"])], "Unknown dependency"),
    ([task("T1", ["T1"])], "itself"),
    ([task("T1", ["T2"]), task("T2", ["T1"])], "circular"),
    ([task("T1"), task("T2", ["T1", "T1"])], "Duplicate dependencies"),
    ([task("T1", agent="disabled_agent")], "Unregistered or disabled"),
])
def test_rejects_invalid_graph(tasks, match):
    with pytest.raises(ValueError, match=match):
        validate_plan(plan(*tasks), {"backend_agent"}, 6)


def test_plan_task_limit():
    with pytest.raises(ValueError, match="maximum"):
        validate_plan(plan(task("T1"), task("T2")), {"backend_agent"}, 1)


@pytest.mark.asyncio
async def test_planner_rejects_malformed_response(registry):
    llm = SimpleNamespace(generate=AsyncMock(
        return_value=LLMResponse(content="Not JSON", model="mock", provider="mock")
    ))
    with pytest.raises(ValueError, match="Invalid generated plan"):
        await TaskPlanner(llm, registry).plan("Create demo")


@pytest.mark.asyncio
async def test_dependency_order_and_persistence(tmp_path):
    store, job_id, executor, dispatcher = coordinator(
        tmp_path, [task("T2", ["T1"]), task("T1"), task("T3", ["T2"])],
        [response(), response(), response()]
    )
    job, _ = await executor.run(job_id)
    assert job.status == "completed"
    assert [f"Current task T{i}:" in dispatcher.calls[i-1][1] for i in (1, 2, 3)] == [
        True, True, True
    ]
    assert "demo/main.py" in dispatcher.calls[1][1]
    reopened = TaskStore(store.db_path)
    assert reopened.get_job(job_id).completed_count == 3
    assert [r.attempts for r in reopened.get_job(job_id).tasks] == [1, 1, 1]
    await executor.run(job_id)
    assert len(dispatcher.calls) == 3


@pytest.mark.asyncio
async def test_pause_resume_never_repeats_completed_tasks(tmp_path):
    store, job_id, executor, dispatcher = coordinator(
        tmp_path, [task("T1"), task("T2", ["T1"])], [response(), response()],
        max_delegations=1
    )
    job, reason = await executor.run(job_id)
    assert job.status == "paused"
    assert "Delegation limit" in reason
    assert job.completed_count == 1

    reopened = TaskStore(store.db_path)
    new_dispatcher = MockDispatcher([response()])
    restarted = TaskExecutor(reopened, new_dispatcher, executor.tool_executor, tmp_path)
    job, _ = await restarted.run(job_id)
    assert job.status == "completed"
    assert len(dispatcher.calls) == len(new_dispatcher.calls) == 1
    assert "Current task T2:" in new_dispatcher.calls[0][1]


@pytest.mark.asyncio
async def test_failed_task_blocks_dependents_until_manual_retry(tmp_path):
    store, job_id, executor, dispatcher = coordinator(
        tmp_path, [task("T1"), task("T2", ["T1"])],
        [response(False), response(), response()]
    )
    job, _ = await executor.run(job_id)
    assert job.status == "needs_attention"
    assert job.tasks[0].status == TaskStatus.FAILED
    assert job.tasks[1].status == TaskStatus.PENDING

    await executor.run(job_id)
    assert len(dispatcher.calls) == 1

    executor.retry(job_id, "T1")
    assert store.get_job(job_id).tasks[0].status == TaskStatus.PENDING
    job, _ = await executor.run(job_id)
    assert job.status == "completed"
    assert job.tasks[0].attempts == 2
    with sqlite3.connect(store.db_path) as connection:
        history = connection.execute(
            "SELECT status FROM task_attempts WHERE job_id=? AND task_id=? ORDER BY attempt",
            (job_id, "T1")
        ).fetchall()
    assert history == [("failed",), ("completed",)]
    with pytest.raises(ValueError, match="Only failed or interrupted"):
        executor.retry(job_id, "T1")


@pytest.mark.asyncio
async def test_provider_failure_checkpoints_interrupted_task(tmp_path):
    store, job_id, executor, dispatcher = coordinator(
        tmp_path, [task("T1"), task("T2", ["T1"])],
        [response(), ProviderUnavailableError("Unavailable")]
    )
    with pytest.raises(ProviderUnavailableError):
        await executor.run(job_id)

    job = TaskStore(store.db_path).get_job(job_id)
    assert job.tasks[0].status == TaskStatus.COMPLETED
    assert job.tasks[1].status == TaskStatus.INTERRUPTED
    assert job.status == "needs_attention"
    assert len(dispatcher.calls) == 2


@pytest.mark.asyncio
async def test_cancelled_task_is_interrupted(tmp_path):
    store, job_id, executor, _ = coordinator(
        tmp_path, [task("T1")], [asyncio.CancelledError()]
    )
    with pytest.raises(asyncio.CancelledError):
        await executor.run(job_id)
    assert store.get_job(job_id).tasks[0].status == TaskStatus.INTERRUPTED


@pytest.mark.asyncio
async def test_abandoned_running_task_requires_manual_retry(tmp_path):
    store, job_id, executor, dispatcher = coordinator(
        tmp_path, [task("T1")], [response()]
    )
    store.start_task(job_id, "T1")

    job, _ = await executor.run(job_id)
    assert job.tasks[0].status == TaskStatus.INTERRUPTED
    assert not dispatcher.calls
    executor.retry(job_id, "T1")
    job, _ = await executor.run(job_id)
    assert job.status == "completed"
    assert job.tasks[0].attempts == 2


@pytest.mark.asyncio
async def test_invalid_report_not_marked_complete(tmp_path):
    invalid = AgentResult(agent_name="backend_agent", success=True, content="Done!")
    _, job_id, executor, _ = coordinator(tmp_path, [task("T1")], [invalid])
    job, _ = await executor.run(job_id)
    assert job.tasks[0].status == TaskStatus.FAILED
    assert "valid task report" in job.tasks[0].error


@pytest.mark.asyncio
async def test_tool_limit_pauses_before_dispatch(tmp_path):
    _, job_id, executor, dispatcher = coordinator(tmp_path, [task("T1")], [response()])
    executor.tool_executor.execution_count = executor.tool_executor.max_calls
    job, message = await executor.run(job_id)
    assert "Session tool limit" in message
    assert job.tasks[0].status == TaskStatus.PENDING
    assert not dispatcher.calls


@pytest.mark.asyncio
async def test_workspace_mismatch_blocks_execution(tmp_path):
    _, job_id, executor, dispatcher = coordinator(tmp_path, [task("T1")], [response()])
    executor.workspace = (tmp_path / "other").resolve()
    with pytest.raises(ValueError, match="different workspace"):
        await executor.run(job_id)
    assert not dispatcher.calls


def test_execution_lock(tmp_path):
    store = TaskStore(tmp_path / "tasks.db")
    other = TaskStore(store.db_path)
    with store.execution_lock():
        with pytest.raises(RuntimeError, match="Another planned job"):
            with other.execution_lock():
                pass


@pytest.mark.asyncio
async def test_manual_retry_limit(tmp_path):
    _, job_id, executor, _ = coordinator(
        tmp_path, [task("T1")], [response(False)], max_retries=0
    )
    await executor.run(job_id)
    with pytest.raises(ValueError, match="Manual retry limit"):
        executor.retry(job_id, "T1")


def test_store_rejects_starting_blocked_task(tmp_path):
    store, job_id, _, _ = coordinator(
        tmp_path, [task("T1"), task("T2", ["T1"])], []
    )
    with pytest.raises(RuntimeError, match="dependencies"):
        store.start_task(job_id, "T2")


@pytest.mark.asyncio
async def test_actual_factory_and_dispatcher_structured_report(tmp_path, registry):
    from agents.factory import AgentFactory
    from core.dispatcher import AgentDispatcher
    from core.task_models import TASK_REPORT_RULES
    from tools.executor import ToolExecutor
    from tools.registry import ToolRegistry

    (tmp_path / "backend.txt").write_text("Return a Markdown summary.")
    model = SimpleNamespace(generate=AsyncMock(
        return_value=LLMResponse(
            content=report().model_dump_json(), model="mock", provider="mock",
            total_tokens=25
        )
    ))
    tools = ToolRegistry()
    tool_executor = ToolExecutor(tools)
    factory = AgentFactory(model, tools, tool_executor, tmp_path)
    dispatcher = AgentDispatcher(registry, factory)
    store = TaskStore(tmp_path / "tasks.db")
    job_id = store.create_job("Build demo", tmp_path, plan(task("T1")))
    executor = TaskExecutor(store, dispatcher, tool_executor, tmp_path)

    job, _ = await executor.run(job_id)

    assert job.status == "completed"
    messages = model.generate.await_args.kwargs["messages"]
    assert TASK_REPORT_RULES in messages[0].content
    assert "Do not include comments unless absolutely necessary" in messages[0].content
    ordinary = factory.create(registry.get("backend_agent"))
    assert TASK_REPORT_RULES not in ordinary.messages[0].content


@pytest.mark.asyncio
async def test_task_commands_plan_then_run(tmp_path, registry):
    from io import StringIO

    from rich.console import Console

    from core.task_commands import TaskCommands
    from security.approval import ApprovalManager

    store = TaskStore(tmp_path / "tasks.db")
    model = SimpleNamespace(generate=AsyncMock(
        return_value=LLMResponse(
            content=plan(task("T1")).model_dump_json(), model="mock", provider="mock"
        )
    ))
    planner = TaskPlanner(model, registry)
    dispatcher = MockDispatcher([response()])
    executor = TaskExecutor(
        store, dispatcher, SimpleNamespace(execution_count=0, max_calls=50), tmp_path
    )
    output = StringIO()
    approval = ApprovalManager(Console(file=output, force_terminal=False, width=120))
    commands = TaskCommands(planner, store, executor, tmp_path, approval)

    assert await commands.handle("/plan Build demo")
    job = store.list_jobs()[0]
    assert job.status == "planned"
    assert not dispatcher.calls
    assert await commands.handle(f"/run {job.id}")
    assert store.get_job(job.id).status == "completed"
    assert await commands.handle(f"/resume {job.id}")
    assert len(dispatcher.calls) == 1
    assert await commands.handle("/jobs")
    assert "completed" in output.getvalue()
    assert approval.status is None
