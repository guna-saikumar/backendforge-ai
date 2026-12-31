import json
import re
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

TaskId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,31}$")]
Artifact = Annotated[str, StringConstraints(max_length=200)]


TASK_REPORT_RULES = (
    "For this planned task, the final response MUST be one JSON object only: "
    '{"success":true,"summary":"Work actually completed",'
    '"verification":"Actual checks and limitations","artifacts":["relative/path"]}. '
    "This replaces earlier final-response formatting instructions, not security rules. "
    "Use success=false if required work failed, was rejected, or remains incomplete. "
    "For verification tasks, use success=false when checks fail or cannot be performed. "
    "Do not invent execution evidence. Keep summary under 1000 characters and "
    "verification under 600 characters; artifact paths may be an empty list. No markdown."
)


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class PlannedTask(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: TaskId
    title: str = Field(min_length=1, max_length=120)
    agent_name: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1, max_length=1600)
    dependencies: list[TaskId] = Field(max_length=12)


class TaskPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tasks: list[PlannedTask] = Field(min_length=1, max_length=12)


class TaskReport(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    success: bool = Field(strict=True)
    summary: str = Field(min_length=1, max_length=1200)
    verification: str = Field(max_length=800)
    artifacts: list[Artifact] = Field(max_length=12)


class TaskRecord(BaseModel):
    task: PlannedTask
    status: TaskStatus
    attempts: int = 0
    report: TaskReport | None = None
    error: str | None = None


class JobRecord(BaseModel):
    id: str
    goal: str
    workspace: str
    created_at: str
    tasks: list[TaskRecord]

    @property
    def completed_count(self) -> int:
        return sum(t.status == TaskStatus.COMPLETED for t in self.tasks)

    @property
    def status(self) -> str:
        if self.completed_count == len(self.tasks):
            return "completed"
        if any(t.status == TaskStatus.RUNNING for t in self.tasks):
            return "running"
        if any(t.status in {TaskStatus.FAILED, TaskStatus.INTERRUPTED} for t in self.tasks):
            return "needs_attention"
        return "paused" if any(t.attempts for t in self.tasks) else "planned"


def parse_json(content: str) -> dict:
    text = content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, flags=re.S | re.I)
    if fenced:
        text = fenced.group(1).strip()

    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object.")
    return value


def validate_plan(plan: TaskPlan, allowed_agents: set[str], max_tasks: int) -> None:
    if len(plan.tasks) > max_tasks:
        raise ValueError(f"Plan exceeds the maximum of {max_tasks} tasks.")

    by_id = {task.id: task for task in plan.tasks}
    if len(by_id) != len(plan.tasks):
        raise ValueError("Task IDs must be unique.")

    for task in plan.tasks:
        if task.agent_name not in allowed_agents:
            raise ValueError(f"Unregistered or disabled agent: {task.agent_name}")
        if len(set(task.dependencies)) != len(task.dependencies):
            raise ValueError(f"Duplicate dependencies for {task.id}.")
        if task.id in task.dependencies:
            raise ValueError(f"Task {task.id} cannot depend on itself.")
        if set(task.dependencies) - by_id.keys():
            raise ValueError(f"Unknown dependency in task {task.id}.")

    remaining = {task.id: set(task.dependencies) for task in plan.tasks}
    while remaining:
        ready = {task_id for task_id, dependencies in remaining.items() if not dependencies}
        if not ready:
            raise ValueError("Plan contains a circular dependency.")
        remaining = {
            task_id: dependencies - ready
            for task_id, dependencies in remaining.items()
            if task_id not in ready
        }
