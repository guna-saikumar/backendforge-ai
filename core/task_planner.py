import json

from agents.base import AgentRole
from agents.registry import AgentRegistry
from core.task_models import TaskPlan, parse_json, validate_plan
from llm.base import BaseLLM, Message


class TaskPlanner:
    def __init__(self, llm: BaseLLM, registry: AgentRegistry, max_tasks: int = 6,
                 max_goal_characters: int = 4000, available_tools: set[str] | None = None):
        self.llm = llm
        self.registry = registry
        self.max_tasks = max_tasks
        self.max_goal_characters = max_goal_characters
        self.available_tools = available_tools

    async def plan(self, goal: str) -> TaskPlan:
        goal = goal.strip()
        if not goal or len(goal) > self.max_goal_characters:
            raise ValueError(f"Provide a goal of 1–{self.max_goal_characters} characters.")

        agents = [
            {"name": agent.name, "role": agent.role.value,
             "description": agent.description,
             "tools": [name for name in agent.allowed_tools
                       if self.available_tools is None or name in self.available_tools]}
            for agent in self.registry.list_agents()
            if agent.role != AgentRole.MASTER
        ]
        if not agents:
            raise RuntimeError("No enabled specialist agents are available.")

        system = (
            "You are BackendForge's plan-only engine. Do not execute tasks or generate source code. "
            f"Create 1–{self.max_tasks} small, actionable development tasks in a dependency graph. "
            "Assign each task to one listed agent whose tools fit the task. "
            "Use only tools explicitly available to the assigned agent. "
            "For standalone Python execution inside Docker, use run_python_sandbox with a relative file path. "
            "Never plan raw Docker commands through run_command. "
            "Host commands are limited to pwd, ls, ls -la, python3 --version and git --version. "
            "Do not assign file creation or modification to agents without write tools. "
            "The sandbox returns execution output directly, so do not require temporary output files unless explicitly requested. "
            "For independent verification, assign verifier_agent to inspect files or execute run_python_sandbox when applicable. "
            "Use distinct task IDs such as T1, T2. Include dependencies by ID (empty list if none). "
            "Make each task's description self-contained and specify the target workspace paths. "
            "If making a new project, use a consistent workspace subdirectory. "
            "Include verification where appropriate. Avoid duplicate work and unnecessary steps. "
            "Return only this exact JSON structure with no markdown or prose: "
            '{"tasks":[{"id":"T1","title":"Short title","agent_name":"registered_name",'
            '"description":"Specific instructions","dependencies":[]}]}\n'
            "Enabled agents and available tools:\n" + json.dumps(agents, ensure_ascii=False)
        )
        response = await self.llm.generate(
            [Message(role="system", content=system), Message(role="user", content=goal)],
            tools=None
        )
        if response.finish_reason in {"length", "content_filter"} or response.tool_calls:
            raise RuntimeError("Planner did not return a complete plan-only response.")
        try:
            plan = TaskPlan.model_validate(parse_json(response.content))
            validate_plan(plan, {a["name"] for a in agents}, self.max_tasks)
        except ValueError as error:
            raise ValueError(f"Invalid generated plan: {error}") from error
        return plan
