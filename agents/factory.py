from pathlib import Path

from pydantic import TypeAdapter

from agents.actor import ActorAgent
from agents.base import AgentConfig, AgentRole
from agents.registry import AgentRegistry

from core.task_models import TASK_REPORT_RULES

from llm.base import BaseLLM
from llm.context_manager import ContextManager
from llm.tool_calling import ToolCallingHandler

from tools.registry import ToolRegistry
from tools.executor import (
    ToolExecutor,
    RestrictedToolExecutor
)


class AgentFactory:

    def __init__(
        self,
        llm: BaseLLM,
        tool_registry: ToolRegistry,
        tool_executor: ToolExecutor,
        prompt_directory: Path,
        max_context_characters: int = 24000,
        max_specialist_calls: int = 6
    ):

        self.llm = llm
        self.tool_registry = tool_registry
        self.tool_executor = tool_executor

        self.prompt_directory = (
            prompt_directory.resolve()
        )

        self.max_context_characters = (
            max_context_characters
        )

        self.max_specialist_calls = (
            max_specialist_calls
        )

    def load_configurations(self, config_path: Path, registry: AgentRegistry) -> None:

        adapter = TypeAdapter(
            list[AgentConfig]
        )

        configurations = adapter.validate_json(
            config_path.read_text(
                encoding="utf-8"
            )
        )

        for config in configurations:

            registry.register(config)

    def resolve_prompt(self, prompt_file: str) -> Path:

        path = (
            self.prompt_directory / prompt_file
        ).resolve()

        if not path.is_relative_to(
            self.prompt_directory
        ):

            raise PermissionError(
                "Prompt is outside the prompt directory."
            )

        if not path.is_file():

            raise FileNotFoundError(
                prompt_file
            )

        return path

    def create(self, config: AgentConfig, *, structured_report: bool = False) -> ActorAgent:

        if not config.enabled:

            raise PermissionError(
                "Agent is disabled."
            )

        if config.role == AgentRole.MASTER:

            raise ValueError(
                "Master agents cannot be specialists."
            )

        # Specialists cannot recursively delegate.
        if "delegate_task" in config.allowed_tools:

            raise PermissionError(
                "Specialist delegation is not allowed."
            )

        allowed_tools = [
            name
            for name in config.allowed_tools
            if name != "run_python_sandbox"
            or self.tool_registry.contains(name)
        ]

        restricted_registry = (
            self.tool_registry.create_subset(
                allowed_tools
            )
        )

        restricted_executor = (
            RestrictedToolExecutor(
                executor=self.tool_executor,
                registry=restricted_registry
            )
        )

        tool_handler = ToolCallingHandler(
            restricted_executor
        )

        context_manager = ContextManager(
            max_characters=(
                self.max_context_characters
            )
        )

        system_prompt = self.resolve_prompt(config.prompt_file).read_text(encoding="utf-8")

        if structured_report:
            system_prompt = f"{system_prompt}\n\n{TASK_REPORT_RULES}"

        agent = ActorAgent(
            system_prompt=system_prompt,
            llm=self.llm,
            registry=restricted_registry,
            tool_handler=tool_handler,
            context_manager=context_manager,
            max_iterations=min(
                config.max_iterations,
                self.max_specialist_calls
            )
        )

        agent.name = config.display_name

        return agent