import asyncio

from config.settings import BASE_DIR, get_settings

# LLM Engine
from llm.client import build_providers
from llm.router import ModelRouter
from llm.budget_manager import BudgetManager
from llm.context_manager import ContextManager
from llm.tool_calling import ToolCallingHandler

# Tool Engine
from tools.registry import ToolRegistry
from tools.executor import ToolExecutor, RestrictedToolExecutor
from tools.system import register_system_tools

from tools.filesystem import (
    FilesystemTools,
    register_filesystem_tools
)

from tools.bash import (
    BashTools,
    register_bash_tools
)

from tools.search import (
    SearchTools,
    register_search_tools
)

from tools.agent_tools import (
    AgentTools,
    register_agent_tools
)

# Execution Environments
from environments.workspace import WorkspaceManager

from environments.sandbox import (
    DockerSandbox,
    register_sandbox_tools
)

# Security
from security.permissions import PermissionManager
from security.approval import ApprovalManager
from security.audit import AuditLogger

# Agents
from agents.actor import ActorAgent
from agents.registry import AgentRegistry
from agents.factory import AgentFactory
from agents.master import MasterAgent

# Core Engine
from core.agent_loop import AgentLoop
from core.dispatcher import AgentDispatcher
from core.task_commands import TaskCommands
from core.task_executor import TaskExecutor
from core.task_planner import TaskPlanner
from core.task_store import TaskStore


async def main() -> None:

    # 1. Configuration
    settings = get_settings()

    # 2. Workspace
    workspace = WorkspaceManager(
        BASE_DIR / settings.workspace_path
    )

    # 3. Persistent budget
    budget = BudgetManager(
        settings=settings,
        db_path=(
            BASE_DIR
            / settings.data_path
            / "usage.db"
        )
    )

    # 4. LLM providers
    providers = build_providers(settings)

    try:

        # 5. LLM routing
        router = ModelRouter(
            settings=settings,
            providers=providers,
            budget=budget
        )

        context_manager = ContextManager(
            max_characters=(
                settings.max_context_characters
            )
        )

        # 6. Security
        permissions = PermissionManager(
            require_approval=settings.require_approval
        )

        approval = ApprovalManager()

        audit = AuditLogger(
            BASE_DIR
            / settings.log_path
            / "tool_audit.jsonl"
        )

        # 7. Tool registry
        registry = ToolRegistry()

        register_system_tools(registry)

        # 8. Filesystem tools
        filesystem = FilesystemTools(
            workspace,
            settings
        )

        register_filesystem_tools(
            registry,
            filesystem
        )

        # 9. Bash tools
        bash = BashTools(
            workspace,
            settings
        )

        register_bash_tools(
            registry,
            bash
        )

        # 10. Search tools
        search = SearchTools(
            workspace,
            settings
        )

        register_search_tools(
            registry,
            search
        )

        # 11. Docker sandbox
        sandbox = DockerSandbox(
            workspace,
            settings
        )

        if settings.sandbox_enabled:

            register_sandbox_tools(
                registry,
                sandbox
            )

        # 12. Shared tool executor
        executor = ToolExecutor(
            registry=registry,
            timeout=settings.tool_timeout_seconds,
            max_calls=settings.max_tool_calls_per_session,
            permissions=permissions,
            approval=approval,
            audit=audit,
            max_output_characters=(
                settings.max_tool_output_characters
            )
        )

        # 13. Initialize agent registry
        agent_registry: AgentRegistry | None = None
        task_commands: TaskCommands | None = None

        # ==========================================
        # PHASE 4: MULTI-AGENT ARCHITECTURE
        # ==========================================

        if settings.multi_agent_enabled:

            # 14. Agent registry
            agent_registry = AgentRegistry()

            # 15. Agent factory
            factory = AgentFactory(
                llm=router,
                tool_registry=registry,
                tool_executor=executor,
                prompt_directory=BASE_DIR / "prompts",
                max_context_characters=(
                    settings.max_context_characters
                ),
                max_specialist_calls=(
                    settings.max_specialist_llm_calls
                )
            )

            # 16. Load agent configurations
            factory.load_configurations(
                config_path=(
                    BASE_DIR
                    / settings.agent_config_path
                ),
                registry=agent_registry
            )

            # 17. Agent dispatcher
            dispatcher = AgentDispatcher(
                registry=agent_registry,
                factory=factory,
                max_delegations=(
                    settings.max_delegations_per_task
                ),
                max_task_characters=(
                    settings.max_agent_task_characters
                ),
                max_result_characters=(
                    settings.max_agent_result_characters
                )
            )

            # 18. Agent delegation tools
            agent_tools = AgentTools(
                registry=agent_registry,
                dispatcher=dispatcher
            )

            register_agent_tools(
                registry,
                agent_tools
            )

            # 19. Master Agent tool restrictions
            master_registry = registry.create_subset([
                "list_agents",
                "delegate_task"
            ])

            master_executor = RestrictedToolExecutor(
                executor=executor,
                registry=master_registry
            )

            master_tool_handler = ToolCallingHandler(
                master_executor
            )

            # 20. Initialize Master Agent
            actor = MasterAgent.from_prompt_file(
                prompt_path=(
                    BASE_DIR
                    / "prompts"
                    / "master.txt"
                ),
                llm=router,
                registry=master_registry,
                tool_handler=master_tool_handler,
                context_manager=context_manager,
                max_iterations=(
                    settings.max_agent_iterations
                ),
                dispatcher=dispatcher
            )

            if settings.task_planning_enabled:

                task_store = TaskStore(BASE_DIR / settings.data_path / "tasks.db")
                task_commands = TaskCommands(
                    planner=TaskPlanner(
                        router, agent_registry,
                        max_tasks=settings.max_plan_tasks,
                        max_goal_characters=settings.max_plan_goal_characters,
                        available_tools=set(registry.list_tools())
                    ),
                    store=task_store,
                    executor=TaskExecutor(
                        task_store, dispatcher, executor,
                        workspace.root,
                        max_retries=settings.max_task_retries
                    ),
                    workspace=workspace.root,
                    approval=approval
                )

        # ==========================================
        # PHASE 3: SINGLE-AGENT MODE
        # ==========================================

        else:

            tool_handler = ToolCallingHandler(
                executor
            )

            actor = ActorAgent.from_prompt_file(
                prompt_path=(
                    BASE_DIR
                    / "prompts"
                    / "actor.txt"
                ),
                llm=router,
                registry=registry,
                tool_handler=tool_handler,
                context_manager=context_manager,
                max_iterations=(
                    settings.max_agent_iterations
                )
            )

        # ==========================================
        # START BACKENDFORGE CLI
        # ==========================================

        # 21. Agent loop
        agent_loop = AgentLoop(
            agent=actor,
            settings=settings,
            budget=budget,
            approval=approval,
            agent_registry=agent_registry,
            task_commands=task_commands
        )

        # 22. Start application
        await agent_loop.run()

    finally:

        # 23. Close all configured LLM clients
        await asyncio.gather(
            *(provider.close() for provider in providers),
            return_exceptions=True
        )


if __name__ == "__main__":

    try:

        asyncio.run(main())

    except KeyboardInterrupt:

        print("\nBackendForge stopped.")
