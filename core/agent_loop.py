from openai import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    RateLimitError
)

from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from agents.actor import ActorAgent
from config.settings import Settings
from llm.budget_manager import (
    BudgetManager,
    BudgetExceededError
)

from llm.router import ProviderUnavailableError

from security.approval import ApprovalManager

from agents.registry import AgentRegistry
from core.task_commands import TaskCommands


class AgentLoop:

    def __init__(
        self,
        agent: ActorAgent,
        settings: Settings,
        budget: BudgetManager,
        approval: ApprovalManager,
        agent_registry: AgentRegistry | None = None,
        task_commands: TaskCommands | None = None
    ):

        self.agent = agent
        self.settings = settings
        self.budget = budget
        self.approval = approval

        self.agent_registry = agent_registry
        self.task_commands = task_commands

        self.console = approval.console

    def show_banner(self) -> None:

        mode = (
            "Multi-Agent"
            if self.settings.multi_agent_enabled
            else "Single-Agent"
        )

        self.console.print(
            Panel(
                f"[bold cyan]{self.settings.app_name}[/bold cyan]\n"
                "Autonomous Backend Development Agent\n\n"
                f"Version: {self.settings.app_version}\n"
                f"Provider: {self.settings.llm_provider}\n"
                f"Mode: {mode}",
                border_style="cyan"
            )
        )

        self.show_help()

    def show_help(self) -> None:

        self.console.print(
            Panel(
                "/help  - Show commands\n"
                "/usage - Show API usage\n"
                "/tools - List available tools\n"
                "/agents - List available agents\n"
                "/reset - Reset conversation\n"
                "/exit  - Exit BackendForge"
                + ("\n\n/plan <goal> - Generate and save an execution plan"
                   "\n/jobs - List saved jobs"
                   "\n/job <id> - Inspect a job"
                   "\n/run <id> - Execute a reviewed plan"
                   "\n/resume <id> - Continue a job"
                   "\n/retry <id> <task_id> - Reset an interrupted or failed task"
                   if self.task_commands is not None else ""),
                title="Commands"
            )
        )

    def show_usage(self) -> None:

        usage = self.budget.get_usage()

        table = Table(title="LLM Usage")

        table.add_column("Metric")
        table.add_column("Value")

        for key, value in usage.items():

            table.add_row(
                key.replace("_", " ").title(),
                str(value) if value is not None else "Disabled"
            )

        table.add_row(
            "Tool Executions",
            str(
                self.agent.tool_handler
                .executor.execution_count
            )
        )

        self.console.print(table)

        provider_table = Table(title="Provider Usage (Today)")
        provider_table.add_column("Provider")
        provider_table.add_column("Calls", justify="right")
        provider_table.add_column("Tokens", justify="right")
        provider_table.add_column("Failed", justify="right")

        for item in self.budget.get_provider_usage():
            provider_table.add_row(
                item["provider"],
                str(item["calls"]),
                str(item["tokens"]),
                str(item["failed"])
            )

        self.console.print(provider_table)

    def show_tools(self) -> None:

        table = Table(title="Registered Tools")

        table.add_column("Name")
        table.add_column("Description")

        for name in self.agent.registry.list_tools():

            tool = self.agent.registry.get(name)

            table.add_row(
                tool.name,
                tool.description
            )

        self.console.print(table)

    def show_agents(self) -> None:

        if self.agent_registry is None:

            self.console.print(
                "[yellow]Multi-agent mode is disabled.[/yellow]"
            )

            return
        
        table = Table(
            title="Registered Agents"
        )

        table.add_column(
            "Agent",
            style="cyan"
        )

        table.add_column("Role")

        table.add_column("Tools")

        table.add_column("Status")

        for agent in self.agent_registry.list_agents(
            enabled_only=False
        ):
            table.add_row(
                agent.display_name,
                agent.role.value,
                str(len(agent.allowed_tools)),
                (
                    "[green]Enabled[/green]"
                    if agent.enabled
                    else "[red]Disabled[/red]"
                )
            )

        self.console.print(table)

    async def run(self) -> None:

        self.show_banner()

        while True:

            try:

                user_input = self.console.input(
                    "\n[bold green]You > [/bold green]"
                ).strip()

            except (KeyboardInterrupt, EOFError):

                break

            if not user_input:
                continue

            match user_input:

                case "/exit":
                    self.show_usage()
                    break

                case "/help":
                    self.show_help()
                    continue

                case "/usage":
                    self.show_usage()
                    continue

                case "/tools":
                    self.show_tools()
                    continue

                case "/reset":

                    self.agent.reset()

                    self.console.print(
                        "[green]Conversation reset.[/green]"
                    )

                    continue

                case "/agents":

                    self.show_agents()

                    continue

            try:

                command = user_input.split(maxsplit=1)[0]
                if command in TaskCommands.names:

                    if self.task_commands is None:
                        self.console.print(
                            "[yellow]Enable multi-agent mode and task planning first.[/yellow]"
                        )
                    else:
                        await self.task_commands.handle(user_input)

                    continue

                # Check available LLM budget
                usage = self.budget.get_usage()

                if usage["daily_remaining"] is not None and usage["daily_remaining"] <= 0:

                    self.console.print(
                        "\n[bold yellow]Daily LLM budget exhausted.[/bold yellow]"
                    )

                    self.console.print(
                        "Wait until the daily budget resets."
                    )

                    self.show_usage()

                    continue

                if usage["session_remaining"] is not None and usage["session_remaining"] <= 0:

                    self.console.print(
                        "\n[bold yellow]Session LLM budget exhausted.[/bold yellow]"
                    )

                    self.console.print(
                        "Restart BackendForge to create a new session."
                    )

                    self.show_usage()

                    continue

                status = self.console.status(
                    "[cyan]Agent is working...[/cyan]",
                    spinner="dots"
                )

                self.approval.set_status(status)

                try:
                    with status:
                        response = await self.agent.run(user_input)

                finally:

                    self.approval.set_status(None)

                self.console.print(
                    "\n[bold cyan]BackendForge >[/bold cyan]\n"
                )

                self.console.print(
                    Markdown(response.content)
                )

                self.console.print(
                    f"\n[dim]Provider: {response.provider} | Model: {response.model} | "
                    f"Task tokens: {response.total_tokens}[/dim]"
                )

            except ProviderUnavailableError as error:

                self.console.print(
                    "[yellow]All configured LLM providers unavailable.[/yellow]"
                )
                self.console.print(str(error), markup=False)
                self.console.print(
                    "[yellow]Any files already written remain in the workspace. "
                    "Inspect them before retrying.[/yellow]"
                )
                self.show_usage()

            except BudgetExceededError as error:

                self.console.print(
                    f"\n[bold yellow]{error}[/bold yellow]"
                )

                self.show_usage()

            except RateLimitError:

                self.console.print(
                    "[yellow]Provider quota or rate limit "
                    "reached. Try again later.[/yellow]"
                )

            except AuthenticationError:

                self.console.print(
                    "[red]Invalid API credentials.[/red]"
                )

            except APIConnectionError:

                self.console.print(
                    "[red]Provider connection failed.[/red]"
                )

            except APIStatusError as error:

                self.console.print(
                    "\n[bold red]LLM API Error[/bold red]"
                )

                self.console.print(
                    f"HTTP Status: {error.status_code}"
                )

                self.console.print(
                    f"Provider Host: {error.response.request.url.host}",
                    markup=False
                )

                body = error.body

                if isinstance(body, dict):

                    details = body.get("error", body)

                    if isinstance(details, dict):

                        self.console.print(
                            f"Error Code: {details.get('code', 'Unknown')}",
                            markup=False
                        )

                        self.console.print(
                            f"Error Type: {details.get('type', 'Unknown')}",
                            markup=False
                        )

                        self.console.print(
                            f"Message: {details.get('message', 'Unknown')}",
                            markup=False
                        )

                    else:

                        self.console.print(
                            str(details),
                            markup=False
                        )

                else:

                    self.console.print(
                        str(error),
                        markup=False
                    )

            except Exception as error:

                self.console.print(
                    "\n[bold red]Execution Failed[/bold red]"
                )

                self.console.print(
                    f"Error Type: {type(error).__name__}",
                    markup=False
                )

                self.console.print(
                    f"Reason: {error}",
                    markup=False
                )

                self.console.print_exception(
                    show_locals=False
                )

        self.console.print(
            "[yellow]BackendForge stopped.[/yellow]"
        )
