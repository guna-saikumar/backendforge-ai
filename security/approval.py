import json

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm
from rich.status import Status
from rich.text import Text


class ApprovalManager:

    def __init__(self, console: Console | None = None):

        self.console = console or Console()
        self.status: Status | None = None

    def set_status(self, status: Status | None) -> None:

        self.status = status

    def request(
        self,
        tool_name: str,
        arguments: dict
    ) -> bool:

        # Stop spinner before requesting approval
        if self.status is not None:
            self.status.stop()

        try:

            preview = json.dumps(
                arguments,
                indent=2,
                ensure_ascii=False
            )

            self.console.print(
                Panel(
                    Text(
                        f"Tool: {tool_name}\n\n"
                        f"Arguments:\n{preview}"
                    ),
                    title="Approval Required",
                    border_style="yellow"
                )
            )

            approved = Confirm.ask(
                "Allow this operation?",
                default=False,
                console=self.console
            )

            if approved:
                self.console.print(
                    "[green]Operation approved.[/green]"
                )
            else:
                self.console.print(
                    "[red]Operation rejected.[/red]"
                )

            return approved

        except (KeyboardInterrupt, EOFError):

            self.console.print(
                "[yellow]Approval cancelled.[/yellow]"
            )

            return False

        finally:

            # Resume spinner after approval
            if self.status is not None:
                self.status.start()