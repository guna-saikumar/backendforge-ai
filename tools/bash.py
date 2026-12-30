import subprocess
import sys

from config.settings import Settings
from environments.workspace import WorkspaceManager
from security.permissions import Permission

from tools.base import Tool
from tools.registry import ToolRegistry


class BashTools:

    def __init__(self, workspace: WorkspaceManager, settings: Settings): 

        self.workspace = workspace
        self.settings = settings

        self.allowed_commands = {
            ("pwd",): ["/bin/pwd"],
            ("ls",): ["/bin/ls"],
            ("ls", "-la"): ["/bin/ls", "-la"],
            ("python3", "--version"): [
                sys.executable,
                "--version"
            ],
            ("git", "--version"): [
                "/usr/bin/git",
                "--version"
            ]
        }

    def run_command(self, args: list[str], path: str = ".") -> dict:

        command = self.allowed_commands.get(
            tuple(args)
        )

        if command is None:

            return {
                "success": False,
                "error": "Command is not allowlisted."
            }

        directory = self.workspace.resolve(path)

        if not directory.is_dir():

            raise NotADirectoryError(path)

        try:

            result = subprocess.run(
                command,
                cwd=directory,
                capture_output=True,
                text=True,
                errors="replace",
                shell=False,
                timeout=(
                    self.settings.command_timeout_seconds
                ),
                env={
                    "PATH": "/usr/bin:/bin",
                    "LANG": "C"
                }
            )

            limit = self.settings.max_tool_output_characters

            return {
                "success": result.returncode == 0,
                "command": args,
                "exit_code": result.returncode,
                "stdout": result.stdout[:limit],
                "stderr": result.stderr[:limit]
            }

        except subprocess.TimeoutExpired:

            return {
                "success": False,
                "error": "Command timed out."
            }

        except OSError:

            return {
                "success": False,
                "error": "Command could not be executed."
            }


def register_bash_tools(registry: ToolRegistry, bash: BashTools) -> None:

    registry.register(
        Tool(
            name="run_command",
            description=(
                "Execute an approved host command. "
                "Supported commands: pwd, ls, ls -la, "
                "python3 --version, git --version."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "args": {
                        "type": "array",
                        "items": {
                            "type": "string"
                        },
                        "minItems": 1,
                        "maxItems": 5
                    },
                    "path": {
                        "type": "string"
                    }
                },
                "required": ["args"],
                "additionalProperties": False
            },
            handler=bash.run_command,
            permission=Permission.EXECUTE
        )
    )