import shutil
import subprocess
import tempfile

from pathlib import Path
from uuid import uuid4

from config.settings import Settings
from environments.workspace import WorkspaceManager
from security.permissions import Permission

from tools.base import Tool
from tools.registry import ToolRegistry


class DockerSandbox:

    def __init__(self, workspace: WorkspaceManager, settings: Settings):

        self.workspace = workspace
        self.settings = settings

    def run_python(self, path: str) -> dict:

        if not self.settings.sandbox_enabled:

            return {
                "success": False,
                "error": "Sandbox is disabled."
            }

        docker = shutil.which("docker")

        if docker is None:

            return {
                "success": False,
                "error": "Docker is not installed."
            }

        source = self.workspace.resolve(path)

        if not source.is_file() or source.suffix != ".py":

            raise ValueError(
                "Expected a Python source file."
            )

        with source.open("rb") as file:

            data = file.read(
                self.settings.max_file_size_bytes + 1
            )

        if len(data) > self.settings.max_file_size_bytes:

            raise ValueError("Source file is too large.")

        container_name = (
            f"backendforge-{uuid4().hex[:12]}"
        )

        with tempfile.TemporaryDirectory() as directory:

            sandbox_path = Path(directory).resolve()

            script = sandbox_path / "main.py"

            script.write_bytes(data)
            script.chmod(0o444)
            sandbox_path.chmod(0o755)

            command = [
                docker,
                "run",
                "--rm",
                "--pull=never",
                "--name", container_name,
                "--network", "none",
                "--memory", self.settings.sandbox_memory,
                "--cpus", str(self.settings.sandbox_cpus),
                "--pids-limit", "64",
                "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges",
                "--read-only",
                "--user", "65534:65534",
                "--tmpfs", "/tmp:rw,noexec,nosuid,size=16m",
                "--log-driver", "none",
                "--mount",
                (
                    f"type=bind,source={sandbox_path},"
                    "target=/workspace,readonly"
                ),
                "--workdir", "/workspace",
                self.settings.sandbox_image,
                "python", "-I", "-B", "main.py"
            ]

            try:

                with tempfile.TemporaryFile() as output:

                    result = subprocess.run(
                        command,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        timeout=(
                            self.settings.sandbox_timeout_seconds
                        ),
                        shell=False
                    )

                    output.seek(0)

                    captured = output.read(
                        self.settings.max_tool_output_characters
                    ).decode(
                        "utf-8",
                        errors="replace"
                    )

                return {
                    "success": result.returncode == 0,
                    "exit_code": result.returncode,
                    "output": captured
                }

            except subprocess.TimeoutExpired:

                return {
                    "success": False,
                    "error": "Sandbox execution timed out."
                }

            finally:

                try:

                    subprocess.run(
                        [
                            docker,
                            "rm",
                            "-f",
                            container_name
                        ],
                        capture_output=True,
                        timeout=5
                    )

                except (OSError, subprocess.TimeoutExpired):

                    pass


def register_sandbox_tools(registry: ToolRegistry, sandbox: DockerSandbox) -> None:

    registry.register(
        Tool(
            name="run_python_sandbox",
            description=(
                "Run a standalone Python file inside "
                "an isolated Docker container."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string"
                    }
                },
                "required": ["path"],
                "additionalProperties": False
            },
            handler=sandbox.run_python,
            permission=Permission.SANDBOX
        )
    )