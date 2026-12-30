import pytest

from config.settings import Settings
from environments.workspace import WorkspaceManager
from tools.bash import BashTools


@pytest.fixture
def bash(tmp_path):

    settings = Settings(
        openrouter_api_key="mock-key"
    )

    workspace = WorkspaceManager(
        tmp_path / "workspace"
    )

    return BashTools(
        workspace,
        settings
    )


def test_python_version(bash):

    result = bash.run_command(
        ["python3", "--version"]
    )

    assert result["success"] is True
    assert "Python" in result["stdout"]


def test_working_directory(bash):

    result = bash.run_command(["pwd"])

    assert result["success"] is True

    assert (
        result["stdout"].strip()
        == str(bash.workspace.root)
    )


def test_blocked_command(bash):

    result = bash.run_command(
        ["sudo", "whoami"]
    )

    assert result["success"] is False


def test_arbitrary_python_blocked(bash):

    result = bash.run_command(
        ["python3", "-c", "print('hello')"]
    )

    assert result["success"] is False


def test_shell_injection_blocked(bash):

    result = bash.run_command(
        ["ls", ";", "whoami"]
    )

    assert result["success"] is False