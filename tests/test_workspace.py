import pytest

from environments.workspace import (
    WorkspaceManager,
    WorkspaceAccessError
)


@pytest.fixture
def workspace(tmp_path):

    return WorkspaceManager(
        tmp_path / "workspace"
    )


def test_valid_path(workspace):

    result = workspace.resolve(
        "app/main.py"
    )

    assert result == (
        workspace.root / "app/main.py"
    )


def test_parent_traversal(workspace):

    with pytest.raises(WorkspaceAccessError):

        workspace.resolve("../outside.txt")


def test_absolute_path(workspace):

    with pytest.raises(WorkspaceAccessError):

        workspace.resolve("/etc/passwd")


def test_secret_file(workspace):

    with pytest.raises(WorkspaceAccessError):

        workspace.resolve("app/.env")


def test_env_example(workspace):

    result = workspace.resolve(".env.example")

    assert result.name == ".env.example"


def test_symbolic_link(workspace, tmp_path):

    outside = tmp_path / "outside.txt"

    outside.write_text("Private information")

    link = workspace.root / "link.txt"

    link.symlink_to(outside)

    with pytest.raises(WorkspaceAccessError):

        workspace.resolve("link.txt")