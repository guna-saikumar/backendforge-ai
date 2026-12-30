import pytest

from config.settings import Settings
from environments.workspace import WorkspaceManager

from tools.filesystem import FilesystemTools
from tools.search import SearchTools


@pytest.fixture
def filesystem(tmp_path):

    settings = Settings(
        openrouter_api_key="mock-key"
    )

    workspace = WorkspaceManager(
        tmp_path / "workspace"
    )

    return FilesystemTools(
        workspace,
        settings
    )


def test_create_directory(filesystem):

    filesystem.create_directory("app")

    assert (
        filesystem.workspace.root / "app"
    ).is_dir()


def test_write_and_read(filesystem):

    filesystem.write_file(
        "app/main.py",
        "print('Hello')"
    )

    result = filesystem.read_file(
        "app/main.py"
    )

    assert result["content"] == "print('Hello')"


def test_overwrite_protection(filesystem):

    filesystem.write_file(
        "main.py",
        "original"
    )

    with pytest.raises(FileExistsError):

        filesystem.write_file(
            "main.py",
            "modified"
        )


def test_explicit_overwrite(filesystem):

    filesystem.write_file(
        "main.py",
        "original"
    )

    filesystem.write_file(
        "main.py",
        "modified",
        overwrite=True
    )

    assert (
        filesystem.read_file("main.py")["content"]
        == "modified"
    )


def test_apply_patch(filesystem):

    filesystem.write_file(
        "main.py",
        "status = 'ok'"
    )

    filesystem.apply_patch(
        "main.py",
        "'ok'",
        "'healthy'"
    )

    assert (
        filesystem.read_file("main.py")["content"]
        == "status = 'healthy'"
    )


def test_ambiguous_patch(filesystem):

    filesystem.write_file(
        "main.py",
        "hello hello"
    )

    with pytest.raises(ValueError):

        filesystem.apply_patch(
            "main.py",
            "hello",
            "world"
        )


def test_list_files(filesystem):

    filesystem.write_file(
        "main.py",
        "print('Hello')"
    )

    result = filesystem.list_files()

    assert any(
        entry["name"] == "main.py"
        for entry in result["entries"]
    )


def test_search_code(filesystem):

    filesystem.write_file(
        "main.py",
        "def health():\n    return 'ok'"
    )

    search = SearchTools(
        filesystem.workspace,
        filesystem.settings
    )

    result = search.search_code("health")

    assert len(result["matches"]) == 1
    assert result["matches"][0]["line"] == 1


def test_project_structure(filesystem):

    filesystem.write_file(
        "app/main.py",
        "print('Hello')"
    )

    search = SearchTools(
        filesystem.workspace,
        filesystem.settings
    )

    result = search.get_project_structure()

    assert "app/main.py" in result["files"]