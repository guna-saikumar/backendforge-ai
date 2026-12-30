from config.settings import Settings
from environments.workspace import WorkspaceManager
from security.permissions import Permission

from tools.base import Tool
from tools.registry import ToolRegistry


class FilesystemTools:

    def __init__(self, workspace: WorkspaceManager, settings: Settings):

        self.workspace = workspace
        self.settings = settings

    def get_working_directory(self) -> dict:

        return self.workspace.get_info()

    def list_files(self, path: str = ".") -> dict:

        directory = self.workspace.resolve(path)

        if not directory.is_dir():

            raise NotADirectoryError(path)

        entries = []

        for item in sorted(directory.iterdir()):

            if item.is_symlink():
                continue

            relative = self.workspace.relative(item)

            if self.workspace.is_blocked(item.relative_to(
                self.workspace.root
            )):
                continue

            entries.append({
                "name": item.name,
                "path": relative,
                "type": (
                    "directory"
                    if item.is_dir()
                    else "file"
                )
            })

            if len(entries) >= self.settings.max_directory_entries:
                break

        return {
            "path": path,
            "entries": entries
        }

    def read_file(self, path: str) -> dict:

        file_path = self.workspace.resolve(path)

        if not file_path.is_file():

            raise FileNotFoundError(path)

        with file_path.open("rb") as file:

            data = file.read(
                self.settings.max_file_size_bytes + 1
            )

        if len(data) > self.settings.max_file_size_bytes:

            raise ValueError(
                "File exceeds maximum allowed size."
            )

        content = data.decode("utf-8")

        return {
            "path": path,
            "content": content,
            "size_bytes": len(data)
        }

    def write_file(self, path: str, content: str, overwrite: bool = False) -> dict:

        file_path = self.workspace.resolve(path)

        data = content.encode("utf-8")

        if len(data) > self.settings.max_file_size_bytes:

            raise ValueError(
                "Content exceeds maximum allowed size."
            )

        file_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        existed = file_path.exists()

        mode = "wb" if overwrite else "xb"

        with file_path.open(mode) as file:

            file.write(data)

        return {
            "path": path,
            "action": (
                "updated" if existed else "created"
            ),
            "size_bytes": len(data)
        }

    def create_directory(self, path: str) -> dict:

        directory = self.workspace.resolve(path)

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        return {
            "path": path,
            "created": True
        }

    def apply_patch(self, path: str, old_text: str, new_text: str) -> dict:

        if not old_text:

            raise ValueError(
                "Old text cannot be empty."
            )

        content = self.read_file(path)["content"]

        if content.count(old_text) != 1:

            raise ValueError(
                "Patch must match exactly one occurrence."
            )

        updated_content = content.replace(
            old_text,
            new_text,
            1
        )

        result = self.write_file(
            path=path,
            content=updated_content,
            overwrite=True
        )

        return {
            **result,
            "patched": True
        }

def register_filesystem_tools(registry: ToolRegistry, filesystem: FilesystemTools) -> None:

    definitions = [
        (
            "get_working_directory",
            "Get information about the approved workspace.",
            {},
            [],
            filesystem.get_working_directory,
            Permission.READ
        ),
        (
            "list_files",
            "List files and directories in the workspace.",
            {
                "path": {
                    "type": "string",
                    "default": "."
                }
            },
            [],
            filesystem.list_files,
            Permission.READ
        ),
        (
            "read_file",
            "Read a UTF-8 source file from the workspace.",
            {
                "path": {"type": "string"}
            },
            ["path"],
            filesystem.read_file,
            Permission.READ
        ),
        (
            "write_file",
            "Create or update a workspace file.",
            {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "overwrite": {
                    "type": "boolean",
                    "default": False
                }
            },
            ["path", "content"],
            filesystem.write_file,
            Permission.WRITE
        ),
        (
            "create_directory",
            "Create a directory inside the workspace.",
            {
                "path": {"type": "string"}
            },
            ["path"],
            filesystem.create_directory,
            Permission.WRITE
        ),
        (
            "apply_patch",
            "Replace exactly one matching text section in a file.",
            {
                "path": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"}
            },
            ["path", "old_text", "new_text"],
            filesystem.apply_patch,
            Permission.WRITE
        )
    ]

    for (
        name,
        description,
        properties,
        required,
        handler,
        permission
    ) in definitions:

        registry.register(
            Tool(
                name=name,
                description=description,
                parameters={
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False
                },
                handler=handler,
                permission=permission
            )
        )