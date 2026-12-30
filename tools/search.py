import os

from config.settings import Settings
from environments.workspace import WorkspaceManager

from tools.base import Tool
from tools.registry import ToolRegistry


class SearchTools:

    SOURCE_SUFFIXES = {
        ".py", ".js", ".ts", ".jsx", ".tsx",
        ".json", ".sql", ".yaml", ".yml",
        ".toml", ".md", ".txt", ".html", ".css"
    }

    def __init__(self, workspace: WorkspaceManager, settings: Settings):

        self.workspace = workspace
        self.settings = settings

    def walk(self, path: str = "."):

        root = self.workspace.resolve(path)

        for directory, dirs, files in os.walk(
            root,
            followlinks=False
        ):

            from pathlib import Path

            current = Path(directory)

            dirs[:] = sorted([
                name
                for name in dirs
                if not (current / name).is_symlink()
                and not self.workspace.is_blocked(
                    (current / name).relative_to(
                        self.workspace.root
                    )
                )
            ])

            for name in sorted(files):

                item = current / name

                if item.is_symlink():
                    continue

                if self.workspace.is_blocked(
                    item.relative_to(self.workspace.root)
                ):
                    continue

                yield item

    def search_code(self, query: str, path: str = ".") -> dict:

        if not query.strip():

            raise ValueError("Search query cannot be empty.")

        matches = []
        scanned = 0

        for file_path in self.walk(path):

            scanned += 1

            if scanned > 1000:
                break

            if file_path.suffix not in self.SOURCE_SUFFIXES:
                continue

            try:

                with file_path.open("rb") as file:

                    data = file.read(
                        self.settings.max_file_size_bytes + 1
                    )

                if len(data) > self.settings.max_file_size_bytes:
                    continue

                content = data.decode("utf-8")

            except (OSError, UnicodeDecodeError):

                continue

            for number, line in enumerate(
                content.splitlines(),
                start=1
            ):

                if query.lower() in line.lower():

                    matches.append({
                        "path": self.workspace.relative(
                            file_path
                        ),
                        "line": number,
                        "content": line.strip()[:300]
                    })

                    if len(matches) >= self.settings.max_search_results:

                        return {
                            "query": query,
                            "matches": matches,
                            "truncated": True
                        }

        return {
            "query": query,
            "matches": matches,
            "truncated": scanned > 1000
        }

    def get_project_structure(self, path: str = ".") -> dict:

        files = []

        for file_path in self.walk(path):

            files.append(
                self.workspace.relative(file_path)
            )

            if len(files) >= self.settings.max_directory_entries:
                break

        return {
            "path": path,
            "files": files,
            "count": len(files)
        }


def register_search_tools(registry: ToolRegistry, search: SearchTools) -> None:

    registry.register(
        Tool(
            name="search_code",
            description="Search source code for matching text.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "path": {"type": "string"}
                },
                "required": ["query"],
                "additionalProperties": False
            },
            handler=search.search_code
        )
    )

    registry.register(
        Tool(
            name="get_project_structure",
            description="List project source file paths.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"}
                },
                "additionalProperties": False
            },
            handler=search.get_project_structure
        )
    )