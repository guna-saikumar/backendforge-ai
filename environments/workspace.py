from pathlib import Path


class WorkspaceAccessError(PermissionError):
    pass


class WorkspaceManager:

    BLOCKED_NAMES = {
        ".env",
        ".git",
        ".ssh",
        ".aws",
        ".venv",
        "node_modules",
        "__pycache__",
        ".npmrc",
        ".netrc",
        "credentials.json",
        "secrets.json",
        "id_rsa",
        "id_ed25519"
    }

    BLOCKED_SUFFIXES = {
        ".pem",
        ".key",
        ".p12",
        ".pfx"
    }

    def __init__(self, root: Path):

        self.root = root.resolve()

        self.root.mkdir(
            parents=True,
            exist_ok=True
        )

    def is_blocked(self, path: Path) -> bool:

        for part in path.parts:

            name = part.lower()

            if name in self.BLOCKED_NAMES:
                return True

            if (
                name.startswith(".env.")
                and name != ".env.example"
            ):
                return True

            if Path(name).suffix in self.BLOCKED_SUFFIXES:
                return True

        return False

    def resolve(self, path: str = ".") -> Path:

        requested = Path(path)

        if requested.is_absolute():

            raise WorkspaceAccessError(
                "Absolute paths are not allowed."
            )

        if ".." in requested.parts:

            raise WorkspaceAccessError(
                "Parent directory traversal is not allowed."
            )

        if self.is_blocked(requested):

            raise WorkspaceAccessError(
                "Access to this path is restricted."
            )

        current = self.root

        for part in requested.parts:

            current = current / part

            if current.is_symlink():

                raise WorkspaceAccessError(
                    "Symbolic links are not allowed."
                )

        resolved = current.resolve()

        if not resolved.is_relative_to(self.root):

            raise WorkspaceAccessError(
                "Path is outside the workspace."
            )

        return resolved

    def relative(self, path: Path) -> str:

        return path.relative_to(
            self.root
        ).as_posix()

    def get_info(self) -> dict:

        return {
            "workspace": ".",
            "name": self.root.name,
            "exists": self.root.exists()
        }