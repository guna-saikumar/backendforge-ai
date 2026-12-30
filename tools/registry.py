from tools.base import Tool


class ToolRegistry:

    def __init__(self):

        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:

        if tool.name in self._tools:

            raise ValueError(
                f"Tool already registered: {tool.name}"
            )

        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:

        if name not in self._tools:

            raise KeyError(
                f"Tool not registered: {name}"
            )

        return self._tools[name]

    def get_schemas(self) -> list[dict]:

        return [
            tool.to_schema()
            for tool in self._tools.values()
        ]

    def list_tools(self) -> list[str]:

        return list(self._tools.keys())

    def contains(self, name: str) -> bool:

        return name in self._tools

    def create_subset(self, allowed_tools: list[str]) -> "ToolRegistry":

        subset = ToolRegistry()

        for name in allowed_tools:

            subset.register(
                self.get(name)
            )

        return subset