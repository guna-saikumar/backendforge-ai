from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from security.permissions import Permission


@dataclass(frozen=True, slots=True)
class Tool:

    name: str
    description: str
    parameters: dict
    handler: Callable[..., Any]

    permission: Permission = Permission.READ

    def to_schema(self) -> dict:

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters
            }
        }