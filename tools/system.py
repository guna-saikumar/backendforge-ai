import math
import operator
import platform

from datetime import UTC, datetime

from tools.base import Tool
from tools.registry import ToolRegistry


def get_python_version() -> dict:

    return {
        "version": platform.python_version(),
        "implementation": platform.python_implementation()
    }


def get_current_time() -> dict:

    return {
        "utc": datetime.now(UTC).isoformat(),
        "local": datetime.now().astimezone().isoformat()
    }


def calculate(operation: str, a: float, b: float) -> dict:

    operations = {
        "add": operator.add,
        "subtract": operator.sub,
        "multiply": operator.mul,
        "divide": operator.truediv
    }

    if operation not in operations:

        raise ValueError("Unsupported operation.")

    if not math.isfinite(a) or not math.isfinite(b):

        raise ValueError("Numbers must be finite.")

    result = operations[operation](a, b)

    if not math.isfinite(result):

        raise ValueError("Result exceeds numeric limits.")

    return {
        "operation": operation,
        "result": result
    }


def register_system_tools(registry: ToolRegistry) -> None:

    empty_parameters = {
        "type": "object",
        "properties": {},
        "additionalProperties": False
    }

    registry.register(
        Tool(
            name="get_python_version",
            description="Get the Python runtime version.",
            parameters=empty_parameters,
            handler=get_python_version
        )
    )

    registry.register(
        Tool(
            name="get_current_time",
            description="Get current UTC and local time.",
            parameters=empty_parameters,
            handler=get_current_time
        )
    )

    registry.register(
        Tool(
            name="calculate",
            description="Perform basic arithmetic.",
            parameters={
                "type": "object",

                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": [
                            "add",
                            "subtract",
                            "multiply",
                            "divide"
                        ]
                    },
                    "a": {
                        "type": "number"
                    },
                    "b": {
                        "type": "number"
                    }
                },

                "required": ["operation", "a", "b"],
                "additionalProperties": False
            },

            handler=calculate
        )
    )