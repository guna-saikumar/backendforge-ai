import asyncio
import json
import time
import inspect

from jsonschema import validate
from jsonschema.exceptions import ValidationError

from openai import APIStatusError

from llm.base import ToolCall
from llm.budget_manager import BudgetExceededError
from llm.router import ProviderUnavailableError

from security.approval import ApprovalManager
from security.audit import AuditLogger
from security.permissions import PermissionManager

from tools.registry import ToolRegistry


class ToolExecutor:

    def __init__(
        self,
        registry: ToolRegistry,
        timeout: int = 10,
        max_calls: int = 20,
        permissions: PermissionManager | None = None,
        approval: ApprovalManager | None = None,
        audit: AuditLogger | None = None,
        max_output_characters: int = 6000
    ):

        self.registry = registry
        self.timeout = timeout
        self.max_calls = max_calls

        self.permissions = (
            permissions or PermissionManager()
        )

        self.approval = approval
        self.audit = audit

        self.max_output_characters = max_output_characters

        self.execution_count = 0

    async def execute(self, call: ToolCall) -> dict:

        started = time.perf_counter()
        status = "failed"

        try:

            if self.execution_count >= self.max_calls:

                return {
                    "success": False,
                    "error": "Session tool limit reached."
                }

            self.execution_count += 1

            tool = self.registry.get(call.name)

            arguments = json.loads(call.arguments)

            validate(
                instance=arguments,
                schema=tool.parameters
            )

            if not self.permissions.is_allowed(
                tool.permission
            ):

                status = "denied"

                return {
                    "success": False,
                    "error": "Tool permission denied."
                }

            if self.permissions.needs_approval(
                tool.permission
            ):

                if self.approval is None:

                    status = "denied"

                    return {
                        "success": False,
                        "error": "Approval manager unavailable."
                    }

                approved = self.approval.request(
                    tool.name,
                    arguments
                )

                if not approved:

                    status = "denied"

                    return {
                        "success": False,
                        "error": "User rejected operation."
                    }

            if inspect.iscoroutinefunction(tool.handler):

               result = await tool.handler(
                **arguments
            )

            else:

                result = await asyncio.wait_for(
                    asyncio.to_thread(
                        tool.handler,
                        **arguments
                    ),
                    timeout=self.timeout
                )

            successful = not (
                isinstance(result, dict)
                and result.get("success") is False
            )

            status = "success" if successful else "failed"

            serialized = json.dumps(
                result,
                ensure_ascii=False
            )

            if len(serialized) > self.max_output_characters:

                result = {
                    "truncated": True,
                    "preview": serialized[
                        :self.max_output_characters
                    ]
                }

            return {
                "success": successful,
                "tool": call.name,
                "data": result
            }

        except (BudgetExceededError, ProviderUnavailableError, APIStatusError):

            # Propagate provider failures from delegated agents.
            raise

        except KeyError:

            error = "Tool is not registered."

        except json.JSONDecodeError:

            error = "Invalid JSON arguments."

        except ValidationError:

            error = "Arguments failed schema validation."

        except PermissionError:

            status = "denied"
            error = "Workspace or permission access denied."

        except FileExistsError:

            error = (
                "File already exists. "
                "Read it before requesting overwrite."
            )

        except FileNotFoundError:

            error = "Requested file does not exist."

        except TimeoutError:

            error = "Tool execution timed out."

        except ZeroDivisionError:

            error = "Division by zero is not allowed."

        except Exception as exception:

            error = (
                f"Tool execution failed: "
                f"{type(exception).__name__}"
            )

        finally:

            if self.audit is not None:

                duration = (
                    time.perf_counter() - started
                ) * 1000

                self.audit.log(
                    tool_name=call.name,
                    status=status,
                    duration_ms=duration
                )

        return {
            "success": False,
            "tool": call.name,
            "error": error
        }


class RestrictedToolExecutor:

    def __init__(self, executor: ToolExecutor, registry: ToolRegistry):

        self.executor = executor
        self.registry = registry

    @property
    def execution_count(self) -> int:

        return self.executor.execution_count

    async def execute(self, call: ToolCall) -> dict:

        try:

            self.registry.get(call.name)

        except KeyError:

            return {
                "success": False,
                "tool": call.name,
                "error": (
                    "This tool is not assigned "
                    "to the current agent."
                )
            }

        return await self.executor.execute(call)
