import json

from llm.base import Message, ToolCall
from tools.executor import ToolExecutor


class ToolCallingHandler:

    def __init__(self, executor: ToolExecutor):

        self.executor = executor

    async def handle(self, tool_calls: list[ToolCall]) -> list[Message]:

        messages = []

        for call in tool_calls:

            result = await self.executor.execute(
                call
            )

            messages.append(
                Message(
                    role="tool",
                    tool_call_id=call.id,

                    content=json.dumps(
                        result,
                        ensure_ascii=False
                    )
                )
            )

        return messages