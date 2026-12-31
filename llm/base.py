from abc import ABC, abstractmethod
from typing import Literal

from pydantic import BaseModel, Field


class ToolCall(BaseModel):

    id: str
    name: str
    arguments: str


class Message(BaseModel):

    role: Literal[
        "system",
        "user",
        "assistant",
        "tool"
    ]

    content: str | None = None

    tool_calls: list[ToolCall] = Field(
        default_factory=list
    )

    tool_call_id: str | None = None

    # Internal metadata; never sent as top-level API fields.
    origin_provider: str | None = None
    provider_message: dict | None = None

    def to_api_message(self) -> dict:

        message = {
            "role": self.role,
            "content": self.content
        }

        if self.tool_calls:

            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments
                    }
                }
                for call in self.tool_calls
            ]

        if self.tool_call_id:

            message["tool_call_id"] = self.tool_call_id

        return message


class LLMResponse(BaseModel):

    content: str = ""
    model: str
    provider: str

    tool_calls: list[ToolCall] = Field(
        default_factory=list
    )

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    finish_reason: str | None = None
    provider_message: dict | None = None


class BaseLLM(ABC):

    @abstractmethod
    async def generate(self, messages: list[Message], tools: list[dict] | None = None) -> LLMResponse:
        ...
