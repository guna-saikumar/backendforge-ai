from openai import AsyncOpenAI

from config.settings import Settings
from llm.base import (
    BaseLLM,
    Message,
    LLMResponse,
    ToolCall
)


class OpenRouterLLM(BaseLLM):

    def __init__(self, settings: Settings):

        self.settings = settings
        self.model = settings.openrouter_model

        self.client = AsyncOpenAI(
            api_key=(
                settings.openrouter_api_key
                .get_secret_value()
            ),
            base_url=settings.openrouter_base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=0
        )

    def validate_model(self, model: str) -> None:

        is_free = (
            model == "openrouter/free"
            or model.endswith(":free")
        )

        if not self.settings.allow_paid_models and not is_free:

            raise ValueError(
                "Paid models are disabled."
            )

    async def generate(self, messages: list[Message], tools: list[dict] | None = None, *, model: str | None = None) -> LLMResponse:

        selected_model = model or self.model

        self.validate_model(selected_model)

        payload = {
            "model": selected_model,

            "messages": [
                message.to_api_message()
                for message in messages
            ],

            "temperature": self.settings.llm_temperature,

            "max_tokens": self.settings.llm_max_tokens
        }

        if tools:

            payload["tools"] = tools
            payload["tool_choice"] = "auto"

            payload["extra_body"] = {
                "provider": {
                    "require_parameters": True
                }
            }

        response = await self.client.chat.completions.create(
            **payload
        )

        if not response.choices:

            raise RuntimeError(
                "No response choices returned."
            )

        choice = response.choices[0]
        usage = response.usage

        tool_calls = [
            ToolCall(
                id=call.id,
                name=call.function.name,
                arguments=call.function.arguments
            )
            for call in choice.message.tool_calls or []
            if call.type == "function"
        ]

        return LLMResponse(
            content=choice.message.content or "",
            model=response.model,
            provider="openrouter",
            tool_calls=tool_calls,

            prompt_tokens=usage.prompt_tokens if usage else 0,

            completion_tokens=(
                usage.completion_tokens if usage else 0
            ),

            total_tokens=usage.total_tokens if usage else 0,

            finish_reason=choice.finish_reason
        )

    async def close(self) -> None:

        await self.client.close()