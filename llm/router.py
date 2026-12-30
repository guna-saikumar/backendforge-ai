from openai import APIStatusError

from config.settings import Settings
from llm.base import BaseLLM, Message, LLMResponse
from llm.client import OpenRouterLLM
from llm.model_registry import ModelRegistry
from llm.budget_manager import BudgetManager


class ModelRouter(BaseLLM):

    def __init__(self, settings: Settings, client: OpenRouterLLM, registry: ModelRegistry, budget: BudgetManager):

        self.settings = settings
        self.client = client
        self.registry = registry
        self.budget = budget

    async def get_candidates(self, require_tools: bool) -> list[str]:

        preferred = self.settings.openrouter_model

        self.client.validate_model(preferred)

        models = await self.registry.get_free_models(
            require_tools=require_tools
        )

        eligible = [
            model.id
            for model in models
            if model.id.endswith(":free")
        ]

        candidates = []

        if preferred == "openrouter/free" or preferred in eligible:

            candidates.append(preferred)

        if self.settings.model_auto_fallback:

            candidates.extend(
                model
                for model in eligible
                if model not in candidates
            )

        if not candidates:

            raise RuntimeError(
                "No eligible free model available."
            )

        # At most one fallback attempt per generation.
        return candidates[:2]

    async def generate(self, messages: list[Message], tools: list[dict] | None = None) -> LLMResponse:

        candidates = await self.get_candidates(
            require_tools=bool(tools)
        )

        last_error = None

        for model in candidates:

            request_id = self.budget.reserve_request(
                model
            )

            try:

                response = await self.client.generate(
                    messages,
                    tools,
                    model=model
                )

            except APIStatusError as error:

                self.budget.fail_request(request_id)
                last_error = error

                # Model unavailable or provider failure.
                if error.status_code in {404, 502, 503}:

                    continue

                # Do not rotate models to bypass quotas.
                raise

            except Exception:

                self.budget.fail_request(request_id)
                raise

            self.budget.complete_request(
                request_id=request_id,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                total_tokens=response.total_tokens,
                model=response.model
            )

            return response

        raise RuntimeError(
            "Free model generation unavailable."
        ) from last_error