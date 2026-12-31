import asyncio
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from time import monotonic
from math import isfinite

from openai import APIConnectionError, APIStatusError

from config.settings import Settings
from llm.base import BaseLLM, Message, LLMResponse
from llm.budget_manager import BudgetManager
from llm.client import CompatibleLLM


class ProviderUnavailableError(RuntimeError):
    """No configured provider can serve the request at the moment."""


class ModelRouter(BaseLLM):

    def __init__(
        self,
        settings: Settings,
        providers: list[CompatibleLLM],
        budget: BudgetManager
    ):
        self.settings = settings
        self.providers = providers
        self.budget = budget
        self.cooldowns: dict[str, float] = {}
        self.disabled: set[str] = set()
        self.active_provider: str | None = None

    def is_available(self, provider: str) -> bool:
        return (
            provider not in self.disabled
            and monotonic() >= self.cooldowns.get(provider, 0)
        )

    def set_cooldown(self, provider: str, seconds: float) -> None:
        self.cooldowns[provider] = monotonic() + seconds

    def retry_delay(self, error: APIStatusError) -> float:
        default = float(self.settings.provider_cooldown_seconds)
        value = error.response.headers.get("retry-after")

        if not value:
            return default

        try:
            seconds = float(value)
            return max(default, seconds) if isfinite(seconds) else default
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(value)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=UTC)
                seconds = (retry_at - datetime.now(UTC)).total_seconds()
                return max(default, seconds)
            except (ValueError, TypeError, OverflowError):
                return default

    def ordered_providers(self) -> list[CompatibleLLM]:
        if not self.settings.provider_auto_fallback:
            return self.providers[:1]

        return sorted(
            self.providers,
            key=lambda provider: provider.provider != self.active_provider
        )

    async def generate(
        self,
        messages: list[Message],
        tools: list[dict] | None = None
    ) -> LLMResponse:

        errors = []

        for client in self.ordered_providers():
            provider = client.provider

            if provider in self.disabled:
                errors.append(f"{provider}: disabled for this session")
                continue

            if not self.is_available(provider):
                remaining = max(0, int(self.cooldowns[provider] - monotonic()))
                errors.append(f"{provider}: cooldown ({remaining}s left)")
                continue

            request_id = self.budget.reserve_request(
                model=client.model,
                provider=provider
            )

            try:
                response = await client.generate(messages=messages, tools=tools)

            except APIStatusError as error:
                self.budget.fail_request(request_id)
                status = error.status_code

                if (
                    self.settings.provider_auto_fallback
                    and provider == "groq"
                    and status == 400
                    and not tools
                    and getattr(error, "code", None) == "tool_use_failed"
                    and "tool choice is none" in str(error).lower()
                    and "model called a tool" in str(error).lower()
                ):
                    errors.append(
                        f"{provider}: unexpected tool call in text-only request"
                    )
                    continue

                if status == 429:
                    self.set_cooldown(provider, self.retry_delay(error))
                    errors.append(f"{provider}: rate limit/quota reached")
                    continue

                if status in {401, 402, 404}:
                    self.disabled.add(provider)
                    errors.append(f"{provider}: unavailable (HTTP {status})")
                    continue

                if status in {408, 500, 502, 503, 504}:
                    self.set_cooldown(provider, self.retry_delay(error))
                    errors.append(f"{provider}: server error (HTTP {status})")
                    continue

                # Do not hide invalid requests or policy/permission failures
                # by automatically trying another service.
                raise

            except APIConnectionError:
                self.budget.fail_request(request_id)
                self.set_cooldown(
                    provider, self.settings.provider_cooldown_seconds
                )
                errors.append(f"{provider}: connection failed")
                continue

            except asyncio.CancelledError:
                self.budget.fail_request(request_id)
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

            self.active_provider = provider
            return response

        raise ProviderUnavailableError(
            "No configured LLM provider is currently available. "
            + "; ".join(errors)
        )
