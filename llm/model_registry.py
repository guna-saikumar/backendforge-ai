import time
from decimal import Decimal, InvalidOperation

import httpx
from pydantic import BaseModel

from config.settings import Settings


class ModelInfo(BaseModel):

    id: str
    name: str
    context_length: int = 0

    is_free: bool = False
    supports_tools: bool = False


class ModelRegistry:

    def __init__(self, settings: Settings):

        self.settings = settings
        self.models: list[ModelInfo] = []
        self.last_updated = 0.0

    @staticmethod
    def is_zero_price(pricing: dict) -> bool:

        try:
            return (
                "prompt" in pricing
                and "completion" in pricing
                and Decimal(str(pricing["prompt"])) == 0
                and Decimal(str(pricing["completion"])) == 0
                and all(
                    Decimal(str(value)) == 0
                    for value in pricing.values()
                )
            )

        except (InvalidOperation, ValueError, TypeError):
            return False

    async def refresh(self, force: bool = False) -> list[ModelInfo]:

        cache_valid = (
            self.models
            and time.monotonic() - self.last_updated
            < self.settings.model_discovery_ttl_seconds
        )

        if cache_valid and not force:
            return self.models

        url = (
            f"{self.settings.openrouter_base_url.rstrip('/')}"
            "/models"
        )

        async with httpx.AsyncClient(timeout=30) as client:

            response = await client.get(url)
            response.raise_for_status()

        models = []

        for item in response.json().get("data", []):

            parameters = item.get(
                "supported_parameters"
            ) or []

            models.append(
                ModelInfo(
                    id=item["id"],
                    name=item.get("name", item["id"]),
                    context_length=item.get(
                        "context_length"
                    ) or 0,

                    is_free=self.is_zero_price(
                        item.get("pricing") or {}
                    ),

                    supports_tools="tools" in parameters
                )
            )

        self.models = models
        self.last_updated = time.monotonic()

        return self.models

    async def get_free_models(self, require_tools: bool = False) -> list[ModelInfo]:

        models = await self.refresh()

        return [
            model
            for model in models
            if model.is_free
            and (
                model.supports_tools
                or not require_tools
            )
        ]