from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import BadRequestError, RateLimitError

from config.settings import Settings
from llm.base import LLMResponse, Message, ToolCall
from llm.budget_manager import BudgetManager
from llm.client import serialize_messages
from llm.router import ModelRouter, ProviderUnavailableError


@pytest.fixture
def settings():
    return Settings(
        _env_file=None,
        provider_auto_fallback=True,
        provider_cooldown_seconds=300,
        enforce_daily_limit=False,
        enforce_session_limit=False
    )


def make_provider(name):
    return SimpleNamespace(
        provider=name,
        model=f"{name}-model",
        generate=AsyncMock(return_value=LLMResponse(
            content="Success",
            provider=name,
            model=f"{name}-model",
            prompt_tokens=20,
            completion_tokens=10,
            total_tokens=30
        ))
    )


def make_error(status):
    request = httpx.Request("POST", "https://example.com/chat")
    response = httpx.Response(
        status, request=request,
        headers={"retry-after": "600"} if status == 429 else {}
    )
    error_type = RateLimitError if status == 429 else BadRequestError
    return error_type("Mock HTTP error", response=response, body={})


@pytest.mark.asyncio
async def test_fallback_and_cooldown(settings, tmp_path):
    budget = BudgetManager(settings, tmp_path / "usage.db")
    openrouter = make_provider("openrouter")
    groq = make_provider("groq")
    openrouter.generate.side_effect = make_error(429)

    router = ModelRouter(settings, [openrouter, groq], budget)
    first = await router.generate(messages=[])
    second = await router.generate(messages=[])

    assert first.provider == second.provider == "groq"
    assert router.active_provider == "groq"
    assert not router.is_available("openrouter")
    assert openrouter.generate.await_count == 1
    assert groq.generate.await_count == 2

    providers = {row["provider"]: row for row in budget.get_provider_usage()}
    assert providers["openrouter"]["failed"] == 1
    assert providers["groq"]["calls"] == 2
    assert providers["groq"]["tokens"] == 60


@pytest.mark.asyncio
async def test_all_providers_unavailable(settings, tmp_path):
    providers = [make_provider("openrouter"), make_provider("groq")]
    for provider in providers:
        provider.generate.side_effect = make_error(429)

    router = ModelRouter(
        settings, providers, BudgetManager(settings, tmp_path / "usage.db")
    )

    with pytest.raises(ProviderUnavailableError):
        await router.generate(messages=[])

    # Cooling-down providers do not incur extra requests.
    with pytest.raises(ProviderUnavailableError):
        await router.generate(messages=[])

    assert all(p.generate.await_count == 1 for p in providers)


@pytest.mark.asyncio
async def test_invalid_request_not_hidden_by_fallback(settings, tmp_path):
    openrouter = make_provider("openrouter")
    groq = make_provider("groq")
    openrouter.generate.side_effect = make_error(400)

    router = ModelRouter(
        settings, [openrouter, groq],
        BudgetManager(settings, tmp_path / "usage.db")
    )

    with pytest.raises(BadRequestError):
        await router.generate(messages=[])

    groq.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_fallback_disabled(settings, tmp_path):
    settings.provider_auto_fallback = False
    openrouter = make_provider("openrouter")
    groq = make_provider("groq")
    openrouter.generate.side_effect = make_error(429)

    router = ModelRouter(
        settings, [openrouter, groq],
        BudgetManager(settings, tmp_path / "usage.db")
    )

    with pytest.raises(ProviderUnavailableError):
        await router.generate(messages=[])

    groq.generate.assert_not_awaited()


def test_tool_history_preserves_native_arguments_and_metadata():
    call = ToolCall(id="1", name="read_file", arguments='{"path":"main.py"}')
    native = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": "1", "type": "function",
            "function": {"name": "read_file", "arguments": call.arguments},
            "extra_content": {"google": {"thought_signature": "opaque-test-value"}}
        }]
    }

    messages = [
        Message(role="user", content="Read main.py"),
        Message(
            role="assistant",
            tool_calls=[call],
            origin_provider="gemini",
            provider_message=native
        ),
        Message(role="tool", tool_call_id="1", content='{"success":true}')
    ]

    same_provider = serialize_messages(messages, "gemini")
    assert same_provider[1] == native
    assert same_provider[2]["role"] == "tool"
    assert same_provider[1]["tool_calls"][0]["function"]["arguments"] == call.arguments

    other_provider = serialize_messages(messages, "groq")
    assert all(msg["role"] != "tool" for msg in other_provider)
    assert "opaque-test-value" not in str(other_provider)
    assert "read_file" in other_provider[-1]["content"]


def test_build_providers_respects_explicit_selection_and_free_flags(monkeypatch):
    from unittest.mock import MagicMock
    from llm import client as module

    fake_client = MagicMock()
    monkeypatch.setattr(module, "AsyncOpenAI", fake_client)

    configured = Settings(
        _env_file=None,
        llm_provider="auto",
        llm_provider_priority="gemini,openrouter,groq,ollama",
        allow_paid_models=False,
        openrouter_api_key="mock-openrouter",
        groq_api_key="mock-groq",
        groq_free_tier_confirmed=True,
        gemini_api_key="mock-gemini",
        gemini_free_tier_confirmed=False,
        ollama_enabled=False
    )

    assert [p.provider for p in module.build_providers(configured)] == [
        "openrouter", "groq"
    ]

    configured.llm_provider = "groq"
    fake_client.reset_mock()
    assert [p.provider for p in module.build_providers(configured)] == ["groq"]
    assert fake_client.call_count == 1

    configured.llm_provider = "gemini"
    fake_client.reset_mock()
    with pytest.raises(RuntimeError):
        module.build_providers(configured)
    fake_client.assert_not_called()


def test_paid_openrouter_model_is_rejected(monkeypatch):
    from unittest.mock import MagicMock
    from llm import client as module

    fake_client = MagicMock()
    monkeypatch.setattr(module, "AsyncOpenAI", fake_client)

    configured = Settings(
        _env_file=None,
        llm_provider="openrouter",
        allow_paid_models=False,
        openrouter_api_key="mock",
        openrouter_model="example/paid-model"
    )

    with pytest.raises(ValueError):
        module.build_providers(configured)

    fake_client.assert_not_called()


@pytest.mark.asyncio
async def test_provider_client_keeps_json_string(monkeypatch):
    from unittest.mock import MagicMock
    from llm import client as module

    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock()

    monkeypatch.setattr(module, "AsyncOpenAI", lambda **kwargs: mock_client)

    configured = Settings(
        _env_file=None,
        llm_provider="groq",
        allow_paid_models=False,
        groq_api_key="mock-groq",
        groq_free_tier_confirmed=True
    )

    provider = module.build_providers(configured)[0]

    arguments = '{"path":"main.py"}'

    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=None,
                tool_calls=[SimpleNamespace(
                    type="function",
                    id="call_1",
                    function=SimpleNamespace(name="read_file", arguments=arguments)
                )]
            ),
            finish_reason="tool_calls"
        )],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        model="openai/gpt-oss-20b"
    )

    response = await provider.generate([Message(role="user", content="Read a file")])

    assert response.tool_calls[0].arguments == arguments
    assert isinstance(response.tool_calls[0].arguments, str)
    assert response.total_tokens == 15
