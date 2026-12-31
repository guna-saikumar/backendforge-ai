import pytest

from config.settings import Settings
from llm.budget_manager import (
    BudgetManager,
    BudgetExceededError
)


@pytest.fixture
def settings():

    return Settings(
        _env_file=None,
        openrouter_api_key="mock-key",
        enforce_daily_limit=True,
        enforce_session_limit=True,
        max_daily_llm_calls=3,
        max_session_llm_calls=2
    )


def test_request_reservation(
    settings,
    tmp_path
):

    budget = BudgetManager(
        settings,
        tmp_path / "usage.db"
    )

    budget.reserve_request("mock:free")

    assert budget.get_usage()["daily_calls"] == 1


def test_session_limit(
    settings,
    tmp_path
):

    budget = BudgetManager(
        settings,
        tmp_path / "usage.db"
    )

    budget.reserve_request("mock:free")
    budget.reserve_request("mock:free")

    with pytest.raises(BudgetExceededError):

        budget.reserve_request("mock:free")


def test_persistent_daily_usage(
    settings,
    tmp_path
):

    db_path = tmp_path / "usage.db"

    first = BudgetManager(
        settings,
        db_path
    )

    first.reserve_request("mock:free")

    second = BudgetManager(
        settings,
        db_path
    )

    assert second.get_usage()["daily_calls"] == 1
    assert second.get_usage()["session_calls"] == 0


def test_daily_limit(
    settings,
    tmp_path
):

    db_path = tmp_path / "usage.db"

    first = BudgetManager(settings, db_path)

    first.reserve_request("mock:free")
    first.reserve_request("mock:free")

    second = BudgetManager(settings, db_path)

    second.reserve_request("mock:free")

    with pytest.raises(BudgetExceededError):

        second.reserve_request("mock:free")


def test_token_tracking(
    settings,
    tmp_path
):

    budget = BudgetManager(
        settings,
        tmp_path / "usage.db"
    )

    request_id = budget.reserve_request(
        "mock:free"
    )

    budget.complete_request(
        request_id=request_id,
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        model="mock:free"
    )

    assert budget.get_usage()["daily_tokens"] == 150


def test_disabled_limits_keep_tracking(tmp_path):
    settings = Settings(
        _env_file=None,
        max_daily_llm_calls=1,
        max_session_llm_calls=1,
        enforce_daily_limit=False,
        enforce_session_limit=False
    )

    budget = BudgetManager(settings, tmp_path / "usage.db")
    budget.reserve_request("openrouter/free", "openrouter")
    request_id = budget.reserve_request("openai/gpt-oss-20b", "groq")
    budget.complete_request(request_id, 10, 5, 15, "openai/gpt-oss-20b")

    usage = budget.get_usage()
    assert usage["daily_calls"] == 2
    assert usage["session_calls"] == 2
    assert usage["daily_remaining"] is None
    assert usage["session_remaining"] is None

    providers = {row["provider"]: row for row in budget.get_provider_usage()}
    assert providers["openrouter"]["calls"] == 1
    assert providers["groq"]["tokens"] == 15


def test_legacy_usage_migration(settings, tmp_path):
    from contextlib import closing
    import sqlite3

    db_path = tmp_path / "legacy.db"
    with closing(sqlite3.connect(db_path)) as connection, connection:
        connection.execute("""
            CREATE TABLE llm_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                usage_date TEXT NOT NULL,
                model TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'attempted',
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
        """)
        connection.execute("""
            INSERT INTO llm_usage
            (session_id, usage_date, model, status, total_tokens, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, ("old", BudgetManager.today(), "mock:free", "completed", 99, "old"))

    budget = BudgetManager(settings, db_path)
    assert budget.get_usage()["daily_tokens"] == 99
    assert budget.get_provider_usage() == [
        {"provider": "openrouter", "calls": 1, "tokens": 99, "failed": 0}
    ]
