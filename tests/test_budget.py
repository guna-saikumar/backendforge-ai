import pytest

from config.settings import Settings
from llm.budget_manager import (
    BudgetManager,
    BudgetExceededError
)


@pytest.fixture
def settings():

    return Settings(
        openrouter_api_key="mock-key",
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