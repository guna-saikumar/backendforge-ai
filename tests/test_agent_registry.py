import pytest

from agents.base import AgentConfig, AgentRole
from agents.registry import AgentRegistry


@pytest.fixture
def config():

    return AgentConfig(
        name="backend_agent",
        display_name="Backend Agent",
        role=AgentRole.BACKEND,
        description="Generates backend code",
        prompt_file="backend.txt",
        allowed_tools=["read_file"]
    )


def test_register_agent(config):

    registry = AgentRegistry()

    registry.register(config)

    assert registry.exists(
        "backend_agent"
    )


def test_get_agent(config):

    registry = AgentRegistry()

    registry.register(config)

    result = registry.get(
        "backend_agent"
    )

    assert result.role == AgentRole.BACKEND


def test_duplicate_agent(config):

    registry = AgentRegistry()

    registry.register(config)

    with pytest.raises(ValueError):

        registry.register(config)


def test_unknown_agent():

    registry = AgentRegistry()

    with pytest.raises(KeyError):

        registry.get("unknown_agent")


def test_disabled_agent(config):

    registry = AgentRegistry()

    disabled = config.model_copy(
        update={"enabled": False}
    )

    registry.register(disabled)

    assert registry.list_agents() == []

    assert len(
        registry.list_agents(
            enabled_only=False
        )
    ) == 1


def test_remove_agent(config):

    registry = AgentRegistry()

    registry.register(config)

    registry.remove("backend_agent")

    assert not registry.exists(
        "backend_agent"
    )