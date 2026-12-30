from agents.base import AgentConfig


class AgentRegistry:

    def __init__(self):

        self._agents: dict[str, AgentConfig] = {}

    def register(self, config: AgentConfig) -> None:

        if config.name in self._agents:

            raise ValueError(
                f"Agent already registered: {config.name}"
            )

        self._agents[config.name] = config

    def get(self, name: str) -> AgentConfig:

        if name not in self._agents:

            raise KeyError(
                f"Agent not found: {name}"
            )

        return self._agents[name]

    def list_agents(self, enabled_only: bool = True) -> list[AgentConfig]:

        agents = list(self._agents.values())

        if enabled_only:

            agents = [
                agent
                for agent in agents
                if agent.enabled
            ]

        return agents

    def exists(self, name: str) -> bool:

        return name in self._agents

    def remove(self, name: str) -> None:

        if name not in self._agents:

            raise KeyError(
                f"Agent not found: {name}"
            )

        del self._agents[name]