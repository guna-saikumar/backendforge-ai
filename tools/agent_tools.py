from agents.registry import AgentRegistry
from core.dispatcher import AgentDispatcher

from tools.base import Tool
from tools.registry import ToolRegistry


class AgentTools:

    def __init__(self, registry: AgentRegistry, dispatcher: AgentDispatcher):

        self.registry = registry
        self.dispatcher = dispatcher

    def list_agents(self) -> dict:

        return {
            "agents": [
                {
                    "name": agent.name,
                    "display_name": agent.display_name,
                    "role": agent.role.value,
                    "description": agent.description
                }
                for agent in self.registry.list_agents()
            ]
        }

    async def delegate_task(self, agent_name: str, task: str) -> dict:

        result = await self.dispatcher.dispatch(
            agent_name=agent_name,
            task=task
        )

        return result.model_dump(
            mode="json"
        )


def register_agent_tools(registry: ToolRegistry, agent_tools: AgentTools) -> None:

    registry.register(
        Tool(
            name="list_agents",
            description=(
                "List available specialized agents "
                "and their responsibilities."
            ),
            parameters={
                "type": "object",
                "properties": {},
                "additionalProperties": False
            },
            handler=agent_tools.list_agents
        )
    )

    registry.register(
        Tool(
            name="delegate_task",
            description=(
                "Delegate a specific task to an "
                "available specialist agent."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "agent_name": {
                        "type": "string"
                    },
                    "task": {
                        "type": "string",
                        "minLength": 1
                    }
                },
                "required": [
                    "agent_name",
                    "task"
                ],
                "additionalProperties": False
            },
            handler=agent_tools.delegate_task
        )
    )