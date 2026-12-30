from agents.actor import ActorAgent

from core.dispatcher import AgentDispatcher

from llm.base import LLMResponse


class MasterAgent(ActorAgent):

    def __init__(self, dispatcher: AgentDispatcher, **kwargs):

        super().__init__(**kwargs)

        self.name = "Master Agent"

        self.dispatcher = dispatcher

    async def run(self, user_input: str) -> LLMResponse:

        self.dispatcher.reset()

        response = await super().run(
            user_input
        )

        return response.model_copy(
            update={
                "prompt_tokens": (
                    response.prompt_tokens
                    + self.dispatcher.prompt_tokens
                ),
                "completion_tokens": (
                    response.completion_tokens
                    + self.dispatcher.completion_tokens
                ),
                "total_tokens": (
                    response.total_tokens
                    + self.dispatcher.total_tokens
                )
            }
        )