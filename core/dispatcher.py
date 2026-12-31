from agents.base import AgentResult
from agents.factory import AgentFactory
from agents.registry import AgentRegistry

from openai import APIStatusError

from llm.budget_manager import BudgetExceededError
from llm.router import ProviderUnavailableError


class AgentDispatcher:

    def __init__(
        self,
        registry: AgentRegistry,
        factory: AgentFactory,
        max_delegations: int = 5,
        max_task_characters: int = 12000,
        max_result_characters: int = 6000
    ):

        self.registry = registry
        self.factory = factory

        self.max_delegations = max_delegations

        self.max_task_characters = (
            max_task_characters
        )

        self.max_result_characters = (
            max_result_characters
        )

        self.delegation_count = 0

        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0

    def reset(self) -> None:

        self.delegation_count = 0

        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0

    async def dispatch(self, agent_name: str, task: str, *,
                       structured_report: bool = False) -> AgentResult:

        if self.delegation_count >= self.max_delegations:

            return AgentResult(
                agent_name=agent_name,
                success=False,
                error="Delegation limit reached."
            )

        if not task.strip():

            return AgentResult(
                agent_name=agent_name,
                success=False,
                error="Task cannot be empty."
            )

        if len(task) > self.max_task_characters:

            return AgentResult(
                agent_name=agent_name,
                success=False,
                error="Delegated task is too large."
            )

        try:

            config = self.registry.get(
                agent_name
            )

            agent = (
                self.factory.create(config, structured_report=True)
                if structured_report else self.factory.create(config)
            )

            self.delegation_count += 1

            response = await agent.run(task)

            self.prompt_tokens += (
                response.prompt_tokens
            )

            self.completion_tokens += (
                response.completion_tokens
            )

            self.total_tokens += (
                response.total_tokens
            )

            content = response.content

            if len(content) > self.max_result_characters:

                content = (
                    content[:self.max_result_characters]
                    + "\n[Result truncated]"
                )

            return AgentResult(
                agent_name=agent_name,
                success=True,
                content=content,
                model=response.model,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=(
                    response.completion_tokens
                ),
                total_tokens=response.total_tokens
            )

        except (BudgetExceededError, ProviderUnavailableError, APIStatusError):

            # A shared provider or budget failure cannot be fixed by delegation.
            raise

        except KeyError:

            return AgentResult(
                agent_name=agent_name,
                success=False,
                error="Requested agent is unavailable."
            )

        except RuntimeError as error:

            return AgentResult(
                agent_name=agent_name,
                success=False,
                error=f"Agent execution failed: {error}"[:600]
            )

        except Exception as error:

            return AgentResult(
                agent_name=agent_name,
                success=False,
                error=(
                    f"Agent execution failed: "
                    f"{type(error).__name__}"
                )
            )
