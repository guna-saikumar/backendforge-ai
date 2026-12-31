from pathlib import Path

from llm.base import BaseLLM, Message, LLMResponse
from llm.context_manager import ContextManager
from llm.tool_calling import ToolCallingHandler
from tools.registry import ToolRegistry

CODE_GENERATION_RULES = """
When generating code:
- Do not include comments unless absolutely necessary.
- If a comment is necessary, use a short, single-line comment.
- Do not use multiline comments or explanatory docstrings.
- Do not explain obvious code, imports, variables, or functions.
- Write clean, concise, readable, and production-ready code.
- Avoid unnecessary explanations and redundant code.
- Avoid unnecessary explanations in tool calls.
- Do not regenerate unchanged files.
- Prefer targeted patches over full-file rewrites.
- Return concise task summaries.
- Avoid repeating previously completed operations.
"""

class ActorAgent:

    def __init__(
        self,
        llm: BaseLLM,
        system_prompt: str,
        registry: ToolRegistry,
        tool_handler: ToolCallingHandler,
        context_manager: ContextManager,
        max_iterations: int = 8
    ):

        self.name = "Actor Agent"

        self.llm = llm
        self.registry = registry
        self.tool_handler = tool_handler
        self.context_manager = context_manager

        self.max_iterations = max_iterations

        self.messages: list[Message] = [
            Message(
                role="system",
                content=f"{system_prompt}\n\n{CODE_GENERATION_RULES}"
            )
        ]

    @classmethod
    def from_prompt_file(cls, prompt_path: Path, **kwargs) -> "ActorAgent":

        return cls(
            system_prompt=prompt_path.read_text(
                encoding="utf-8"
            ),
            **kwargs
        )

    async def run(self, user_input: str) -> LLMResponse:

        working_messages = [
            *self.messages,

            Message(
                role="user",
                content=user_input
            )
        ]

        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_tokens = 0

        for iteration in range(self.max_iterations):

            prepared_messages = (
                self.context_manager.prepare(
                    working_messages
                )
            )

            final_iteration = iteration == self.max_iterations - 1

            if final_iteration:
                prepared_messages[0] = prepared_messages[0].model_copy(
                    update={
                        "content": (
                            f"{prepared_messages[0].content}\n\n"
                            "No further tool calls are available. "
                            "Return the final response using actual observations. "
                            "Report incomplete work honestly. "
                            "Follow the required format."
                        )
                    }
                )

            response = await self.llm.generate(
                messages=prepared_messages,
                tools=None if final_iteration else self.registry.get_schemas()
            )

            if final_iteration and response.tool_calls:
                raise RuntimeError(
                    "Model requested tools during final reporting."
                )

            total_prompt_tokens += response.prompt_tokens

            total_completion_tokens += (
                response.completion_tokens
            )

            total_tokens += response.total_tokens

            if response.finish_reason == "length":

                raise RuntimeError(
                    "Model response was truncated."
                )

            assistant_message = Message(
                role="assistant",
                content=response.content or None,
                tool_calls=response.tool_calls,
                origin_provider=response.provider,
                provider_message=response.provider_message
            )

            working_messages.append(
                assistant_message
            )

            # No tool calls means the model has
            # returned its final answer.
            if not response.tool_calls:

                if not response.content.strip():

                    raise RuntimeError(
                        "Agent returned an empty response."
                    )

                self.messages = working_messages

                return response.model_copy(
                    update={
                        "prompt_tokens": total_prompt_tokens,

                        "completion_tokens": (
                            total_completion_tokens
                        ),

                        "total_tokens": total_tokens
                    }
                )

            # Execute tools and collect observations.
            tool_messages = await self.tool_handler.handle(
                response.tool_calls
            )

            working_messages.extend(
                tool_messages
            )

        raise RuntimeError(
            "Maximum agent iterations reached."
        )

    def reset(self) -> None:

        self.messages = self.messages[:1]
