from llm.base import Message


class ContextManager:

    def __init__(
        self,
        max_characters: int = 24000
    ):

        self.max_characters = max_characters

    @staticmethod
    def message_size(message: Message) -> int:

        return len(message.model_dump_json())

    def total_size(
        self,
        messages: list[Message]
    ) -> int:

        return sum(
            self.message_size(message)
            for message in messages
        )

    def prepare(
        self,
        messages: list[Message]
    ) -> list[Message]:

        if not messages:
            return []

        system_messages = [
            message
            for message in messages
            if message.role == "system"
        ]

        turns: list[list[Message]] = []

        for message in messages:

            if message.role == "system":
                continue

            if message.role == "user" or not turns:

                turns.append([message])

            else:

                turns[-1].append(message)

        # Remove oldest complete conversation turns.
        while len(turns) > 1:

            current = system_messages + [
                message
                for turn in turns
                for message in turn
            ]

            if self.total_size(current) <= self.max_characters:
                break

            turns.pop(0)

        result = system_messages + [
            message
            for turn in turns
            for message in turn
        ]

        if self.total_size(result) > self.max_characters:

            raise RuntimeError(
                "Current task exceeds the context budget. "
                "Provide a smaller task or tool result."
            )

        return result