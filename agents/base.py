from enum import StrEnum

from pydantic import BaseModel, Field


class AgentRole(StrEnum):

    MASTER = "master"
    PLANNER = "planner"
    BACKEND = "backend"
    DATABASE = "database"
    BASH = "bash"
    FILESYSTEM = "filesystem"
    VERIFIER = "verifier"
    CUSTOM = "custom"


class AgentConfig(BaseModel):

    name: str = Field(
        pattern=r"^[a-z][a-z0-9_]{2,63}$"
    )

    display_name: str

    role: AgentRole

    description: str

    prompt_file: str

    allowed_tools: list[str] = Field(
        default_factory=list
    )

    max_iterations: int = Field(
        default=4,
        ge=1,
        le=10
    )

    enabled: bool = True


class AgentResult(BaseModel):

    agent_name: str

    success: bool

    content: str = ""

    model: str = ""

    prompt_tokens: int = 0

    completion_tokens: int = 0

    total_tokens: int = 0

    error: str | None = None