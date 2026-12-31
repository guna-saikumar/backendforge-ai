from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):

    # Application
    app_name: str = "BackendForge AI"
    app_version: str = "0.5.0"

    app_env: Literal[
        "development",
        "test",
        "production"
    ] = "development"

    # LLM Configuration
    llm_provider: Literal["auto", "openrouter", "groq", "gemini", "ollama"] = "auto"
    llm_provider_priority: str = "openrouter,groq,gemini,ollama"
    provider_auto_fallback: bool = True
    provider_cooldown_seconds: int = Field(default=300, gt=0)
    llm_request_timeout_seconds: int = Field(default=120, gt=0)

    openrouter_api_key: SecretStr | None = None

    openrouter_base_url: str = (
        "https://openrouter.ai/api/v1"
    )

    openrouter_model: str = "openrouter/free"

    # Optional cloud/local providers
    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-20b"
    groq_free_tier_confirmed: bool = False

    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.1-flash-lite"
    gemini_free_tier_confirmed: bool = False

    ollama_enabled: bool = False
    ollama_model: str = "qwen3:4b"

    # LLM Settings
    llm_temperature: float = Field(
        default=0.2,
        ge=0,
        le=2
    )

    llm_max_tokens: int = Field(
        default=4096,
        gt=0
    )

    llm_timeout_seconds: int = Field(
        default=90,
        gt=0
    )

    # Budget Settings
    allow_paid_models: bool = False
    enforce_daily_limit: bool = True
    enforce_session_limit: bool = True
    max_daily_llm_calls: int = Field(default=50, gt=0)
    max_session_llm_calls: int = Field(default=20, gt=0)

    # Agent Settings
    max_agent_iterations: int = Field(default=8, gt=0)
    max_task_retries: int = Field(default=3, ge=0)
    max_parallel_agents: int = Field(default=2, gt=0)

    # Workspace
    workspace_path: Path = BASE_DIR / "workspace"
    template_path: Path = BASE_DIR / "templates"

    # Security
    sandbox_enabled: bool = True
    require_approval: bool = True

    # RSI Settings
    memory_enabled: bool = True
    self_correction_enabled: bool = True
    exploration_enabled: bool = False

    # Logging
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )

    #### PHASE 2 SETTINGS ####
    # Model management
    model_auto_fallback: bool = True

    model_discovery_ttl_seconds: int = Field(
        default=600,
        gt=0
    )

    # Context management
    max_context_characters: int = Field(
        default=24000,
        gt=0
    )

    # Tool execution
    max_tool_calls_per_session: int = Field(
        default=20,
        gt=0
    )

    tool_timeout_seconds: int = Field(
        default=10,
        gt=0
    )

    # Persistent storage
    data_path: Path = BASE_DIR / "data"

    ### PHASE 3 SETTINGS ####
    # Workspace restrictions
    max_file_size_bytes: int = Field(default=65536, gt=0)

    max_tool_output_characters: int = Field(
        default=6000,
        gt=0
    )

    max_directory_entries: int = Field(default=100, gt=0)

    max_search_results: int = Field(default=30, gt=0)

    # Terminal execution
    command_timeout_seconds: int = Field(default=15, gt=0)

    # Docker sandbox
    sandbox_image: str = "python:3.13-slim"

    sandbox_memory: str = "256m"

    sandbox_cpus: float = Field(default=1.0, gt=0)

    sandbox_timeout_seconds: int = Field(default=30, gt=0)

    # Logging
    log_path: Path = BASE_DIR / "logs"

    ### PHASE 4 SETTINGS ####
    # Multi-agent configuration
    multi_agent_enabled: bool = True

    agent_config_path: Path = (
        BASE_DIR / "config" / "agents.json"
    )

    max_delegations_per_task: int = Field(
        default=5,
        gt=0
    )

    max_specialist_llm_calls: int = Field(
        default=6,
        gt=0
    )

    max_agent_task_characters: int = Field(
        default=12000,
        gt=0
    )

    max_agent_result_characters: int = Field(
        default=6000,
        gt=0
    )


    task_planning_enabled: bool = True
    max_plan_tasks: int = Field(default=6, ge=1, le=12)
    max_plan_goal_characters: int = Field(default=4000, ge=1, le=8000)


@lru_cache
def get_settings() -> Settings:
    return Settings()
