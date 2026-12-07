import os
from functools import lru_cache
from pathlib import Path

from fastapi import Request
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, PrivateAttr, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
BACKEND_ENV_FILE = BACKEND_DIR / ".env"


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    provider: str
    chat_url: str
    model: str
    api_key_env: str | None = None
    min_max_tokens: int = 10000
    structured_max_tokens: int = 10000
    max_concurrent_requests: int | None = Field(default=None, ge=1)
    notes: str | None = None


DEFAULT_LLM_CONFIG = LLMConfig(
    name="GLM 5.3 Flash via OpenRouter",
    provider="openrouter",
    chat_url="https://openrouter.ai/api/v1/chat/completions",
    model="z-ai/glm-5.3-flash",
    api_key_env="OPENROUTER_API_KEY",
    min_max_tokens=10000,
    structured_max_tokens=10000,
    max_concurrent_requests=4,
)


class HumanClueExample(BaseModel):
    model_config = ConfigDict(frozen=True)

    target: str = Field(min_length=1)
    clue: str = Field(min_length=1)
    rationale: str = Field(min_length=1)


class Settings(BaseSettings):
    _human_clue_examples: dict[str, tuple[HumanClueExample, ...]] = PrivateAttr(default_factory=dict)

    # Application metadata.
    app_name: str = "LLMposter API"

    # Settings from backend/.env.example.
    app_env: str = Field(default="development", alias="APP_ENV")
    backend_cors_origins: str = Field(
        default="http://localhost:3000",
        alias="BACKEND_CORS_ORIGINS",
    )
    backend_cors_origin_regex: str | None = Field(
        default=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
        alias="BACKEND_CORS_ORIGIN_REGEX",
    )
    database_url: str = Field(
        default="postgresql+psycopg://postgres:postgres@localhost:5432/llmposter",
        alias="DATABASE_URL",
    )
    agent_config_source: str = Field(default="static", alias="AGENT_CONFIG_SOURCE")
    # Experiment-tunable settings.
    llm_config: LLMConfig = DEFAULT_LLM_CONFIG
    openrouter_strict_gameplay_schema_enabled: bool = False
    vote_probabilities_enabled: bool = False
    inference_mode: str = Field(default="remote")
    discussion_duration_seconds: int = Field(default=120, ge=1, le=600)
    discussion_debounce_seconds: float = Field(default=0.5, gt=0, le=60)
    discussion_cooldown_seconds: float = Field(default=2, gt=0, le=60)
    discussion_silence_seconds: float = Field(default=10, gt=0, le=600)
    discussion_max_concurrent_turns: int = Field(default=4, ge=1, le=64)
    debate_episode_capture_enabled: bool = False
    debate_episode_retrieval_enabled: bool = False
    debate_episode_corpus_path: Path | None = None
    clue_prompt_technique: str = Field(default="few_shot")
    imposter_clue_rag_enabled: bool = False
    non_imposter_clue_rag_enabled: bool = False
    embedding_model_name: str = "gemini-embedding-001"
    embedding_model_server_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_api_key: SecretStr | None = None
    word_selection_mode: str = Field(default="random")
    fixed_secret_word: str = Field(default="satellite")
    fixed_topic: str = Field(
        default="Space and astronomy",
        validation_alias=AliasChoices("fixed_topic", "fixed_imposter_hint"),
    )

    model_config = SettingsConfigDict(
        env_file=BACKEND_ENV_FILE,
        extra="ignore",
    )

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.backend_cors_origins.split(",") if origin.strip()]

    def get_env_value(self, name: str) -> str | None:
        value = os.getenv(name)
        if value is not None:
            return value

        return _read_env_file_value(BACKEND_ENV_FILE, name)


def _read_env_file_value(env_file: Path, name: str) -> str | None:
    if not env_file.exists():
        return None

    for line in env_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue

        key, value = stripped.split("=", 1)
        if key.strip() == name:
            return value.strip().strip("\"'")

    return None


@lru_cache
def get_settings() -> Settings:
    return Settings()


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


settings = get_settings()
