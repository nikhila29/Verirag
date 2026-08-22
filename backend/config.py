"""Application settings, loaded from environment / .env file."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="VERIRAG_", extra="ignore"
    )

    # anthropic_api_key intentionally read via the SDK's own env resolution;
    # we only need to know whether generation should use the LLM path.
    model: str = "claude-opus-5"
    # Open-source fallback: a local Ollama server (https://ollama.com).
    # Auto-detected at startup; used when no hosted API key is set, or as
    # the runtime fallback if the hosted API errors.
    ollama_enabled: bool = True
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    top_k: int = 4
    min_confidence: float = 0.05
    chunk_size: int = 900
    chunk_overlap: int = 150
    max_answer_tokens: int = 1024
    store_path: str = "data/store.json"


@lru_cache
def get_settings() -> Settings:
    return Settings()
