"""Application settings, loaded from environment / .env file."""
from functools import lru_cache

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# Export .env values (API keys without the VERIRAG_ prefix) into os.environ
# so provider checks in generation.py see them. Real env vars always win.
load_dotenv()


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
    # Open-source models via Groq's hosted API (used when GROQ_API_KEY is set).
    groq_model: str = "openai/gpt-oss-120b"
    top_k: int = 4
    min_confidence: float = 0.05
    chunk_size: int = 900
    chunk_overlap: int = 150
    max_answer_tokens: int = 1024
    store_path: str = "data/store.json"
    # Optional MongoDB persistence (local or Atlas). When set, documents and
    # chunks live in Mongo instead of the JSON file; falls back to the file
    # if the server is unreachable at startup.
    mongo_uri: str = ""
    mongo_db: str = "verirag"


@lru_cache
def get_settings() -> Settings:
    return Settings()
