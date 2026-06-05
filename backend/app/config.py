"""
Central config: reads every setting from the .env file (or real env vars).

Why pydantic-settings?
  - It validates types at startup (no silent string/int mismatches).
  - It reads from .env automatically — no dotenv() call needed in every module.
  - A single `settings` singleton is imported everywhere; no global dict juggling.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,   # DB_URL and db_url are the same
    )

    # Required — app won't start without these
    db_url: str
    gemini_api_key: str

    # Chunking
    chunk_size: int = 500
    chunk_overlap: int = 50

    # Retrieval
    top_k: int = 5

    # Answer cache
    cache_ttl: int = 3600   # seconds


# Module-level singleton — import this everywhere
settings = Settings()
