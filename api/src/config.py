"""Environment settings for Beans.

Secrets and environment-specific values enter through environment variables
(or a local .env file), never through code (Ch. 3, Ch. 14).
"""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Model provider ---
    anthropic_api_key: str | None = None

    # Model IDs for the routing cascade (Ch. 7 §7.4). These are snapshot knowledge:
    # override via env (BEANS_MODEL_SMALL / _MID / _FRONTIER) as the market shifts.
    beans_model_small: str = "claude-haiku-4-5-20251001"
    beans_model_mid: str = "claude-sonnet-5"
    beans_model_frontier: str = "claude-opus-5"

    # --- Data layer ---
    database_url: str = "postgresql://beans:devpassword@localhost:5432/beans"
    redis_url: str = "redis://localhost:6379"

    # --- Observability ---
    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None

    # --- Embeddings (optional; see rag/embed.py) ---
    openai_api_key: str | None = None

    # --- Operations ---
    # Kill switch (Ch. 14 §14.5): comma-separated tool names disabled globally.
    beans_disabled_tools: str = ""

    @property
    def sqlalchemy_url(self) -> str:
        """SQLAlchemy needs the psycopg3 driver spelled out; other consumers
        (alembic offline, langgraph's PostgresSaver) take the plain URL."""
        if self.database_url.startswith("postgresql://"):
            return self.database_url.replace("postgresql://", "postgresql+psycopg://", 1)
        return self.database_url

    def model_for_tier(self, tier: str) -> str:
        return {
            "small": self.beans_model_small,
            "mid": self.beans_model_mid,
            "frontier": self.beans_model_frontier,
        }[tier]

    def disabled_tools(self) -> set[str]:
        return {t.strip() for t in self.beans_disabled_tools.split(",") if t.strip()}


settings = Settings()
