"""Environment settings for Beans.

Secrets and environment-specific values enter through environment variables
(or a local .env file), never through code (Ch. 3, Ch. 14).

The .env file is resolved by ABSOLUTE path (the repository root), not relative
to the process working directory: pydantic-settings does not search parent
folders, and every Part III command runs from inside api/ (Ch. 15 §15.12).
"""
from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# api/src/config.py -> parents[0]=src, [1]=api, [2]=repository root
ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_PATH,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Model provider ---
    anthropic_api_key: str | None = None

    # Model IDs for the routing cascade (Ch. 7 §7.4). These are snapshot knowledge:
    # override via env (BEANS_MODEL_SMALL / _MID / _FRONTIER) as the market shifts,
    # and confirm them against the provider's available-model listing.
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

    # Per-run budgets enforced in code (Ch. 2, Ch. 17 §17.5 Gate Three): total
    # tool executions and total estimated model spend for one /chat request.
    beans_max_tool_calls_per_run: int = 8
    beans_max_cost_usd_per_run: float = 0.25

    # Staff approval path (Ch. 16 §16.7). A shared secret is a TEACHING stand-in
    # for verified staff identity: it stops a customer from approving a refund by
    # constructing JSON, and nothing more. Production uses real authentication.
    beans_staff_token: str | None = None
    beans_staff_name: str = "staff"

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
