"""Application configuration.

Settings are read from the environment or a local ``.env`` file using the
``AGENT_`` prefix, with sensible defaults so the project runs out of the box.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated runtime configuration.

    A single instance is passed to the agent, the LLM client and the verifier
    so behaviour is reproducible and there are no hidden globals.
    """

    model_config = SettingsConfigDict(
        env_prefix="AGENT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM / Ollama -----------------------------------------------------
    model: str = "qwen2.5:7b-instruct"
    ollama_host: str = "http://localhost:11434"
    temperature: float = 0.1
    # Generous timeout: CPU inference of a 7B model can be slow.
    request_timeout_s: float = 600.0

    # --- ReAct loop bounds (keep the loop from running away) --------------
    max_iterations: int = 8
    max_corrections: int = 2
    parse_retries: int = 2

    # Observations are truncated before being fed back into the prompt to
    # keep the context window healthy on a small local model.
    max_observation_chars: int = 1200

    # --- Tracing ----------------------------------------------------------
    trace_dir: str = "traces"


def get_settings(**overrides: object) -> Settings:
    """Build a :class:`Settings`, allowing explicit overrides (used in tests)."""
    return Settings(**overrides)  # type: ignore[arg-type]
