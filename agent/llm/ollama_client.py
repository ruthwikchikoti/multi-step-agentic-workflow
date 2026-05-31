"""An :class:`LLMClient` backed by a local Ollama server."""

from __future__ import annotations

import ollama

from agent.config import Settings
from agent.llm.base import LLMClient, LLMError


class OllamaClient(LLMClient):
    """Wraps the ``ollama`` Python SDK.

    Sampling is pinned to a low temperature for reproducible reasoning. We
    deliberately do *not* use Ollama's strict ``format="json"`` mode here:
    the prompt asks for a single JSON object and we want our own parser to
    handle recovery from imperfect output, which is the common failure mode on
    a 7B local model.
    """

    def __init__(self, settings: Settings):
        self._settings = settings
        self._client = ollama.Client(
            host=settings.ollama_host,
            timeout=settings.request_timeout_s,
        )

    def complete(self, system: str, messages: list[dict[str, str]]) -> str:
        chat_messages = [{"role": "system", "content": system}, *messages]
        try:
            resp = self._client.chat(
                model=self._settings.model,
                messages=chat_messages,
                options={
                    "temperature": self._settings.temperature,
                    # Deterministic seed aids reproducibility across runs.
                    "seed": 7,
                },
            )
        except Exception as exc:  # noqa: BLE001 — normalise every backend error
            raise LLMError(
                f"Ollama request failed (model={self._settings.model!r}, "
                f"host={self._settings.ollama_host!r}): {exc}"
            ) from exc

        content = resp.get("message", {}).get("content", "")
        if not content:
            raise LLMError("Ollama returned an empty completion.")
        return content
