"""The LLM client interface the rest of the agent talks to.

The agent and verifier depend only on this small interface, never on a concrete
SDK, so swapping Ollama for another backend later is just a new subclass with
no change to the reasoning loop.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class LLMError(RuntimeError):
    """Raised when the underlying model backend fails (network, model missing…)."""


class LLMClient(ABC):
    """Minimal chat-completion contract."""

    @abstractmethod
    def complete(self, system: str, messages: list[dict[str, str]]) -> str:
        """Return the assistant's text reply.

        Args:
            system: The system prompt.
            messages: Chat turns as ``[{"role": "user"|"assistant", "content": ...}]``.
        """
        raise NotImplementedError
