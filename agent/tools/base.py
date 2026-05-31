"""Base class every agent tool implements.

Tools are self-describing (``name`` + ``description`` + ``input_schema``) so the
registry can advertise them to the model dynamically; the loop never hard-codes
a tool name.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from agent.models import ToolResult


class Tool(ABC):
    """Abstract base for a single agent tool."""

    #: Stable identifier the model uses in ``action``.
    name: str
    #: One-line human/LLM-facing description, injected into the system prompt.
    description: str
    #: Short note describing the expected ``action_input`` shape.
    input_schema: str

    @abstractmethod
    def run(self, action_input: Any) -> ToolResult:
        """Execute the tool. Must NEVER raise — return ``ToolResult.failure`` instead."""
        raise NotImplementedError

    # -- shared helpers ----------------------------------------------------
    @staticmethod
    def _coerce_text(action_input: Any, *keys: str) -> str | None:
        """Pull a string argument from either a bare string or a dict.

        Small local models are inconsistent about whether they send
        ``"expr"`` or just the raw string, so we accept both shapes.
        """
        if isinstance(action_input, str):
            return action_input
        if isinstance(action_input, dict):
            for key in keys:
                if key in action_input and action_input[key] is not None:
                    return str(action_input[key])
            # Fall back to the sole value if there is exactly one.
            if len(action_input) == 1:
                return str(next(iter(action_input.values())))
        return None
