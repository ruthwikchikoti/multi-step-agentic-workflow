"""Typed data models used throughout the agent.

Raw LLM text is validated into these Pydantic shapes before anything else
touches it, and tool results and traces are serialised through them too, so
nothing downstream has to deal with free-form dicts.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional, Union

from pydantic import BaseModel, Field

# The sentinel "action" the model emits when it is done reasoning.
FINAL_ANSWER = "final_answer"


class AgentAction(BaseModel):
    """One decision emitted by the LLM in the ReAct loop.

    The model must return exactly this shape as a single JSON object per turn::

        {"thought": "...", "action": "calculator", "action_input": {...}}

    ``action_input`` is intentionally permissive (str | dict) because different
    tools accept different shapes; each tool validates its own input.
    """

    thought: str = Field(default="", description="The model's reasoning for this step.")
    action: str = Field(..., description="A tool name, or 'final_answer'.")
    action_input: Union[str, dict[str, Any]] = Field(
        default_factory=dict, description="Argument(s) for the chosen action."
    )

    def is_final(self) -> bool:
        return self.action.strip().lower() == FINAL_ANSWER


class ToolResult(BaseModel):
    """What a tool returns instead of raising.

    Errors come back as values rather than exceptions, so the agent can read a
    failed observation and recover (retry with corrected input, pick another
    tool).
    """

    ok: bool
    value: Any = None
    error: Optional[str] = None
    # Source identifiers (doc ids, dataset keys) used for grounding checks.
    sources: list[str] = Field(default_factory=list)

    @classmethod
    def success(cls, value: Any, sources: Optional[list[str]] = None) -> "ToolResult":
        return cls(ok=True, value=value, sources=sources or [])

    @classmethod
    def failure(cls, error: str) -> "ToolResult":
        return cls(ok=False, error=error)

    def as_observation(self) -> str:
        """Render this result as the text fed back into the loop as an observation."""
        if self.ok:
            src = f"  [sources: {', '.join(self.sources)}]" if self.sources else ""
            return f"{self.value}{src}"
        return f"ERROR: {self.error}"


class Severity(str, Enum):
    none = "none"
    minor = "minor"
    major = "major"


class Verdict(BaseModel):
    """Output of the verifier's critic LLM call."""

    passed: bool = Field(..., description="True if the answer is correct & grounded.")
    severity: Severity = Severity.none
    arithmetic_ok: bool = True
    logic_ok: bool = True
    grounding_ok: bool = True
    issues: list[str] = Field(default_factory=list)
    guidance: str = Field(
        default="",
        description="Concrete instruction for the agent on how to fix the answer.",
    )


class TraceEvent(BaseModel):
    """A single structured entry in the run trace (the audit log)."""

    seq: int
    kind: str  # step | observation | final | verdict | correction | error | info
    data: dict[str, Any] = Field(default_factory=dict)


class RunResult(BaseModel):
    """The full outcome of answering one question."""

    question: str
    answer: str
    attempts: int
    verified: bool
    verdict: Optional[Verdict] = None
    trace: list[TraceEvent] = Field(default_factory=list)
