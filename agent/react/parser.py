"""Defensive parsing of the model's structured output.

Small local models rarely return *only* clean JSON: they wrap it in ```json
fences, prepend prose, or trail commentary. This module extracts the first
balanced JSON object and validates it into an :class:`AgentAction`. Anything it
cannot recover from raises :class:`ParseError`, which the agent loop turns into
a corrective re-prompt (bounded retries) rather than a crash.
"""

from __future__ import annotations

import json
import re

from agent.models import AgentAction

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


class ParseError(ValueError):
    """Raised when no valid :class:`AgentAction` can be extracted."""


def _extract_balanced_object(text: str) -> str | None:
    """Return the first balanced ``{...}`` substring, respecting strings/escapes."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
    return None


def _candidate_payloads(raw: str) -> list[str]:
    """Yield candidate JSON strings, most-likely first."""
    candidates: list[str] = []
    # 1) Anything inside a fenced code block.
    for m in _FENCE_RE.finditer(raw):
        candidates.append(m.group(1).strip())
    # 2) The first balanced object anywhere in the text.
    balanced = _extract_balanced_object(raw)
    if balanced:
        candidates.append(balanced)
    # 3) The raw text itself as a last resort.
    candidates.append(raw.strip())
    # De-dupe while preserving order.
    seen: set[str] = set()
    out = []
    for c in candidates:
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def parse_action(raw: str) -> AgentAction:
    """Parse the model's reply into a validated :class:`AgentAction`."""
    last_err: Exception | None = None
    for candidate in _candidate_payloads(raw):
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_err = exc
            continue
        if not isinstance(obj, dict):
            last_err = ValueError("Top-level JSON is not an object.")
            continue
        try:
            return AgentAction.model_validate(obj)
        except Exception as exc:  # noqa: BLE001 — pydantic validation error
            last_err = exc
            continue
    raise ParseError(
        f"Could not extract a valid action JSON. Last error: {last_err}"
    )
