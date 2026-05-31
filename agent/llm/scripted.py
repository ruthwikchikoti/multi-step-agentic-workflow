"""A deterministic, scripted :class:`LLMClient` for tests and demos.

It replays a fixed list of replies in order, ignoring the prompt. This lets us
exercise the *real* ReAct loop, tool registry and verifier-driven correction
flow without any network or model randomness — so the self-correction
before/after is reproducible for grading.
"""

from __future__ import annotations

from agent.llm.base import LLMClient, LLMError


class ScriptedLLM(LLMClient):
    def __init__(self, replies: list[str]):
        self._replies = list(replies)
        self._i = 0
        self.calls: list[tuple[str, list[dict[str, str]]]] = []

    def complete(self, system: str, messages: list[dict[str, str]]) -> str:
        self.calls.append((system, messages))
        if self._i >= len(self._replies):
            raise LLMError("ScriptedLLM ran out of scripted replies.")
        reply = self._replies[self._i]
        self._i += 1
        return reply
