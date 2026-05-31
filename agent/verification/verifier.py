"""A separate critic LLM call that audits the agent's answer.

It is kept apart from generation: it makes its own model call with an
adversarial prompt and returns a validated :class:`Verdict`. The agent decides
whether to re-run based on that verdict; the verifier itself has no side effects.
"""

from __future__ import annotations

import json

from agent.llm.base import LLMClient, LLMError
from agent.models import Verdict
from agent.react.parser import _candidate_payloads
from agent.react.prompts import build_verifier_messages


class Verifier:
    def __init__(self, llm: LLMClient):
        self._llm = llm

    def verify(self, question: str, trace_text: str, answer: str) -> Verdict:
        """Audit an answer. On any backend/parse failure, fail OPEN (passed=True).

        Rationale: the verifier is a safety net, not a gate. If the critic call
        itself breaks, we must not block a possibly-correct answer — instead we
        record that verification was inconclusive.
        """
        system, messages = build_verifier_messages(question, trace_text, answer)
        try:
            raw = self._llm.complete(system, messages)
        except LLMError as exc:
            return Verdict(
                passed=True,
                issues=[f"verifier_unavailable: {exc}"],
                guidance="",
            )

        for candidate in _candidate_payloads(raw):
            try:
                obj = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                try:
                    return Verdict.model_validate(obj)
                except Exception:  # noqa: BLE001 — try the next candidate
                    continue

        # Could not parse a verdict — fail open but flag it.
        return Verdict(
            passed=True,
            issues=["verifier_output_unparseable"],
            guidance="",
        )
