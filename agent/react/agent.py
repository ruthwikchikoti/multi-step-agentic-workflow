"""The think -> act -> observe loop, with a bounded retry on verification.

The control flow is plain Python; only the decisions (which tool, what input,
when to finish) come from the model. Each pass:

  1. asks the model for the next action (re-prompting a few times on bad JSON),
  2. runs tool calls through the registry (errors become observations),
  3. stops on `final_answer` or when `max_iterations` is hit,
  4. runs the verifier and, if it fails, re-opens the loop with its guidance
     (bounded by `max_corrections`).
"""

from __future__ import annotations

from agent.config import Settings
from agent.llm.base import LLMClient, LLMError
from agent.models import RunResult
from agent.react.parser import ParseError, parse_action
from agent.react.prompts import (
    build_react_system_prompt,
    correction_feedback,
)
from agent.tools.registry import ToolRegistry
from agent.tracing.trace import TraceLogger
from agent.verification.verifier import Verifier


class ReActAgent:
    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        settings: Settings,
        verifier: Verifier | None = None,
    ):
        self._llm = llm
        self._registry = registry
        self._settings = settings
        self._verifier = verifier or Verifier(llm)
        self._system = build_react_system_prompt(registry)

    # -- public API -------------------------------------------------------
    def run(self, question: str, trace: TraceLogger) -> RunResult:
        trace.question(question)
        # The chat transcript fed to the model; grows as the loop proceeds.
        messages: list[dict[str, str]] = [{"role": "user", "content": question}]

        answer = ""
        attempts = 0
        verdict = None

        for attempt in range(1, self._settings.max_corrections + 2):
            attempts = attempt
            answer = self._reason_until_answer(messages, trace)
            trace.final(attempt, answer)

            verdict = self._verifier.verify(
                question=question,
                trace_text=self._trace_digest(trace),
                answer=answer,
            )
            trace.verdict(verdict)

            if verdict.passed:
                break
            if attempt >= self._settings.max_corrections + 1:
                trace.info("Correction budget exhausted; returning last answer.")
                break

            # Failed verification: re-open the loop with the critic's guidance.
            feedback = correction_feedback(verdict)
            trace.correction(attempt + 1, verdict.guidance or "see issues")
            messages.append({"role": "assistant", "content": answer})
            messages.append({"role": "user", "content": feedback})

        return RunResult(
            question=question,
            answer=answer,
            attempts=attempts,
            verified=bool(verdict and verdict.passed),
            verdict=verdict,
            trace=trace.events,
        )

    # -- inner loop -------------------------------------------------------
    def _reason_until_answer(self, messages: list[dict[str, str]], trace: TraceLogger) -> str:
        """Run think→act→observe until a final answer or the iteration cap."""
        for iteration in range(1, self._settings.max_iterations + 1):
            action = self._next_action(messages, trace)
            if action is None:
                return "I could not produce a well-formed reasoning step."

            trace.step(iteration, action.thought, action.action, action.action_input)
            # Echo the model's own turn back so it has continuity.
            messages.append(
                {"role": "assistant",
                 "content": _compact_action_json(action)}
            )

            if action.is_final():
                return _final_text(action.action_input)

            if not self._registry.has(action.action):
                obs = (
                    f"ERROR: unknown action {action.action!r}. "
                    f"Valid actions: {', '.join(self._registry.names())}, final_answer."
                )
                trace.observation(False, obs)
                messages.append({"role": "user", "content": f"Observation: {obs}"})
                continue

            result = self._registry.invoke(action.action, action.action_input)
            obs = result.as_observation()[: self._settings.max_observation_chars]
            trace.observation(result.ok, obs)
            messages.append({"role": "user", "content": f"Observation: {obs}"})

        # Ran out of iterations — ask explicitly for a final answer.
        trace.info("Max iterations reached; forcing a final answer.")
        messages.append(
            {"role": "user",
             "content": "You have reached the step limit. Give your best "
                        "final_answer now as a single JSON object."}
        )
        action = self._next_action(messages, trace)
        if action and action.is_final():
            return _final_text(action.action_input)
        return "I ran out of reasoning steps before reaching a confident answer."

    def _next_action(self, messages: list[dict[str, str]], trace: TraceLogger):
        """Get one parsed action, re-prompting a bounded number of times."""
        for _retry in range(self._settings.parse_retries + 1):
            try:
                raw = self._llm.complete(self._system, messages)
            except LLMError as exc:
                trace.error(str(exc))
                return None
            try:
                return parse_action(raw)
            except ParseError as exc:
                trace.parse_failure(raw, str(exc))
                messages.append(
                    {"role": "user",
                     "content": "Your last message was not a single valid JSON "
                                "object with keys thought/action/action_input. "
                                "Reply with ONLY that JSON object."}
                )
        return None

    @staticmethod
    def _trace_digest(trace: TraceLogger) -> str:
        """Compact text rendering of the trace for the verifier prompt."""
        lines = []
        for ev in trace.events:
            if ev.kind == "step":
                lines.append(
                    f"[{ev.seq}] THOUGHT: {ev.data.get('thought')} | "
                    f"ACTION: {ev.data.get('action')} "
                    f"INPUT: {ev.data.get('action_input')}"
                )
            elif ev.kind == "observation":
                lines.append(f"[{ev.seq}] OBSERVATION: {ev.data.get('text')}")
        return "\n".join(lines)


def _compact_action_json(action) -> str:
    return action.model_dump_json()


def _final_text(action_input) -> str:
    if isinstance(action_input, str):
        return action_input.strip()
    if isinstance(action_input, dict):
        # Common shapes: {"answer": "..."} or {"text": "..."}.
        for key in ("answer", "text", "result", "final_answer"):
            if key in action_input:
                return str(action_input[key]).strip()
        return str(action_input)
    return str(action_input)
