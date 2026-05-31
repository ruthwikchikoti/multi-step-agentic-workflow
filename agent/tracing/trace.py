"""Structured trace logging.

Every meaningful event in a run — thoughts, actions, observations, the verifier
verdict, corrections — is recorded as a :class:`TraceEvent`. The logger both
pretty-prints to the console with ``rich`` and appends machine-readable JSONL
for the audit trail.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel

from agent.models import TraceEvent, Verdict


class TraceLogger:
    def __init__(self, run_id: str, trace_dir: str | Path, console: Console | None = None):
        self._console = console or Console()
        self._events: list[TraceEvent] = []
        self._seq = 0
        self._dir = Path(trace_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / f"{run_id}.jsonl"
        # Truncate any previous file for this run id.
        self._path.write_text("")

    @property
    def events(self) -> list[TraceEvent]:
        return self._events

    @property
    def path(self) -> Path:
        return self._path

    def _emit(self, kind: str, data: dict[str, Any]) -> None:
        self._seq += 1
        event = TraceEvent(seq=self._seq, kind=kind, data=data)
        self._events.append(event)
        with self._path.open("a") as fh:
            fh.write(event.model_dump_json() + "\n")

    # -- typed event helpers ----------------------------------------------
    def info(self, message: str) -> None:
        self._emit("info", {"message": message})
        self._console.print(f"[dim]· {message}[/dim]")

    def question(self, q: str) -> None:
        self._emit("question", {"question": q})
        self._console.print(Panel(q, title="QUESTION", border_style="cyan"))

    def step(self, iteration: int, thought: str, action: str, action_input: Any) -> None:
        self._emit(
            "step",
            {"iteration": iteration, "thought": thought, "action": action,
             "action_input": action_input},
        )
        self._console.print(
            f"[bold]Step {iteration}[/bold]  "
            f"[yellow]thought[/yellow]: {thought}\n"
            f"          [magenta]action[/magenta]: {action}  "
            f"[magenta]input[/magenta]: {action_input}"
        )

    def observation(self, ok: bool, text: str) -> None:
        self._emit("observation", {"ok": ok, "text": text})
        colour = "green" if ok else "red"
        self._console.print(f"          [{colour}]observation[/{colour}]: {text}")

    def parse_failure(self, raw: str, error: str) -> None:
        self._emit("parse_failure", {"raw": raw, "error": error})
        self._console.print(f"          [red]parse error[/red]: {error}")

    def final(self, attempt: int, answer: str) -> None:
        self._emit("final", {"attempt": attempt, "answer": answer})
        self._console.print(Panel(answer, title=f"ANSWER (attempt {attempt})",
                                   border_style="green"))

    def verdict(self, verdict: Verdict) -> None:
        self._emit("verdict", verdict.model_dump(mode="json"))
        style = "green" if verdict.passed else "red"
        body = (
            f"passed={verdict.passed}  severity={verdict.severity.value}\n"
            f"arithmetic_ok={verdict.arithmetic_ok}  logic_ok={verdict.logic_ok}  "
            f"grounding_ok={verdict.grounding_ok}\n"
            f"issues: {verdict.issues}\nguidance: {verdict.guidance}"
        )
        self._console.print(Panel(body, title="VERIFIER VERDICT", border_style=style))

    def correction(self, attempt: int, guidance: str) -> None:
        self._emit("correction", {"attempt": attempt, "guidance": guidance})
        self._console.print(
            f"[bold red]↻ SELF-CORRECTION[/bold red] (re-running, attempt {attempt}): "
            f"{guidance}"
        )

    def error(self, message: str) -> None:
        self._emit("error", {"message": message})
        self._console.print(f"[bold red]ERROR[/bold red]: {message}")
