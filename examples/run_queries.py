#!/usr/bin/env python3
"""Run the three graded queries (simple / medium / complex) against live Ollama.

Each run prints a rich trace to the console and writes a JSONL trace log under
``traces/``. Requires a running Ollama with the configured model pulled.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.config import get_settings
from agent.factory import build_agent
from agent.tracing.trace import TraceLogger

QUERIES = [
    (
        "q1-simple",
        # 1-2 tools: systems_db -> calculator
        "What is the detection range of the ads_mk1 anti-drone system, "
        "expressed in metres?",
    ),
    (
        "q2-medium",
        # 2-3 tools: systems_db -> calculator
        "A hostile drone closes at 30 m/s. Using the ads_mk1 system's rated "
        "detection range, how many seconds do operators have before the drone "
        "reaches the perimeter?",
    ),
    (
        "q3-complex",
        # 3+ tools: systems_db + calculator + knowledge_lookup + comparison
        "A hostile drone flies at 30 m/s and is detected at the ads_mk1 rated "
        "detection range. Compute the operator reaction time in seconds, then "
        "check it against the doctrine-recommended minimum reaction window, and "
        "state whether a faster-detection system is needed.",
    ),
]


def main() -> int:
    settings = get_settings()
    agent = build_agent(settings=settings)

    for run_id, question in QUERIES:
        trace = TraceLogger(run_id=run_id, trace_dir=settings.trace_dir)
        result = agent.run(question, trace)
        print("\n" + "=" * 70)
        print(f"[{run_id}] VERIFIED={result.verified} attempts={result.attempts}")
        print(f"ANSWER: {result.answer}")
        print(f"TRACE : {trace.path}")
        print("=" * 70 + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
