#!/usr/bin/env python3
"""Command-line entry point.

Usage:
    python cli.py "How many seconds do operators have if a drone closes at 30 m/s?"
    python cli.py            # falls back to a demo question
"""

from __future__ import annotations

import re
import sys

from agent.config import get_settings
from agent.factory import build_agent
from agent.tracing.trace import TraceLogger

_DEMO = "What is the detection range of the ads_mk1 anti-drone system, in meters?"


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "query"


def main(argv: list[str]) -> int:
    question = " ".join(argv[1:]).strip() or _DEMO
    settings = get_settings()
    run_id = _slugify(question)
    trace = TraceLogger(run_id=run_id, trace_dir=settings.trace_dir)

    agent = build_agent(settings=settings)
    result = agent.run(question, trace)

    print()
    print("=" * 70)
    print(f"FINAL ANSWER : {result.answer}")
    print(f"VERIFIED     : {result.verified}  (attempts: {result.attempts})")
    print(f"TRACE LOG    : {trace.path}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
