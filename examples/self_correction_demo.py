#!/usr/bin/env python3
"""Deterministic demonstration of the self-correction loop (before/after).

This drives the REAL agent loop, tool registry and correction control-flow with
a *scripted* model so the before/after is 100% reproducible and doesn't depend
on the live model happening to make a mistake. The live runs in
``run_queries.py`` may additionally surface organic corrections.

Scenario (a classic unit trap):
  Q: drone at 30 m/s, detected at ads_mk1 rated range -> reaction time in seconds.
  Attempt 1 (WRONG): the model divides 3 km by 30 without converting -> 0.1 s.
  Verifier:          catches the km->m unit error.
  Attempt 2 (FIXED): converts 3 km -> 3000 m, then 3000 / 30 = 100 s.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.config import get_settings
from agent.factory import build_registry
from agent.llm.scripted import ScriptedLLM
from agent.react.agent import ReActAgent
from agent.verification.verifier import Verifier
from agent.tracing.trace import TraceLogger

QUESTION = (
    "A hostile drone closes at 30 m/s and is detected at the ads_mk1 system's "
    "rated detection range. How many seconds do operators have before it "
    "reaches the perimeter?"
)

# --- Scripted agent turns -----------------------------------------------------
# Attempt 1: fetch the range, then make the unit mistake (km not converted).
A1_LOOKUP = (
    '{"thought": "I need the rated detection range of ads_mk1.", '
    '"action": "systems_db", '
    '"action_input": {"system": "ads_mk1", "field": "detection_range"}}'
)
A1_BAD_CALC = (
    '{"thought": "Time = distance / speed = 3 / 30.", '
    '"action": "calculator", "action_input": {"expression": "3 / 30"}}'
)
A1_BAD_FINAL = (
    '{"thought": "So operators have 0.1 seconds.", "action": "final_answer", '
    '"action_input": "Operators have about 0.1 seconds before the drone '
    'reaches the perimeter."}'
)

# Attempt 2 (after correction): convert km->m, then divide.
A2_CONVERT = (
    '{"thought": "The range is 3 km = 3000 m; I must use metres with m/s.", '
    '"action": "calculator", "action_input": {"expression": "3 * 1000"}}'
)
A2_GOOD_CALC = (
    '{"thought": "Time = 3000 m / 30 m/s.", "action": "calculator", '
    '"action_input": {"expression": "3000 / 30"}}'
)
A2_GOOD_FINAL = (
    '{"thought": "100 seconds, units now consistent.", "action": "final_answer", '
    '"action_input": "Operators have 100 seconds: detection range 3 km = 3000 m '
    '(systems.json#ads_mk1.detection_range), divided by 30 m/s = 100 s."}'
)

# --- Scripted verifier verdicts ----------------------------------------------
VERDICT_FAIL = (
    '{"passed": false, "severity": "major", "arithmetic_ok": false, '
    '"logic_ok": true, "grounding_ok": true, '
    '"issues": ["Unit error: detection range is 3 km = 3000 m but the agent '
    'divided 3 by 30, giving 0.1 s instead of 100 s."], '
    '"guidance": "Convert the 3 km detection range to 3000 m before dividing by '
    'the 30 m/s closing speed."}'
)
VERDICT_PASS = (
    '{"passed": true, "severity": "none", "arithmetic_ok": true, '
    '"logic_ok": true, "grounding_ok": true, "issues": [], "guidance": ""}'
)


def main() -> int:
    settings = get_settings()
    # Interleave order matches how the orchestrator calls the LLM:
    #   agent turns for attempt 1 ... -> verifier (FAIL)
    #   agent turns for attempt 2 ... -> verifier (PASS)
    script = [
        A1_LOOKUP, A1_BAD_CALC, A1_BAD_FINAL,   # attempt 1 reasoning
        VERDICT_FAIL,                            # verifier rejects
        A2_CONVERT, A2_GOOD_CALC, A2_GOOD_FINAL, # attempt 2 reasoning
        VERDICT_PASS,                            # verifier accepts
    ]
    llm = ScriptedLLM(script)
    registry = build_registry()
    agent = ReActAgent(llm, registry, settings, verifier=Verifier(llm))

    trace = TraceLogger(run_id="demo-self-correction", trace_dir=settings.trace_dir)
    result = agent.run(QUESTION, trace)

    print("\n" + "=" * 70)
    print(f"FINAL ANSWER : {result.answer}")
    print(f"VERIFIED     : {result.verified}  (attempts: {result.attempts})")
    print(f"TRACE LOG    : {trace.path}")
    print("=" * 70)
    assert "100 seconds" in result.answer, "demo should end on the corrected answer"
    assert result.attempts == 2, "demo should take exactly one correction"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
