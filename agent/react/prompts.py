"""Prompt construction for the agent and the verifier.

Prompts live here rather than inline in the loop so the reasoning contract is
easy to read, tune and test on its own.
"""

from __future__ import annotations

from agent.models import Verdict
from agent.tools.registry import ToolRegistry

# --- ReAct system prompt ------------------------------------------------------

_REACT_TEMPLATE = """You are a careful analytical assistant for a defense \
domain (Zen Technologies: training simulators and anti-drone systems). You \
answer questions by reasoning step by step and using TOOLS — you must not \
guess numbers or facts.

You have these tools:
{tool_catalogue}

Operating rules:
1. Respond with EXACTLY ONE JSON object and nothing else — no prose outside it,
   no markdown fences.
2. The JSON object has exactly these keys:
   {{"thought": "<your reasoning>", "action": "<tool name or final_answer>",
     "action_input": <object or string>}}
3. Choose the single best next action each turn. Do NOT plan the whole sequence
   up front and do NOT call a tool you don't need.
4. Always use the `calculator` tool for arithmetic — never compute in your head.
5. Use `systems_db` for numeric equipment specs and `knowledge_lookup` for
   prose/policy (e.g. recommended reaction windows).
6. If a tool returns an ERROR, read it and try a corrected action.
7. When you have enough information, use action "final_answer" and put the full
   answer (with units and a one-line justification) in action_input as a string.

Example turn (tool call):
{{"thought": "I need the detection range spec first.", "action": "systems_db", \
"action_input": {{"system": "ads_mk1", "field": "detection_range"}}}}

Example turn (finishing):
{{"thought": "I have the value and converted it.", "action": "final_answer", \
"action_input": "The detection range is 3000 m (3 km from systems.json, x1000)."}}
"""


def build_react_system_prompt(registry: ToolRegistry) -> str:
    return _REACT_TEMPLATE.format(tool_catalogue=registry.describe())


# --- Verifier prompt ---------------------------------------------------------

_VERIFIER_SYSTEM = """You are a verifier auditing another agent's FINAL ANSWER. \
You are given the user's QUESTION, the full TRACE of tool calls and \
observations, and the agent's FINAL ANSWER.

Check exactly three things, using only the trace:
- ARITHMETIC: re-derive every number from the tool observations. A number is
  wrong only if it does not match your re-derivation, or the units don't match
  what the question asked for (e.g. answer in km when metres were requested).
- LOGIC: does the final conclusion follow from those numbers and facts?
- GROUNDING: is every numeric/factual claim backed by a tool observation in the
  trace? Flag only claims that are invented or contradicted by the trace.

Be precise, not picky. PASS the answer when it correctly answers the question
with correct, grounded numbers in the requested units. Do NOT fail an answer
for style, wording, taking an extra (but correct) step, or for including a
conversion that turned out to be unnecessary. Only fail on a real error in one
of the three checks above.

Respond with EXACTLY ONE JSON object and nothing else:
{"passed": <true|false>, "severity": "none|minor|major",
 "arithmetic_ok": <bool>, "logic_ok": <bool>, "grounding_ok": <bool>,
 "issues": ["..."], "guidance": "<one concrete instruction to fix it, or ''>"}

If all three checks pass, set "passed": true, "severity": "none" and leave
"issues" empty. Otherwise set "passed": false and tell the agent in "guidance"
exactly what to recompute or re-look-up."""


def build_verifier_messages(
    question: str, trace_text: str, answer: str
) -> tuple[str, list[dict[str, str]]]:
    user = (
        f"QUESTION:\n{question}\n\n"
        f"TRACE:\n{trace_text}\n\n"
        f"FINAL ANSWER:\n{answer}\n\n"
        "Audit the answer now and return the JSON verdict."
    )
    return _VERIFIER_SYSTEM, [{"role": "user", "content": user}]


def correction_feedback(verdict: Verdict) -> str:
    """Turn a failed verdict into a user-turn instruction that re-opens the loop."""
    issues = "; ".join(verdict.issues) if verdict.issues else "see guidance"
    return (
        "A verifier reviewed your previous answer and found problems:\n"
        f"- issues: {issues}\n"
        f"- guidance: {verdict.guidance}\n"
        "Re-examine using the tools as needed and produce a corrected answer. "
        "Start again from the next best action (one JSON object)."
    )
