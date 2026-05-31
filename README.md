# Multi-Step Agentic Workflow with Tool Use & Self-Correction

A ReAct-style agent that answers multi-step analytical questions in a defense
domain (themed to **Zen Technologies** — training simulators & anti-drone
systems). It reasons step by step, decides which of **three tools** to call at
each step (no hardcoded sequence), recovers from tool errors, and runs a
**separate self-correction LLM call** that audits arithmetic, logic and source
grounding — re-running steps when the audit fails.

**Model:** `qwen2.5:7b-instruct` via local **Ollama** (offline, no API key).

---

## Quick start

```bash
# 1. Model (one-time ~4.7 GB)
ollama pull qwen2.5:7b-instruct

# 2. Dependencies
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt

# 3. Deterministic checks (no model needed) — 33 unit tests
./venv/bin/python -m pytest

# 4. Deterministic self-correction before/after demo (no model needed)
./venv/bin/python examples/self_correction_demo.py

# 5. Live end-to-end: the 3 graded queries against Ollama
./venv/bin/python examples/run_queries.py

# Or ask one question:
./venv/bin/python cli.py "How many seconds do operators have if a drone closes at 30 m/s and ads_mk1 detects it at its rated range?"
```

Trace logs (JSONL, one event per line) are written to `traces/`.

---

## The three tools

| Tool | Kind | Purpose |
|------|------|---------|
| `calculator` | safe AST evaluator | All arithmetic. **No `eval`** — only whitelisted operators/`math` functions, so arbitrary code can never run. Division-by-zero and bad input return clean errors. |
| `knowledge_lookup` | pure-python TF-IDF retrieval | Qualitative facts/policy from curated local docs (`data/knowledge/*.md`). Returns passages **with source ids** for grounding. |
| `systems_db` *(third tool)* | structured JSON spec lookup | Numeric defense-system specs **with units** (detection range, neutralization time, simulator channels) from `data/systems.json`. Unknown keys return the valid options so the agent can self-correct. |

`knowledge_lookup` (unstructured prose) and `systems_db` (structured numbers)
are deliberately split — it forces genuine multi-tool routing: *look up a spec →
compute on it → cross-check against doctrine.*

---

## How it works

```
question ──► ReAct loop ──► final answer ──► Verifier (separate LLM call)
              ▲  │                                   │
   guidance   │  ▼ think → act → observe             │ passed? ── yes ──► return
   (re-run) ◄─┴──────────────────────────────────────┘  no  (bounded by max_corrections)
```

- **Structured output contract.** Each turn the model returns exactly one JSON
  object `{"thought": ..., "action": ..., "action_input": ...}`. A *defensive
  parser* (`agent/react/parser.py`) strips ```` ```json ```` fences and extracts
  the first balanced `{...}` (respecting braces inside strings). Malformed
  output triggers a bounded corrective re-prompt instead of a crash — essential
  for a 7B local model.
- **Model-driven tool choice.** Tools self-describe via a `Tool` ABC; a
  `ToolRegistry` injects the catalogue into the system prompt. The loop never
  hardcodes an order, and adding a tool needs zero loop changes.
- **Graceful errors.** Tools return a `ToolResult` instead of raising; errors
  become observations the agent reads and
  recovers from (e.g. an unknown `systems_db` key → retry with a valid one).
- **Self-correction (the required separate call).** After a final answer, a
  distinct **adversarial verifier** LLM call (`agent/verification/verifier.py`)
  re-derives every number, checks logical consistency, and checks that each
  claim is grounded in a tool observation/source id. It returns a validated
  `Verdict`; on failure the orchestrator injects the critic's guidance and
  re-runs the loop (bounded by `max_corrections`). The verifier *fails open* —
  if its own call breaks it never blocks a possibly-correct answer.

---

## The three test queries (increasing complexity)

1. **Simple (1–2 tools):** detection range of `ads_mk1` in metres → `systems_db`
   (3 km) → `calculator` (×1000) = **3000 m**.
2. **Medium (2–3 tools):** drone at 30 m/s, time to perimeter at rated range →
   `systems_db` + `calculator` → 3000 m ÷ 30 m/s = **100 s**.
3. **Complex (3+ tools):** reaction time, then compare against the
   doctrine-recommended **90 s** minimum and judge whether a faster system is
   needed → `systems_db` + `calculator` + `knowledge_lookup` + comparison.
   (100 s ≥ 90 s → **adequate**.)

See `LIVE_RUN.md` for the captured live traces and the self-correction
before/after.

---

## Design notes

- The agent talks to an `LLMClient` interface, not a concrete SDK, so the
  Ollama backend is one subclass and can be swapped without touching the loop.
  `ScriptedLLM` is the same interface, used as a test double.
- Tools are self-describing and registered in a `ToolRegistry`; the loop reads
  the catalogue from the registry, so adding a tool needs no changes to the loop.
- Tools return a `ToolResult` instead of raising, so a failure is just an
  observation the agent can react to.
- All model output is validated through Pydantic models (`AgentAction`,
  `Verdict`, `TraceEvent`) before anything downstream uses it.
- `TraceLogger` writes both a readable console view and a JSONL log.
- The loop has hard caps on iterations, parse-retries and corrections so it
  can't run away on a flaky local model.
- Configuration comes from the environment / `.env` with sensible defaults.

```
agent/
  config.py  models.py  factory.py        # config, typed models, wiring
  llm/       base.py ollama_client.py scripted.py
  tools/     base.py registry.py calculator.py knowledge_lookup.py systems_db.py
  react/     prompts.py parser.py agent.py
  verification/ verifier.py
  tracing/   trace.py
data/        systems.json  knowledge/*.md
examples/    run_queries.py  self_correction_demo.py
tests/       33 deterministic tests
cli.py
```

`LIVE_RUN.md` holds the captured query traces and the self-correction
before/after example.
