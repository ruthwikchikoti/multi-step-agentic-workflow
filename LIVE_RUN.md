# Live Run — Captured Traces

Captured from a real run against **`qwen2.5:7b-instruct`** on local Ollama
(CPU, no GPU). Reproduce with `python examples/run_queries.py` (live) and
`python examples/self_correction_demo.py` (the before/after below). Full
machine-readable logs are in `traces/*.jsonl` (one JSON event per line).

Each query shows the **tools the model chose on its own** (the loop does not
hardcode an order), the observations, the final answer, and the verifier's
verdict.

---

## Q1 — simple (1–2 tools)

**Question:** *What is the detection range of the ads_mk1 anti-drone system,
expressed in metres?*

```
STEP 1  systems_db   {"system": "ads_mk1", "field": "detection_range"}
        → ads_mk1.detection_range = 3 km   [src: systems.json#ads_mk1.detection_range]
STEP 2  calculator   {"expression": "3 * 1000"}
        → 3 * 1000 = 3000
STEP 3  final_answer
        → "The detection range of the ads_mk1 anti-drone system is 3000 m (3 km converted)."

VERIFIER: passed=True  arithmetic_ok=True  grounding_ok=True   (1 attempt)
```

Tools used: `systems_db`, `calculator`.

---

## Q2 — medium (2–3 tools)

**Question:** *A hostile drone closes at 30 m/s. Using the ads_mk1 system's
rated detection range, how many seconds do operators have before the drone
reaches the perimeter?*

```
STEP 1  systems_db   {"system": "ads_mk1", "field": "detection_range"}
        → ads_mk1.detection_range = 3 km   [src: systems.json#ads_mk1.detection_range]
STEP 2  calculator   {"expression": "3000 // 1000 * 1000"}     (model converts to metres)
        → 3000
STEP 3  calculator   {"expression": "3000 / 30"}
        → 100
STEP 4  final_answer
        → "Operators have 100 seconds (30 m/s speed, 3000 m detection range)
           before the drone reaches the perimeter."

VERIFIER: passed=True  arithmetic_ok=True  grounding_ok=True   (1 attempt)
```

Tools used: `systems_db`, `calculator` (twice). The model decided how many
calculator steps it needed.

---

## Q3 — complex (3+ tools)

**Question:** *A hostile drone flies at 30 m/s and is detected at the ads_mk1
rated detection range. Compute the operator reaction time in seconds, then check
it against the doctrine-recommended minimum reaction window, and state whether a
faster-detection system is needed.*

```
STEP 1  systems_db       {"system": "ads_mk1", "field": "detection_range"}
        → ads_mk1.detection_range = 3 km   [src: systems.json#ads_mk1.detection_range]
STEP 2  calculator       {"expression": "3000 / 30"}
        → 100
STEP 3  knowledge_lookup {"query": "minimum operator reaction window"}
        → [anti_drone_doctrine#...] "...minimum acceptable operator reaction
           window is 90 seconds..."   [src: anti_drone_doctrine#...]
STEP 4  final_answer
        → "A faster-detection system is not needed as the operator reaction time
           (100 s) is above the minimum acceptable window (90 s)."

VERIFIER: passed=True  arithmetic_ok=True  grounding_ok=True   (1 attempt)
```

Tools used: **all three** — `systems_db` (number), `calculator` (reaction time),
`knowledge_lookup` (doctrine threshold) — then a grounded comparison (100 ≥ 90).

---

## Self-correction before/after

This is the deterministic demo (`examples/self_correction_demo.py`), which drives
the real loop and verifier-decision flow with a scripted model so the before/after
always reproduces. It is the classic km-vs-metres unit trap.

**Question:** *A hostile drone closes at 30 m/s and is detected at the ads_mk1
system's rated detection range. How many seconds do operators have before it
reaches the perimeter?*

### BEFORE (attempt 1 — wrong)

```
STEP 1  systems_db   → ads_mk1.detection_range = 3 km
STEP 2  calculator   {"expression": "3 / 30"}      ← used km, did not convert
        → 0.1
STEP 3  final_answer → "Operators have about 0.1 seconds ..."

VERIFIER: passed=False
  issue: "Unit error: detection range is 3 km = 3000 m but the agent divided
          3 by 30, giving 0.1 s instead of 100 s."
  guidance: "Convert the 3 km detection range to 3000 m before dividing by the
             30 m/s closing speed."
```

### AFTER (attempt 2 — corrected, triggered by the verifier's guidance)

```
STEP 1  calculator   {"expression": "3 * 1000"}    → 3000
STEP 2  calculator   {"expression": "3000 / 30"}   → 100
STEP 3  final_answer → "Operators have 100 seconds: detection range 3 km =
                        3000 m (systems.json#ads_mk1.detection_range), divided
                        by 30 m/s = 100 s."

VERIFIER: passed=True
```

The verifier caught a unit error in the arithmetic, fed concrete guidance back
into the loop, and the agent re-derived the correct answer (100 s).

---

## Graceful tool-error recovery

Covered by `tests/test_agent_correction.py::test_tool_error_recovery`: the agent
queries an unknown system id, `systems_db` returns an error listing the valid
keys, and the agent reads it and retries with a valid id — no crash.
