"""End-to-end test of the ReAct loop + self-correction, fully deterministic.

Uses a scripted LLM so the before/after correction flow is reproducible without
any model randomness. Exercises the real registry, tools, parser, verifier
decision logic and trace logger.
"""

from agent.config import get_settings
from agent.factory import build_registry
from agent.llm.scripted import ScriptedLLM
from agent.react.agent import ReActAgent
from agent.tracing.trace import TraceLogger
from agent.verification.verifier import Verifier


def _agent(replies, tmp_path):
    settings = get_settings(max_corrections=2, max_iterations=6)
    llm = ScriptedLLM(replies)
    agent = ReActAgent(llm, build_registry(), settings, verifier=Verifier(llm))
    trace = TraceLogger("test-run", trace_dir=str(tmp_path))
    return agent, trace


def test_self_correction_before_after(tmp_path):
    replies = [
        # attempt 1: unit mistake -> 0.1 s
        '{"thought":"get range","action":"systems_db","action_input":{"system":"ads_mk1","field":"detection_range"}}',
        '{"thought":"3/30","action":"calculator","action_input":{"expression":"3 / 30"}}',
        '{"thought":"done","action":"final_answer","action_input":"0.1 seconds"}',
        # verifier rejects
        '{"passed":false,"severity":"major","arithmetic_ok":false,"logic_ok":true,"grounding_ok":true,"issues":["km not converted"],"guidance":"convert 3 km to 3000 m"}',
        # attempt 2: corrected -> 100 s
        '{"thought":"convert","action":"calculator","action_input":{"expression":"3 * 1000"}}',
        '{"thought":"divide","action":"calculator","action_input":{"expression":"3000 / 30"}}',
        '{"thought":"done","action":"final_answer","action_input":"100 seconds"}',
        # verifier accepts
        '{"passed":true,"severity":"none","arithmetic_ok":true,"logic_ok":true,"grounding_ok":true,"issues":[],"guidance":""}',
    ]
    agent, trace = _agent(replies, tmp_path)
    result = agent.run("reaction time?", trace)

    assert result.attempts == 2
    assert result.verified is True
    assert "100 seconds" in result.answer
    # The trace must contain a correction event (the before/after pivot).
    assert any(e.kind == "correction" for e in trace.events)
    # And two final answers (the wrong one and the corrected one).
    finals = [e for e in trace.events if e.kind == "final"]
    assert len(finals) == 2
    assert "0.1" in finals[0].data["answer"]
    assert "100" in finals[1].data["answer"]


def test_tool_error_recovery(tmp_path):
    """Agent calls an unknown system, reads the error, retries with a valid one."""
    replies = [
        '{"thought":"guess id","action":"systems_db","action_input":{"system":"antidrone","field":"detection_range"}}',
        '{"thought":"oops, use ads_mk1","action":"systems_db","action_input":{"system":"ads_mk1","field":"detection_range"}}',
        '{"thought":"done","action":"final_answer","action_input":"3 km"}',
        '{"passed":true,"severity":"none","arithmetic_ok":true,"logic_ok":true,"grounding_ok":true,"issues":[],"guidance":""}',
    ]
    agent, trace = _agent(replies, tmp_path)
    result = agent.run("range?", trace)

    assert "3 km" in result.answer
    # There must be a failed observation followed by a successful one.
    obs = [e for e in trace.events if e.kind == "observation"]
    assert obs[0].data["ok"] is False
    assert any(o.data["ok"] for o in obs[1:])


def test_malformed_json_then_recovers(tmp_path):
    """A garbage reply triggers a re-prompt; the next reply parses fine."""
    replies = [
        "I think the answer is probably around 100 but let me check.",  # not JSON
        '{"thought":"ok","action":"final_answer","action_input":"100 seconds"}',
        '{"passed":true,"severity":"none","arithmetic_ok":true,"logic_ok":true,"grounding_ok":true,"issues":[],"guidance":""}',
    ]
    agent, trace = _agent(replies, tmp_path)
    result = agent.run("q?", trace)
    assert "100 seconds" in result.answer
    assert any(e.kind == "parse_failure" for e in trace.events)
