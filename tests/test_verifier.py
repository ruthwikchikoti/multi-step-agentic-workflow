"""Tests for the verifier's verdict parsing and fail-open behaviour."""

from agent.llm.base import LLMClient, LLMError
from agent.llm.scripted import ScriptedLLM
from agent.verification.verifier import Verifier


def test_parses_clean_verdict():
    llm = ScriptedLLM([
        '{"passed": false, "severity": "major", "arithmetic_ok": false, '
        '"logic_ok": true, "grounding_ok": true, "issues": ["bad units"], '
        '"guidance": "convert km to m"}'
    ])
    v = Verifier(llm).verify("q", "trace", "ans")
    assert v.passed is False
    assert v.arithmetic_ok is False
    assert v.guidance == "convert km to m"


def test_parses_verdict_wrapped_in_prose():
    llm = ScriptedLLM([
        'Here is my audit:\n{"passed": true, "severity": "none", '
        '"arithmetic_ok": true, "logic_ok": true, "grounding_ok": true, '
        '"issues": [], "guidance": ""}\nLooks good.'
    ])
    v = Verifier(llm).verify("q", "trace", "ans")
    assert v.passed is True


class _BoomLLM(LLMClient):
    def complete(self, system, messages):
        raise LLMError("backend down")


def test_fails_open_when_backend_errors():
    v = Verifier(_BoomLLM()).verify("q", "trace", "ans")
    assert v.passed is True  # safety net must not block the answer
    assert any("verifier_unavailable" in i for i in v.issues)


def test_fails_open_on_unparseable_output():
    v = Verifier(ScriptedLLM(["totally not json"])).verify("q", "trace", "ans")
    assert v.passed is True
    assert "verifier_output_unparseable" in v.issues
