"""Tests for the safe calculator — correctness and the security boundary."""

import math

import pytest

from agent.tools.calculator import CalculatorTool, safe_eval


@pytest.mark.parametrize(
    "expr, expected",
    [
        ("3000 / 30", 100),
        ("3 * 1000", 3000),
        ("2 ** 10", 1024),
        ("sqrt(144)", 12),
        ("abs(-5) + round(2.4)", 7),
        ("10 % 3", 1),
    ],
)
def test_safe_eval_arithmetic(expr, expected):
    assert math.isclose(safe_eval(expr), expected)


def test_division_by_zero_is_graceful():
    res = CalculatorTool().run({"expression": "1 / 0"})
    assert res.ok is False
    assert "zero" in res.error.lower()


@pytest.mark.parametrize(
    "evil",
    [
        "__import__('os').system('echo hi')",
        "open('/etc/passwd').read()",
        "(lambda: 1)()",
        "[].__class__",
        "1 if True else 2",
    ],
)
def test_arbitrary_code_is_rejected(evil):
    """No code execution: anything outside the whitelist must be refused."""
    res = CalculatorTool().run({"expression": evil})
    assert res.ok is False


def test_accepts_bare_string_input():
    res = CalculatorTool().run("12 * 12")
    assert res.ok and "144" in str(res.value)


def test_clean_integer_formatting():
    res = CalculatorTool().run({"expression": "9 / 3"})
    assert res.value == "9 / 3 = 3"  # no trailing .0
