"""Safe arithmetic calculator.

It walks the parsed AST over a whitelist of node types instead of calling
:func:`eval`, so arbitrary code can never run. Only numeric literals, a fixed
set of operators and a curated set of ``math`` functions/constants are allowed;
anything else is rejected with a clear error the agent can read.
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

from agent.models import ToolResult
from agent.tools.base import Tool

# Binary / unary operators we permit.
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# Whitelisted callables and constants from the math module.
_FUNCS: dict[str, Any] = {
    name: getattr(math, name)
    for name in (
        "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
        "log", "log2", "log10", "exp", "floor", "ceil", "fabs",
        "degrees", "radians", "hypot", "pow",
    )
}
_FUNCS.update({"abs": abs, "round": round, "min": min, "max": max})
_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


class _SafeEvaluator(ast.NodeVisitor):
    """Recursively evaluate a parsed expression against the whitelist."""

    def visit(self, node: ast.AST) -> float:
        method = getattr(self, f"visit_{type(node).__name__}", None)
        if method is None:
            raise ValueError(f"Unsupported syntax: {type(node).__name__}")
        return method(node)

    def visit_Expression(self, node: ast.Expression) -> float:
        return self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> float:
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Only numbers are allowed, got {node.value!r}")
        return float(node.value)

    def visit_BinOp(self, node: ast.BinOp) -> float:
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Operator not allowed: {type(node.op).__name__}")
        return op(self.visit(node.left), self.visit(node.right))

    def visit_UnaryOp(self, node: ast.UnaryOp) -> float:
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unary operator not allowed: {type(node.op).__name__}")
        return op(self.visit(node.operand))

    def visit_Name(self, node: ast.Name) -> float:
        if node.id in _CONSTS:
            return _CONSTS[node.id]
        raise ValueError(f"Unknown name: {node.id!r}")

    def visit_Call(self, node: ast.Call) -> float:
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
            raise ValueError("Only whitelisted math functions may be called.")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported.")
        args = [self.visit(a) for a in node.args]
        return _FUNCS[node.func.id](*args)


def safe_eval(expression: str) -> float:
    """Parse and evaluate ``expression`` safely. Raises ``ValueError`` on bad input."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Could not parse expression: {exc.msg}") from exc
    return _SafeEvaluator().visit(tree)


class CalculatorTool(Tool):
    name = "calculator"
    description = (
        "Evaluate a single arithmetic/math expression and return the number. "
        "Use this for ALL arithmetic — never compute in your head."
    )
    input_schema = (
        '{"expression": "<math expression>"}  '
        "e.g. {\"expression\": \"3000 / 30\"} or {\"expression\": \"sqrt(2) * 10\"}. "
        "Supports + - * / // % **, and functions like sqrt, sin, log, abs, round."
    )

    def run(self, action_input) -> ToolResult:
        expr = self._coerce_text(action_input, "expression", "expr", "input")
        if not expr or not expr.strip():
            return ToolResult.failure(
                "No expression provided. Send {\"expression\": \"...\"}."
            )
        try:
            result = safe_eval(expr)
        except ZeroDivisionError:
            return ToolResult.failure(f"Division by zero in expression {expr!r}.")
        except ValueError as exc:
            return ToolResult.failure(str(exc))
        # Present clean integers without a trailing .0 for readability.
        pretty = int(result) if isinstance(result, float) and result.is_integer() else result
        return ToolResult.success(f"{expr} = {pretty}")
