"""Tool registry — the single place the agent discovers available tools."""

from __future__ import annotations

from agent.models import ToolResult
from agent.tools.base import Tool


class ToolRegistry:
    """Holds tools and renders their catalogue for the system prompt."""

    def __init__(self, tools: list[Tool]):
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(f"Duplicate tool name: {tool.name!r}")
            self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools)

    def has(self, name: str) -> bool:
        return name in self._tools

    def describe(self) -> str:
        """Render the tool catalogue injected into the system prompt."""
        lines = []
        for tool in self._tools.values():
            lines.append(
                f"- {tool.name}: {tool.description}\n"
                f"    action_input: {tool.input_schema}"
            )
        return "\n".join(lines)

    def invoke(self, name: str, action_input) -> ToolResult:
        """Dispatch to a tool, converting unknown-tool / crash cases into results.

        This is the safety net: even if a tool misbehaves and raises despite the
        contract, the loop receives a clean error observation rather than a
        crash.
        """
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult.failure(
                f"Unknown tool {name!r}. Available tools: {', '.join(self._tools)}."
            )
        try:
            return tool.run(action_input)
        except Exception as exc:  # noqa: BLE001 — defensive backstop
            return ToolResult.failure(f"Tool {name!r} crashed: {exc}")
