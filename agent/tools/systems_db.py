"""Structured lookup of system specs from a JSON spec sheet.

Unlike :mod:`knowledge_lookup`, this returns numeric values with units (detection
range, neutralization time, ...) that the agent then feeds to the calculator.

The error paths are deliberately informative: an unknown system or field returns
the list of valid keys, so the agent can correct its next action instead of just
failing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent.models import ToolResult
from agent.tools.base import Tool


class SystemsDBTool(Tool):
    name = "systems_db"
    description = (
        "Look up a numeric specification of a Zen defense system (e.g. "
        "anti-drone detection range, neutralization time, simulator channels). "
        "Returns the value WITH its unit. Use 'list' to discover valid system "
        "and field names."
    )
    input_schema = (
        '{"system": "<system_id>", "field": "<spec_field>"}  '
        'e.g. {"system": "ads_mk1", "field": "detection_range"}. '
        'Send {"system": "list"} to list systems, or '
        '{"system": "ads_mk1", "field": "list"} to list a system\'s fields.'
    )

    def __init__(self, data_path: str | Path = "data/systems.json"):
        self._data_path = Path(data_path)
        raw = json.loads(self._data_path.read_text())
        self._systems: dict[str, Any] = raw.get("systems", {})

    def _list_systems(self) -> ToolResult:
        listing = "; ".join(
            f"{sid} ({s['display_name']})" for sid, s in self._systems.items()
        )
        return ToolResult.success(f"Available systems: {listing}", sources=["systems.json"])

    def _list_fields(self, system_id: str) -> ToolResult:
        specs = self._systems[system_id]["specs"]
        return ToolResult.success(
            f"Fields for {system_id}: {', '.join(specs)}",
            sources=[f"systems.json#{system_id}"],
        )

    def run(self, action_input) -> ToolResult:
        if not isinstance(action_input, dict):
            # Tolerate a bare string by treating it as a system id.
            text = self._coerce_text(action_input)
            action_input = {"system": text} if text else {}

        system_id = (action_input.get("system") or "").strip()
        field = (action_input.get("field") or "").strip()

        if not system_id or system_id.lower() == "list":
            return self._list_systems()

        if system_id not in self._systems:
            return ToolResult.failure(
                f"Unknown system {system_id!r}. Valid systems: "
                f"{', '.join(self._systems)}."
            )

        if not field or field.lower() == "list":
            return self._list_fields(system_id)

        specs = self._systems[system_id]["specs"]
        if field not in specs:
            return ToolResult.failure(
                f"Unknown field {field!r} for {system_id!r}. Valid fields: "
                f"{', '.join(specs)}."
            )

        spec = specs[field]
        source = f"systems.json#{system_id}.{field}"
        return ToolResult.success(
            f"{system_id}.{field} = {spec['value']} {spec['unit']}",
            sources=[source],
        )
