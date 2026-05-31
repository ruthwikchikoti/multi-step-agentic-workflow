"""Tests for knowledge_lookup, systems_db and the registry error handling."""

from agent.factory import build_registry
from agent.tools.knowledge_lookup import KnowledgeLookupTool
from agent.tools.systems_db import SystemsDBTool


def test_systems_db_known_value_has_units_and_source():
    res = SystemsDBTool().run({"system": "ads_mk1", "field": "detection_range"})
    assert res.ok
    assert "3 km" in res.value
    assert res.sources == ["systems.json#ads_mk1.detection_range"]


def test_systems_db_unknown_system_lists_valid_keys():
    res = SystemsDBTool().run({"system": "does_not_exist", "field": "x"})
    assert not res.ok
    assert "ads_mk1" in res.error  # the error guides the agent to recover


def test_systems_db_list_systems():
    res = SystemsDBTool().run({"system": "list"})
    assert res.ok and "ads_mk1" in res.value


def test_knowledge_lookup_finds_reaction_window():
    res = KnowledgeLookupTool().run({"query": "minimum operator reaction window"})
    assert res.ok
    assert "90" in res.value
    assert any("anti_drone_doctrine" in s for s in res.sources)


def test_registry_unknown_tool_is_a_clean_error():
    reg = build_registry()
    res = reg.invoke("not_a_tool", {})
    assert not res.ok
    assert "Unknown tool" in res.error


def test_registry_dispatches_to_real_tool():
    reg = build_registry()
    res = reg.invoke("calculator", {"expression": "21 * 2"})
    assert res.ok and "42" in res.value
