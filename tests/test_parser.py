"""Tests for the defensive structured-output parser."""

import pytest

from agent.react.parser import ParseError, parse_action


def test_clean_json():
    a = parse_action('{"thought": "t", "action": "calculator", "action_input": {"expression": "1+1"}}')
    assert a.action == "calculator"
    assert a.action_input == {"expression": "1+1"}


def test_fenced_json_with_prose():
    raw = 'Sure, here is my step:\n```json\n{"thought": "x", "action": "final_answer", "action_input": "done"}\n```\nHope that helps!'
    a = parse_action(raw)
    assert a.is_final()
    assert a.action_input == "done"


def test_balanced_object_with_nested_braces_and_trailing_text():
    raw = '{"thought": "use db", "action": "systems_db", "action_input": {"system": "ads_mk1", "field": "detection_range"}} and then I will compute.'
    a = parse_action(raw)
    assert a.action == "systems_db"
    assert a.action_input["field"] == "detection_range"


def test_braces_inside_strings_are_respected():
    raw = '{"thought": "the set {a, b}", "action": "final_answer", "action_input": "ok"}'
    a = parse_action(raw)
    assert a.is_final()


def test_missing_action_raises():
    with pytest.raises(ParseError):
        parse_action('{"thought": "no action here"}')


def test_total_garbage_raises():
    with pytest.raises(ParseError):
        parse_action("I am not going to give you any JSON at all.")
