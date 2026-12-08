"""Tests for Bonus S3: strict JSON net_quantity verifier."""

import pytest

from submission.stretch.json_verifier import parse_net_quantity, verify_json_net_quantity


@pytest.mark.parametrize("text,expected", [
    ('{"net_quantity": 0}', 0),
    ('{"net_quantity": 135}', 135),
    ('{"net_quantity": -24}', -24),
    ('  { "net_quantity" : 42 } \n', 42),
])
def test_valid_json_net_quantity(text, expected):
    assert parse_net_quantity(text) == expected
    assert verify_json_net_quantity(text, str(expected), False) == 1.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 99, "net_quantity": 12}', "12"),
    ('{"net_quantity": 12, "net_quantity": 12}', "12"),
    ('{"net_quantity": 12, "net_quantity": 99}', "12"),
])
def test_rejects_duplicate_keys(text, answer):
    assert parse_net_quantity(text) is None
    assert verify_json_net_quantity(text, answer, False) == 0.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": true}', "1"),
    ('{"net_quantity": false}', "0"),
])
def test_rejects_booleans(text, answer):
    assert parse_net_quantity(text) is None
    assert verify_json_net_quantity(text, answer, False) == 0.0


@pytest.mark.parametrize("text,answer,truncated", [
    ('{"net_quantity": 13}', "12", False),
    ('{"net_quantity": 12}', "12", True),
    ('{"net_quantity": 12.0}', "12", False),
    ('{"net_quantity": "12"}', "12", False),
    ('{"net_quantity": null}', "0", False),
    ('{"net_quantity": -0}', "0", False),
    ('{"net_quantity": NaN}', "0", False),
    ('{"net_quantity": Infinity}', "0", False),
    ('{"net_quantity": 12, "note": "ok"}', "12", False),
    ('{"answer": 12}', "12", False),
    ('[12]', "12", False),
    ('```json\n{"net_quantity": 12}\n```', "12", False),
    ('not json at all', "12", False),
])
def test_rejects_wrong_values_and_invalid_schemas(text, answer, truncated):
    assert verify_json_net_quantity(text, answer, truncated) == 0.0


def test_rejects_non_str_and_bad_answer_types():
    assert parse_net_quantity(123) is None
    assert verify_json_net_quantity('{"net_quantity": 12}', "012", False) == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12}', "12", 0) == 0.0
