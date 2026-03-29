"""
Unit tests for src/validation/rules.py.

Tests are written against the internal functions directly so we can control
the index state without depending on the real rules_raw.json file.
All branches in _item_numbers, _build_indexes, _format_bounds, and validate
must be covered.
"""

from unittest.mock import patch

import pytest

from src.validation.rules import (
    RuleViolation,
    _build_indexes,
    _format_bounds,
    _item_numbers,
    _load,
    validate,
)


# --- _item_numbers ---

def test_item_numbers_items_key():
    assert _item_numbers({"items": [23, 36]}) == [23, 36]


def test_item_numbers_items_key_filters_non_int():
    assert _item_numbers({"items": [23, None, "36", 36]}) == [23, 36]


def test_item_numbers_item_key():
    assert _item_numbers({"item": 23}) == [23]


def test_item_numbers_item_key_non_int():
    # Non-integer item value — returns empty list
    assert _item_numbers({"item": "23"}) == []


def test_item_numbers_neither_key():
    assert _item_numbers({"notes": "something"}) == []


# --- _build_indexes ---

def test_build_indexes_co_claim_pairwise():
    rules = {"co_claiming_restrictions": [{"items": [10, 20, 30]}]}
    co, _ = _build_indexes(rules)
    assert co[10] == {20, 30}
    assert co[20] == {10, 30}
    assert co[30] == {10, 20}


def test_build_indexes_co_claim_accumulates_across_rules():
    # Item 10 appears in two rules — conflicts should be merged
    rules = {"co_claiming_restrictions": [
        {"items": [10, 20]},
        {"items": [10, 30]},
    ]}
    co, _ = _build_indexes(rules)
    assert co[10] == {20, 30}


def test_build_indexes_co_claim_single_item_no_conflict():
    rules = {"co_claiming_restrictions": [{"items": [10]}]}
    co, _ = _build_indexes(rules)
    assert co[10] == set()


def test_build_indexes_time_min_only():
    rules = {"time_thresholds": [{"item": 36, "min_minutes": 20}]}
    _, time = _build_indexes(rules)
    assert time[36] == (20, None)


def test_build_indexes_time_max_only():
    rules = {"time_thresholds": [{"item": 701, "max_minutes": 30}]}
    _, time = _build_indexes(rules)
    assert time[701] == (None, 30)


def test_build_indexes_time_both_bounds():
    rules = {"time_thresholds": [{"item": 703, "min_minutes": 30, "max_minutes": 45}]}
    _, time = _build_indexes(rules)
    assert time[703] == (30, 45)


def test_build_indexes_time_non_int_bounds_skipped():
    # Neither bound is a usable int — rule is skipped
    rules = {"time_thresholds": [{"item": 99, "min_minutes": None, "max_minutes": None}]}
    _, time = _build_indexes(rules)
    assert 99 not in time


def test_build_indexes_time_non_int_min_uses_max():
    rules = {"time_thresholds": [{"item": 99, "min_minutes": "bad", "max_minutes": 15}]}
    _, time = _build_indexes(rules)
    assert time[99] == (None, 15)


def test_build_indexes_time_strictest_bounds_kept():
    # Item appears in two rules — higher min and lower max should win
    rules = {"time_thresholds": [
        {"item": 50, "min_minutes": 20, "max_minutes": 45},
        {"item": 50, "min_minutes": 30, "max_minutes": 40},
    ]}
    _, time = _build_indexes(rules)
    assert time[50] == (30, 40)


def test_build_indexes_time_first_rule_sets_baseline():
    # Second rule has same item but no existing entry yet — uses new values directly
    rules = {"time_thresholds": [
        {"item": 50, "min_minutes": 20},
        {"item": 50, "max_minutes": 45},
    ]}
    _, time = _build_indexes(rules)
    assert time[50] == (20, 45)


# --- _format_bounds ---

def test_format_bounds_both():
    assert _format_bounds(20, 45) == "20–45 min"


def test_format_bounds_min_only():
    assert _format_bounds(20, None) == "at least 20 min"


def test_format_bounds_max_only():
    assert _format_bounds(None, 30) == "no more than 30 min"


# --- validate (patching module-level indexes) ---

CO_CLAIM = {10: {20}, 20: {10}}
TIME = {36: (20, None), 703: (30, 45)}


@pytest.fixture(autouse=True)
def patch_indexes():
    with patch("src.validation.rules._co_claim_index", CO_CLAIM), \
         patch("src.validation.rules._time_index", TIME):
        yield


def test_validate_clean():
    assert validate([10], duration_minutes=30) == []


def test_validate_empty_items():
    assert validate([], duration_minutes=30) == []


def test_validate_duplicate():
    violations = validate([10, 10], duration_minutes=30)
    assert len(violations) == 1
    assert violations[0].rule_type == "duplicate"
    assert violations[0].items == [10]


def test_validate_co_claiming():
    violations = validate([10, 20], duration_minutes=30)
    co = [v for v in violations if v.rule_type == "co_claiming"]
    assert len(co) == 1
    assert co[0].items == [10, 20]


def test_validate_co_claiming_reported_once():
    # Both items flag the conflict — should only appear once in output
    violations = validate([10, 20], duration_minutes=30)
    co = [v for v in violations if v.rule_type == "co_claiming"]
    assert len(co) == 1


def test_validate_no_co_claim_for_unrelated_items():
    assert validate([10, 99], duration_minutes=30) == []


def test_validate_time_unknown_duration():
    violations = validate([36], duration_minutes=None)
    assert len(violations) == 1
    assert violations[0].rule_type == "time_threshold"
    assert "not documented" in violations[0].message


def test_validate_time_below_minimum():
    violations = validate([36], duration_minutes=10)
    assert len(violations) == 1
    assert "at least 20 min" in violations[0].message


def test_validate_time_above_maximum():
    violations = validate([703], duration_minutes=50)
    assert len(violations) == 1
    assert "no more than 45 min" in violations[0].message


def test_validate_time_within_range():
    assert validate([703], duration_minutes=35) == []


def test_validate_time_no_threshold_for_item():
    # Item 99 has no time rule — no violation regardless of duration
    assert validate([99], duration_minutes=None) == []


def test_validate_time_meets_minimum_exactly():
    assert validate([36], duration_minutes=20) == []


# --- _load ---

def test_load_missing_file_returns_empty_indexes():
    with patch("src.validation.rules.RULES_PATH") as mock_path:
        mock_path.exists.return_value = False
        co, time = _load()
    assert co == {}
    assert time == {}
