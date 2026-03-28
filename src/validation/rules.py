"""
Deterministic MBS claiming rules engine.

Loads rules from data/rules_raw.json at import time and builds in-memory indexes
for fast lookup. Exposes a single validate() function that returns all violations
for a set of coded items.

Three rule types are enforced:
  - co_claiming:     two or more selected items appear in the same restriction group
  - time_threshold:  documented duration is below the item's minimum
  - duplicate:       the same item number appears more than once in the coded output

Provider and patient restrictions from rules_raw.json are not enforced here — the
raw data uses verbose free-text strings that do not map cleanly to the structured
provider_type / patient_type values we have at runtime. Those checks are left for
a future rules pass once the mapping is formalised.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

RULES_PATH = Path("data/rules_raw.json")


@dataclass
class RuleViolation:
    """A single rule violation returned by validate()."""

    rule_type: str
    items: list[int]
    message: str


def _item_numbers(rule: dict) -> list[int]:
    """Extract item numbers from a rule dict, handling both 'item' and 'items' keys."""
    if "items" in rule:
        return [i for i in rule["items"] if isinstance(i, int)]
    if "item" in rule and isinstance(rule["item"], int):
        return [rule["item"]]
    return []


def _build_indexes(
    rules: dict,
) -> tuple[dict[int, set[int]], dict[int, tuple[int | None, int | None]]]:
    """Build lookup indexes from the raw rules dict.

    Returns:
        co_claim_index: maps each item to the set of items it cannot be co-claimed with.
            Built by treating every item in a restriction group as conflicting with
            every other item in that same group.
        time_index: maps each item to a (min_minutes, max_minutes) tuple.
            Either bound may be None if not specified for that item.
            If an item appears in multiple rules, the strictest bounds are kept
            (highest min, lowest max).
    """
    co_claim_index: dict[int, set[int]] = {}
    for rule in rules.get("co_claiming_restrictions", []):
        items = _item_numbers(rule)
        # Each item in the group conflicts with every other item in the group
        for item in items:
            others = {i for i in items if i != item}
            if item not in co_claim_index:
                co_claim_index[item] = set()
            co_claim_index[item].update(others)

    time_index: dict[int, tuple[int | None, int | None]] = {}
    for rule in rules.get("time_thresholds", []):
        min_minutes = rule.get("min_minutes")
        max_minutes = rule.get("max_minutes")
        # Skip rules where neither bound is a usable integer
        if not isinstance(min_minutes, int):
            min_minutes = None
        if not isinstance(max_minutes, int):
            max_minutes = None
        if min_minutes is None and max_minutes is None:
            continue

        for item in _item_numbers(rule):
            existing_min, existing_max = time_index.get(item, (None, None))
            # Keep the strictest bounds across multiple rules for the same item
            new_min = max(existing_min, min_minutes) if existing_min is not None and min_minutes is not None else existing_min or min_minutes
            new_max = min(existing_max, max_minutes) if existing_max is not None and max_minutes is not None else existing_max or max_minutes
            time_index[item] = (new_min, new_max)

    return co_claim_index, time_index


def _load() -> tuple[dict[int, set[int]], dict[int, tuple[int | None, int | None]]]:
    """Load rules from disk and return the built indexes."""
    if not RULES_PATH.exists():
        logger.warning("Rules file not found at %s — validation will be skipped", RULES_PATH)
        return {}, {}
    raw = json.loads(RULES_PATH.read_text())
    co_claim_index, time_index = _build_indexes(raw)
    logger.info(
        "Loaded rules — co-claim index: %d items, time index: %d items",
        len(co_claim_index),
        len(time_index),
    )
    return co_claim_index, time_index


# Indexes are built once at import time
_co_claim_index, _time_index = _load()


def _format_bounds(min_minutes: int | None, max_minutes: int | None) -> str:
    """Format a time range as a human-readable string for violation messages."""
    if min_minutes is not None and max_minutes is not None:
        return f"{min_minutes}–{max_minutes} min"
    if min_minutes is not None:
        return f"at least {min_minutes} min"
    return f"no more than {max_minutes} min"


def validate(
    item_numbers: list[int],
    duration_minutes: int | None,
) -> list[RuleViolation]:
    """Check a set of coded items against MBS claiming rules.

    Args:
        item_numbers:    The MBS item numbers selected by the Coder.
        duration_minutes: Documented consultation duration, or None if unknown.

    Returns:
        A list of RuleViolation. Empty list means no violations found.
    """
    violations: list[RuleViolation] = []

    # Check for duplicate item numbers
    seen: set[int] = set()
    for item in item_numbers:
        if item in seen:
            violations.append(RuleViolation(
                rule_type="duplicate",
                items=[item],
                message=f"Item {item} appears more than once in the coded output",
            ))
        seen.add(item)

    # Check co-claiming restrictions
    item_set = set(item_numbers)
    reported: set[frozenset] = set()
    for item in item_numbers:
        conflicts = _co_claim_index.get(item, set()) & item_set
        for conflicting in conflicts:
            pair = frozenset({item, conflicting})
            if pair not in reported:
                reported.add(pair)
                violations.append(RuleViolation(
                    rule_type="co_claiming",
                    items=sorted(pair),
                    message=f"Items {min(pair)} and {max(pair)} cannot be claimed together",
                ))

    # Check time thresholds
    for item in item_numbers:
        threshold = _time_index.get(item)
        if threshold is None:
            continue
        min_minutes, max_minutes = threshold

        if duration_minutes is None:
            bounds = _format_bounds(min_minutes, max_minutes)
            violations.append(RuleViolation(
                rule_type="time_threshold",
                items=[item],
                message=f"Item {item} requires {bounds} — duration not documented in note",
            ))
        else:
            if min_minutes is not None and duration_minutes < min_minutes:
                violations.append(RuleViolation(
                    rule_type="time_threshold",
                    items=[item],
                    message=(
                        f"Item {item} requires at least {min_minutes} min — "
                        f"documented duration is {duration_minutes} min"
                    ),
                ))
            if max_minutes is not None and duration_minutes > max_minutes:
                violations.append(RuleViolation(
                    rule_type="time_threshold",
                    items=[item],
                    message=(
                        f"Item {item} requires no more than {max_minutes} min — "
                        f"documented duration is {duration_minutes} min"
                    ),
                ))

    return violations
