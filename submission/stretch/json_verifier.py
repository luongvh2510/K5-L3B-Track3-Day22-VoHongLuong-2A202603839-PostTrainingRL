"""Bonus S3: Strict JSON output verifier for the `net_quantity` field.

Rejects duplicate keys (via `object_pairs_hook`), booleans, floats, strings,
negative zero (-0), non-finite JSON constants (NaN/Infinity), extra/missing keys,
and truncated completions. Uses Python standard library only.
"""

import json
import re

_CANONICAL_INT_RE = re.compile(r"0|-?[1-9][0-9]*")


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _strict_int_hook(raw: str) -> int:
    if raw == "-0":
        raise ValueError("Negative zero (-0) is not allowed")
    return int(raw)


def _reject_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")


def parse_net_quantity(text: str) -> int | None:
    """Parse a strict JSON object `{"net_quantity": <int>}` and return int or None."""
    if not isinstance(text, str):
        return None
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_int=_strict_int_hook,
            parse_constant=_reject_constant,
        )
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(parsed, dict) or set(parsed.keys()) != {"net_quantity"}:
        return None
    value = parsed["net_quantity"]
    if type(value) is not int:
        return None
    return value


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Score strict JSON `net_quantity` output against canonical C0 integer answer."""
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if _CANONICAL_INT_RE.fullmatch(answer) is None or truncated:
        return 0.0
    value = parse_net_quantity(text)
    if value is None:
        return 0.0
    return 1.0 if str(value) == answer else 0.0
