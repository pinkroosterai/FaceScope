"""Exact rational and strict scalar parsing/encoding helpers."""

from __future__ import annotations

import re
from fractions import Fraction

from facescope.errors import PlanValidationError

_CANONICAL_RATIONAL_RE = re.compile(r"^(?:0|-?[1-9][0-9]*)(?:/[1-9][0-9]*)?$")


def encode_rational(value: Fraction) -> str:
    """Encode an exact Fraction as canonical reduced '<num>/<den>' text."""
    return f"{value.numerator}/{value.denominator}"


def require_strict_int(raw: object, *, field: str) -> int:
    """Require an exact integer (excluding booleans and floats)."""
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise PlanValidationError(f"{field} must be an integer, got {type(raw).__name__}")
    return raw


def require_positive_int(raw: object, *, field: str) -> int:
    """Require a strictly positive integer (> 0)."""
    value = require_strict_int(raw, field=field)
    if value <= 0:
        raise PlanValidationError(f"{field} must be > 0, got {value}")
    return value


def require_non_negative_int(raw: object, *, field: str) -> int:
    """Require a non-negative integer (>= 0)."""
    value = require_strict_int(raw, field=field)
    if value < 0:
        raise PlanValidationError(f"{field} must be >= 0, got {value}")
    return value


def parse_rational(raw: object, *, field: str) -> Fraction:
    """Parse an exact rational from a Fraction, strict int, or canonical rational string."""
    if isinstance(raw, Fraction):
        return raw
    if isinstance(raw, int) and not isinstance(raw, bool):
        return Fraction(raw, 1)
    if isinstance(raw, str):
        if not _CANONICAL_RATIONAL_RE.match(raw):
            raise PlanValidationError(f"{field} is not a valid canonical rational: {raw!r}")
        return Fraction(raw)
    raise PlanValidationError(
        f"{field} must be a rational string or integer, got {type(raw).__name__}"
    )


def require_positive_rational(raw: object, *, field: str) -> Fraction:
    """Parse an exact rational and require it to be strictly positive (> 0)."""
    value = parse_rational(raw, field=field)
    if value <= 0:
        raise PlanValidationError(f"{field} must be > 0, got {encode_rational(value)}")
    return value


def require_non_negative_rational(raw: object, *, field: str) -> Fraction:
    """Parse an exact rational and require it to be non-negative (>= 0)."""
    value = parse_rational(raw, field=field)
    if value < 0:
        raise PlanValidationError(f"{field} must be >= 0, got {encode_rational(value)}")
    return value
