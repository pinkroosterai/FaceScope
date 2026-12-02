"""Exact shot-local kinematics on applied crop rows and presentation timestamps."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise

from facescope.errors import PlanValidationError
from facescope.rationals import require_non_negative_rational, require_positive_rational


@dataclass(frozen=True, slots=True)
class MotionProfile:
    """Named motion limits and L1 penalties for whole-shot candidate generation."""

    profile_id: str
    max_speed: Fraction
    max_acceleration: Fraction
    travel_penalty: Fraction
    acceleration_penalty: Fraction
    jerk_penalty: Fraction

    def __post_init__(self) -> None:
        if not self.profile_id or self.profile_id.strip() != self.profile_id:
            raise PlanValidationError("profile_id must be a non-empty trimmed string")
        for name, value in (
            ("max_speed", self.max_speed),
            ("max_acceleration", self.max_acceleration),
        ):
            object.__setattr__(self, name, require_positive_rational(value, field=name))
        for name, value in (
            ("travel_penalty", self.travel_penalty),
            ("acceleration_penalty", self.acceleration_penalty),
            ("jerk_penalty", self.jerk_penalty),
        ):
            object.__setattr__(self, name, require_non_negative_rational(value, field=name))


DEFAULT_MOTION_PROFILE = MotionProfile(
    "grid-7s-v1",
    Fraction(1, 7),
    Fraction(5),
    Fraction(1, 100),
    Fraction(1, 1000),
    Fraction(1, 10000),
)


@dataclass(frozen=True, slots=True)
class MotionMetrics:
    """Travel in rows; derivatives in crop heights per second to the respective power."""

    travel: int
    stationary_ratio: Fraction | None
    peak_speed: Fraction | None
    peak_acceleration: Fraction | None
    peak_jerk: Fraction | None


def _differentiate(
    samples: Sequence[tuple[Fraction, Fraction]],
) -> list[tuple[Fraction, Fraction]]:
    return [((ta + tb) / 2, (b - a) / (tb - ta)) for (ta, a), (tb, b) in pairwise(samples)]


def _peak(samples: Sequence[tuple[Fraction, Fraction]]) -> Fraction | None:
    return max((abs(value) for _, value in samples), default=None)


def measure_motion(
    tops: Sequence[int], timestamps: Sequence[Fraction], crop_height: int
) -> MotionMetrics:
    """Measure consecutive differences within one shot, without padding or bridging cuts."""
    if not tops or len(tops) != len(timestamps) or crop_height <= 0:
        raise PlanValidationError(
            "Motion needs one timestamp per crop top and positive crop height"
        )
    if any(b <= a for a, b in pairwise(timestamps)):
        raise PlanValidationError("Motion timestamps must strictly increase")
    positions = [
        (time, Fraction(top, crop_height)) for time, top in zip(timestamps, tops, strict=True)
    ]
    velocity = _differentiate(positions)
    acceleration = _differentiate(velocity)
    jerk = _differentiate(acceleration)
    return MotionMetrics(
        travel=sum(abs(b - a) for a, b in pairwise(tops)),
        stationary_ratio=(
            Fraction(sum(v == 0 for _, v in velocity), len(velocity)) if velocity else None
        ),
        peak_speed=_peak(velocity),
        peak_acceleration=_peak(acceleration),
        peak_jerk=_peak(jerk),
    )
