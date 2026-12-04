"""Score crop paths against a synthetic clip's `truth.json`."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

from facescope.motion import measure_motion

TRUTH_SCHEMA = "facescope-synth-truth/1"
CUT_TOLERANCE = 2
_MIN_VISIBLE = 0.5
_DIGITS = 6


class TruthError(ValueError):
    """A truth file this scorer cannot use, or crops that do not match it."""


@dataclass(frozen=True, slots=True)
class TruthMetrics:
    """One contender's per-frame crop scored against ground truth.

    Frame counts are over the whole clip. `in_range` counts frames whose crop top lies in
    the acceptable range, out of `frames_with_range`. `face_clipped`, `head_cut` and
    `eye_out` count frames where some visible subject's face box, head box or an eye
    falls outside the crop. `head_retention_mean` and `head_retention_worst` are over
    visible subject-frames. Motion is measured within each true shot, in real time, in crop
    heights per second to the respective power; it is `None` when no true shot has two
    frames. `missed_cuts` counts true cuts and dissolves with no plan boundary near them;
    `spurious_cuts` counts plan boundaries near no true cut or dissolve.
    """

    frame_count: int
    frames_with_range: int
    in_range: int
    face_clipped: int
    head_cut: int
    eye_out: int
    head_retention_mean: float
    head_retention_worst: float
    travel: int
    stationary_ratio: float | None
    movements: int
    peak_speed: float | None
    peak_acceleration: float | None
    peak_jerk: float | None
    plan_shots: int
    missed_cuts: int
    spurious_cuts: int


def load_truth(path: Path) -> dict[str, Any]:
    """Read `truth.json`, refusing any schema other than the one this scorer knows."""
    truth = cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    if truth.get("schema") != TRUTH_SCHEMA:
        raise TruthError(f"{path}: truth schema {truth.get('schema')!r}, expected {TRUTH_SCHEMA!r}")
    return truth


def _kept(top: float, bottom: float, crop_top: int, crop_h: int) -> float:
    if bottom <= top:
        return 1.0
    overlap = min(bottom, crop_top + crop_h) - max(top, crop_top)
    return max(0.0, overlap) / (bottom - top)


def _shot_ranges(truth: dict[str, Any], count: int) -> list[tuple[int, int]]:
    starts = sorted(int(s["start_frame"]) for s in cast(list[dict[str, Any]], truth["shots"]))
    return [(a, b) for a, b in pairwise([*starts, count]) if b > a]


def _cut_windows(truth: dict[str, Any]) -> list[tuple[int, int]]:
    """Closed frame windows in which a plan boundary counts as finding each true cut."""
    dissolves = {
        int(t["start_frame"]): int(t["end_frame_exclusive"])
        for t in cast(list[dict[str, Any]], truth.get("transitions", []))
    }
    starts = sorted(
        {int(s["start_frame"]) for s in cast(list[dict[str, Any]], truth["shots"])[1:]}
        | set(dissolves)
    )
    return [(s - CUT_TOLERANCE, dissolves.get(s, s + 1) - 1 + CUT_TOLERANCE) for s in starts]


def _rounded(value: Fraction | None) -> float | None:
    return None if value is None else round(float(value), _DIGITS)


def _peak(values: list[Fraction | None]) -> float | None:
    present = [v for v in values if v is not None]
    return _rounded(max(present)) if present else None


def score_tops(
    truth: dict[str, Any],
    tops: Sequence[int],
    boundaries: Sequence[int],
    timestamps: Sequence[Fraction],
    *,
    crop_height: int | None = None,
) -> TruthMetrics:
    """Score per-frame crop tops (display rows) and plan shot starts against the truth."""
    crop_h = int(truth["target"]["crop_height"]) if crop_height is None else crop_height
    frames = cast(list[dict[str, Any]], truth["frames"])
    if len(tops) != len(frames) or len(timestamps) != len(frames):
        raise TruthError(
            f"{len(tops)} crop tops and {len(timestamps)} timestamps for {len(frames)} truth frames"
        )
    height = float(truth["raster"]["height"])
    with_range = in_range = clipped = head_cut = eye_out = 0
    kept: list[float] = []
    for frame, top in zip(frames, tops, strict=True):
        rng = cast(list[float] | None, frame["acceptable_crop_top"])
        if rng is not None:
            with_range += 1
            in_range += rng[0] <= top <= rng[1]
        face_cut = head_was_cut = eye_was_out = False
        for s in cast(list[dict[str, Any]], frame["subjects"]):
            if s["face_visible"] < _MIN_VISIBLE:
                continue
            fb = cast(list[float], s["face_box"]["display"])
            hb = cast(list[float], s["head_box"]["display"])
            f = _kept(max(fb[1], 0.0), min(fb[3], height), top, crop_h)
            h = _kept(max(hb[1], 0.0), min(hb[3], height), top, crop_h)
            face_cut |= f < 1.0
            head_was_cut |= h < 1.0
            for _, eye_y in cast(list[list[float]], s.get("eyes_display", [])):
                if 0.0 <= eye_y < height and not top <= eye_y < top + crop_h:
                    eye_was_out = True
            kept.append(h)
        clipped += face_cut
        head_cut += head_was_cut
        eye_out += eye_was_out

    travel = movements = pairs = still = 0
    speeds: list[Fraction | None] = []
    accels: list[Fraction | None] = []
    jerks: list[Fraction | None] = []
    for start, end in _shot_ranges(truth, len(frames)):
        shot_tops = list(tops[start:end])
        motion = measure_motion(shot_tops, list(timestamps[start:end]), crop_h)
        travel += motion.travel
        speeds.append(motion.peak_speed)
        accels.append(motion.peak_acceleration)
        jerks.append(motion.peak_jerk)
        moving = [b != a for a, b in pairwise(shot_tops)]
        pairs += len(moving)
        still += moving.count(False)
        movements += sum(1 for i, m in enumerate(moving) if m and (i == 0 or not moving[i - 1]))

    windows = _cut_windows(truth)
    missed = sum(not any(lo <= b <= hi for b in boundaries) for lo, hi in windows)
    spurious = sum(not any(lo <= b <= hi for lo, hi in windows) for b in boundaries)
    return TruthMetrics(
        frame_count=len(frames),
        frames_with_range=with_range,
        in_range=in_range,
        face_clipped=clipped,
        head_cut=head_cut,
        eye_out=eye_out,
        head_retention_mean=round(sum(kept) / len(kept), _DIGITS) if kept else 1.0,
        head_retention_worst=round(min(kept), _DIGITS) if kept else 1.0,
        travel=travel,
        stationary_ratio=round(still / pairs, _DIGITS) if pairs else None,
        movements=movements,
        peak_speed=_peak(speeds),
        peak_acceleration=_peak(accels),
        peak_jerk=_peak(jerks),
        plan_shots=len(boundaries) + 1,
        missed_cuts=missed,
        spurious_cuts=spurious,
    )
