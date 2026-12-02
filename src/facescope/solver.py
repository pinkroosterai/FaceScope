"""Whole-shot L1 optimization by dynamic programming on the aligned row grid."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from fractions import Fraction
from itertools import pairwise
from math import ceil, floor

import numpy as np
from numpy.typing import NDArray

from facescope.errors import SolverError
from facescope.motion import MotionProfile
from facescope.plan import ProtectedRegionEvidence, ShotPlan, SourceGeometry
from facescope.planner import composition_loss

# Bound memory and work on pathological combinations of grid, timing and speed.
_MAX_BACKPOINTERS = 24_000_000  # 96 MB of int32 backpointers
_MAX_TRANSITION_ROWS = 100_000_000


def _shift_slices(width: int, step: int) -> tuple[slice, slice]:
    start, stop = max(0, step), width + min(0, step)
    return slice(start, stop), slice(start - step, stop - step)


def _face_losses(
    shot: ShotPlan,
    count: int,
    width: int,
    step: int,
    height: int,
) -> NDArray[np.float64]:
    rows = np.arange(width, dtype=np.float64) * step
    losses = np.zeros((count, width), dtype=np.float64)
    for box in shot.protected_regions:
        # Weighted edge overflow is a surrogate and can exceed 100% for disjoint boxes.
        loss = np.maximum(0, rows - float(box.top))
        loss += np.maximum(0, float(box.bottom - height) - rows)
        losses[box.frame_index - shot.start_frame] += loss * float(
            box.weight / (box.bottom - box.top)
        )
    return losses


def solve_shot_candidate(
    static: ShotPlan,
    geometry: SourceGeometry,
    timestamps: Sequence[Fraction],
    profile: MotionProfile,
) -> tuple[int, ...]:
    """Minimize weighted overflow and L1 motion costs on one validated shot's frames."""
    count = len(timestamps)
    height, step = int(static.crop.height), geometry.grid.y_step
    width = (geometry.stored_height - height) // step + 1
    intervals = [b - a for a, b in pairwise(timestamps)]
    if not intervals or any(dt <= 0 for dt in intervals):
        raise SolverError(
            "Candidate generation requires multiple increasing presentation timestamps"
        )
    distance = Fraction(step, height)
    bounds = [min(width - 1, int(profile.max_speed * dt / distance)) for dt in intervals]
    offset = max(bounds)
    axis = 2 * offset + 1
    if (
        count * width * axis**2 > _MAX_BACKPOINTERS
        or count * width * axis**3 > _MAX_TRANSITION_ROWS
    ):
        raise SolverError("Motion solver grid exceeds its resource limits")
    moves = [range(-limit, limit + 1) for limit in bounds]
    velocities = [
        {delta: delta * distance / dt for delta in deltas}
        for dt, deltas in zip(intervals, moves, strict=True)
    ]
    midpoint_intervals = [(a + b) / 2 for a, b in pairwise(intervals)]
    losses = _face_losses(static, count, width, step, height)
    # The next jerk penalty needs only the two most recent steps and current row.
    previous = np.full((width, axis, axis), np.inf, dtype=np.float64)
    back = np.full((count, width, axis, axis), -1, dtype=np.int32)
    for d in moves[0]:
        dst, src = _shift_slices(width, d)
        previous[dst, d + offset, offset] = (
            losses[0, src] + losses[1, dst] + float(profile.travel_penalty * abs(d) * distance)
        )

    for i in range(1, count - 1):
        current = np.full_like(previous, np.inf)
        for d in moves[i]:
            dst, src = _shift_slices(width, d)
            v = velocities[i][d]
            for b in moves[i - 1]:
                prior_v = velocities[i - 1][b]
                dv = v - prior_v
                accel = dv / midpoint_intervals[i - 1]
                if abs(accel) > profile.max_acceleration:
                    continue
                cost = float(
                    profile.travel_penalty * abs(d) * distance
                    + profile.acceleration_penalty * abs(dv)
                )
                best = current[dst, d + offset, b + offset]
                parents = back[i + 1, dst, d + offset, b + offset]
                for c in moves[i - 2] if i >= 2 else (0,):
                    jerk_cost = 0.0
                    if i >= 2:
                        prior_accel = (prior_v - velocities[i - 2][c]) / midpoint_intervals[i - 2]
                        jerk_cost = float(profile.jerk_penalty * abs(accel - prior_accel))
                    proposal = previous[src, b + offset, c + offset] + losses[i + 1, dst]
                    proposal += cost + jerk_cost
                    # Preserve the first parent on exact ties, in ascending step order.
                    improves = proposal < best
                    best[improves] = proposal[improves]
                    parents[improves] = c + offset
        previous = current

    row, d, b = map(int, np.unravel_index(previous.argmin(), previous.shape))
    if not np.isfinite(previous[row, d, b]):
        raise SolverError("Motion solver returned no finite path")
    tops = [row * step]
    for frame in range(count - 1, 0, -1):
        parent = int(back[frame, row, d, b])
        row -= d - offset
        tops.append(row * step)
        d, b = b, parent
    return tuple(reversed(tops))


_MAX_REFINEMENT_BACKPOINTERS = 2_000_000
_MAX_REFINEMENT_TRANSITIONS = 12_000_000
_MAX_REFINEMENT_SCORE_WORK = 250_000


def solve_refined_candidate(
    shot: ShotPlan,
    geometry: SourceGeometry,
    timestamps: Sequence[Fraction],
    profile: MotionProfile,
) -> tuple[int, ...] | None:
    """Search composition on the protected moving grid; None means the budget is exceeded."""
    count = len(timestamps)
    height, step = int(shot.crop.height), geometry.grid.y_step
    width = (geometry.stored_height - height) // step + 1
    if count < 2 or count != len(shot.applied_tops):
        raise SolverError("Refinement requires one timestamp and baseline row per shot frame")
    if (count + len(shot.protected_regions)) * width > _MAX_REFINEMENT_SCORE_WORK:
        return None
    intervals = [b - a for a, b in pairwise(timestamps)]
    if any(dt <= 0 for dt in intervals):
        raise SolverError("Refinement timestamps must strictly increase")
    distance = Fraction(step, height)
    bounds = [min(width - 1, int(profile.max_speed * dt / distance)) for dt in intervals]
    offset = max(bounds)
    axis = 2 * offset + 1
    if (
        count * width * axis > _MAX_REFINEMENT_BACKPOINTERS
        or count * width * axis**2 > _MAX_REFINEMENT_TRANSITIONS
    ):
        return None

    regions: dict[int, list[ProtectedRegionEvidence]] = defaultdict(list)
    for box in shot.protected_regions:
        regions[box.frame_index - shot.start_frame].append(box)

    def losses(frame: int) -> NDArray[np.float64]:
        original = shot.applied_tops[frame]
        low, high = 0, width - 1
        boxes = regions[frame]
        for box in boxes:
            overlap = min(box.bottom, original + height) - max(box.top, original)
            if overlap > 0:
                low = max(low, ceil((box.top + overlap - height) / step))
                high = min(high, floor((box.bottom - overlap) / step))
        row_costs = np.full(width, np.inf, dtype=np.float64)
        for row in range(low, high + 1):
            row_costs[row] = float(
                composition_loss(boxes, row * step, height, geometry.stored_height)
            )
        return row_costs

    initial, second = losses(0), losses(1)
    previous = np.full((width, axis), np.inf, dtype=np.float64)
    back = np.full((count, width, axis), -1, dtype=np.int32)
    for delta in range(-bounds[0], bounds[0] + 1):
        dst, src = _shift_slices(width, delta)
        previous[dst, delta + offset] = initial[src] + second[dst]

    for frame in range(2, count):
        costs = losses(frame)
        current = np.full_like(previous, np.inf)
        dt, previous_dt = intervals[frame - 1], intervals[frame - 2]
        delta_v_limit = profile.max_acceleration * (dt + previous_dt) / 2
        for delta in range(-bounds[frame - 1], bounds[frame - 1] + 1):
            dst, src = _shift_slices(width, delta)
            velocity = delta * distance / dt
            best = current[dst, delta + offset]
            parents = back[frame, dst, delta + offset]
            for prior in range(-bounds[frame - 2], bounds[frame - 2] + 1):
                if abs(velocity - prior * distance / previous_dt) > delta_v_limit:
                    continue
                proposal = previous[src, prior + offset] + costs[dst]
                improves = proposal < best
                best[improves] = proposal[improves]
                parents[improves] = prior + offset
        previous = current

    row, move = map(int, np.unravel_index(previous.argmin(), previous.shape))
    if not np.isfinite(previous[row, move]):
        raise SolverError("Refinement returned no finite path despite a feasible baseline")
    tops = [row * step]
    for frame in range(count - 1, 0, -1):
        parent = int(back[frame, row, move])
        row -= move - offset
        tops.append(row * step)
        if frame > 1 and parent < 0:
            raise SolverError("Refinement returned an incomplete path")
        move = parent
    return tuple(reversed(tops))
