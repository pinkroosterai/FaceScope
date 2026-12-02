"""Check aligned dynamic programming against an exhaustive tiny-grid oracle."""

from fractions import Fraction as F
from itertools import pairwise, product

import pytest

from facescope.errors import SolverError
from facescope.motion import MotionProfile, measure_motion
from facescope.plan import (
    AppliedRect,
    CropReason,
    GridSpec,
    ProtectedRegionEvidence,
    ShotPlan,
    ShotStrategy,
    SourceGeometry,
)
from facescope.solver import solve_shot_candidate


@pytest.mark.parametrize("points", [(0, 1, 2, 4, 5), (0, 2, 3, 5, 6), (0, 1)])
def test_grid_solver_matches_exhaustive_objective(points: tuple[int, ...]) -> None:
    times = tuple(F(t, 3) for t in points)
    geom = SourceGeometry(10, 12, F(1), len(times), GridSpec(2, 2))
    boxes = tuple(
        ProtectedRegionEvidence(i + 10, 1, F(0), F(top), F(10), F(top + 6), F(i + 1), F(1))
        for i, top in enumerate((0, 2, 0, 6, 6)[: len(times)])
        if i != 2
    )
    shot = ShotPlan(
        10,
        10 + len(times),
        ShotStrategy.STATIC,
        AppliedRect(F(0), F(2), F(10), F(10)),
        CropReason.INFEASIBLE_BEST_RETENTION,
        boxes,
    )
    profile = MotionProfile("oracle", F(1), F(3), F(1, 20), F(1, 10), F(1, 50))

    def objective(tops: tuple[int, ...]) -> F:
        loss = sum(
            (
                b.weight
                * (
                    max(F(0), tops[b.frame_index - 10] - b.top)
                    + max(F(0), b.bottom - tops[b.frame_index - 10] - 8)
                )
                / 6
                for b in boxes
            ),
            F(0),
        )
        velocities = [
            F(b - a, 8) / (tb - ta)
            for (a, b), (ta, tb) in zip(
                pairwise(tops),
                pairwise(times),
                strict=True,
            )
        ]
        accelerations = [
            (b - a) / ((times[i + 2] - times[i]) / 2)
            for i, (a, b) in enumerate(pairwise(velocities))
        ]
        return (
            loss
            + profile.travel_penalty * sum(F(abs(b - a), 8) for a, b in pairwise(tops))
            + profile.acceleration_penalty * sum(abs(b - a) for a, b in pairwise(velocities))
            + profile.jerk_penalty * sum(abs(b - a) for a, b in pairwise(accelerations))
        )

    def feasible(tops: tuple[int, ...]) -> bool:
        motion = measure_motion(tops, times, 8)
        return (motion.peak_speed or 0) <= profile.max_speed and (
            motion.peak_acceleration or 0
        ) <= profile.max_acceleration

    solved = solve_shot_candidate(shot, geom, times, profile)
    assert feasible(solved)
    assert objective(solved) == min(
        objective(p) for p in product((0, 2, 4), repeat=len(times)) if feasible(p)
    )
    assert solve_shot_candidate(shot, geom, times, profile) == solved


def test_tied_holds_and_resource_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    times = (F(0), F(1), F(2))
    geom = SourceGeometry(10, 12, F(1), 3, GridSpec(2, 2))
    shot = ShotPlan(
        0,
        3,
        ShotStrategy.STATIC,
        AppliedRect(F(0), F(2), F(10), F(10)),
        CropReason.CENTERED_NO_FACES,
    )
    profile = MotionProfile("tie", F(1), F(1), F(1), F(1), F(1))
    assert solve_shot_candidate(shot, geom, times, profile) == (0, 0, 0)
    monkeypatch.setattr("facescope.solver._MAX_BACKPOINTERS", 1)
    with pytest.raises(SolverError, match="resource limits"):
        solve_shot_candidate(shot, geom, times, profile)
