"""Check aligned dynamic programming against an exhaustive tiny-grid oracle."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import pairwise, product

import pytest

from facescope.errors import InvalidCandidateError, SolverError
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
from facescope.planner import select_refined_motion
from facescope.solver import solve_refined_candidate, solve_shot_candidate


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


@pytest.mark.parametrize("sar", [F(1), F(2)])
def test_refinement_matches_independent_oracle(sar: F, monkeypatch: pytest.MonkeyPatch) -> None:
    times = (F(0), F(1), F(2), F(5, 2), F(7, 2), F(9, 2))
    geom = SourceGeometry(16 // int(sar), 16, sar, 12, GridSpec(2, 2))
    width = geom.display_width
    regions = tuple(
        ProtectedRegionEvidence(i + 6, track, F(0), F(top), width, F(bottom), F(1, 5), F(1), eye)
        for i, track, top, bottom, eye in (
            (0, 0, 0, 4, None),
            (1, 0, 0, 4, F(2)),
            (2, 0, 0, 4, F(2)),
            (4, 1, 12, 14, F(13)),
            (5, 1, 12, 14, F(13)),
        )
    )
    shot = ShotPlan(
        6,
        12,
        ShotStrategy.DYNAMIC,
        AppliedRect(F(0), F(0), width, F(10)),
        CropReason.MOTION_SELECTED,
        regions,
        applied_tops=(0, 0, 0, 2, 6, 6),
    )
    profile = MotionProfile("refine", F(4, 5), F(1), F(0), F(0), F(0))

    def overlap(p: tuple[int, ...], r: ProtectedRegionEvidence) -> int:
        row = p[r.frame_index - 6]
        return len(set(range(row, row + 10)).intersection(range(int(r.top), int(r.bottom))))

    def score(p: tuple[int, ...]) -> F:
        result = F(0)
        for r in regions:
            row = p[r.frame_index - 6]
            if r.eye_midpoint_y is not None:
                result += r.weight * abs((r.eye_midpoint_y - row) / 10 - r.eye_midpoint_y / 16)
            goal = min(r.top, (r.bottom - r.top) / 3)
            result += r.weight * max(F(0), goal - r.top + row) / 20
        return result

    def motion(p: tuple[int, ...]) -> tuple[int, F, F, F]:
        intervals = [b - a for a, b in pairwise(times)]
        v = [F(b - a, 10) / dt for (a, b), dt in zip(pairwise(p), intervals, strict=True)]
        mids = [(a + b) / 2 for a, b in pairwise(intervals)]
        a = [(w - u) / dt for (u, w), dt in zip(pairwise(v), mids, strict=True)]
        j = [
            (w - u) / ((dt + ds) / 2)
            for (u, w), (dt, ds) in zip(pairwise(a), pairwise(mids), strict=True)
        ]
        return (
            sum(abs(y - x) for x, y in pairwise(p)),
            max(map(abs, v)),
            max(map(abs, a)),
            max(map(abs, j)),
        )

    def feasible(p: tuple[int, ...]) -> bool:
        return all(overlap(p, r) >= overlap(shot.applied_tops, r) for r in regions) and (
            motion(p)[1] <= profile.max_speed and motion(p)[2] <= profile.max_acceleration
        )

    candidate = solve_refined_candidate(shot, geom, times, profile)
    assert candidate is not None
    assert feasible(candidate)
    assert score(candidate) == min(
        score(p) for p in product((0, 2, 4, 6), repeat=len(times)) if feasible(p)
    )
    assert score(candidate) < score(shot.applied_tops)
    assert solve_refined_candidate(shot, geom, times, profile) == candidate
    selected = select_refined_motion(shot, candidate, geom, times, profile)
    assert selected.applied_tops == candidate
    assert (
        selected.crop == shot.crop
        and selected.start_frame == 6
        and selected.end_frame_exclusive == 12
    )
    actual = measure_motion(candidate, times, 10)
    assert (actual.travel, actual.peak_speed, actual.peak_acceleration, actual.peak_jerk) == motion(
        candidate
    )
    assert select_refined_motion(shot, shot.applied_tops, geom, times, profile) is shot
    no_eyes = replace(
        shot, protected_regions=tuple(replace(r, eye_midpoint_y=None) for r in regions)
    )
    assert select_refined_motion(no_eyes, candidate, geom, times, profile) is no_eyes
    with pytest.raises(InvalidCandidateError, match="worsens retention"):
        select_refined_motion(shot, (2, *candidate[1:]), geom, times, profile)
    with pytest.raises(InvalidCandidateError, match="speed limit"):
        select_refined_motion(shot, (0, 0, 0, 6, 6, 6), geom, times, profile)
    with pytest.raises(InvalidCandidateError, match="acceleration limit"):
        select_refined_motion(
            shot, candidate, geom, times, replace(profile, max_acceleration=F(1, 100))
        )
    with pytest.raises(InvalidCandidateError, match="motion selection"):
        select_refined_motion(shot, (4,) * len(times), geom, times, profile)
    with pytest.raises(SolverError, match="timestamps"):
        solve_refined_candidate(shot, geom, (F(0),) * len(times), profile)
    for budget in (
        "_MAX_REFINEMENT_BACKPOINTERS",
        "_MAX_REFINEMENT_TRANSITIONS",
        "_MAX_REFINEMENT_SCORE_WORK",
    ):
        with monkeypatch.context() as patch:
            patch.setattr(f"facescope.solver.{budget}", 1)
            assert solve_refined_candidate(shot, geom, times, profile) is None
