"""Fixed headroom selection and replay from the saved evidence."""

import subprocess
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path

import pytest
from numpy import uint8
from numpy.typing import NDArray

from facescope import (
    CompositionReason,
    CropPlan,
    CropReason,
    FaceObservation,
    GridSpec,
    PlanningPolicy,
    PlanValidationError,
    RawDetection,
    SourceGeometry,
    SourceIdentity,
    StreamIdentity,
    dump_plan_json,
    load_plan_json,
    plan_static_shot,
    plan_video,
    replay_crop_plan,
    review_headroom,
    select_output_raster,
)
from facescope.headroom import refine_headroom_shot
from facescope.plan import (
    PLAN_SCHEMA_VERSION,
    STATIC_HEADROOM_PROFILE_ID,
    STATIC_HEADROOM_V1_PROFILE_ID,
)


def _observed(top: F, bottom: F, track: int = 0) -> FaceObservation:
    return FaceObservation(0, track, F(16), top, F(40), bottom, F(1))


def _plan(
    observations: tuple[FaceObservation, ...], eyes: tuple[F | None, ...], *, sar: F = F(1)
) -> CropPlan:
    geometry = SourceGeometry(int(640 / sar), 480, sar, 1, GridSpec(2, 2))
    target = select_output_raster(geometry, F(16, 9), GridSpec(2, 2))
    shot = plan_static_shot(
        start_frame=0,
        end_frame_exclusive=1,
        source_geometry=geometry,
        target=target,
        observations=observations,
    )
    shot = replace(
        shot,
        protected_regions=tuple(
            replace(region, eye_midpoint_y=eye)
            for region, eye in zip(shot.protected_regions, eyes, strict=True)
        ),
    )
    return CropPlan(
        PLAN_SCHEMA_VERSION,
        SourceIdentity("sha256:" + "a" * 64, 1),
        StreamIdentity(0, "ffv1"),
        geometry,
        target,
        (refine_headroom_shot(shot, geometry),),
        composition_profile_id=STATIC_HEADROOM_PROFILE_ID,
    )


@pytest.mark.parametrize("sar", [F(1), F(2)])
def test_headroom_retains_a_high_head_for_both_sars(sar: F) -> None:
    plan = _plan((_observed(F(70), F(162)),), (F(99),), sar=sar)
    (decision,) = review_headroom(plan)
    assert decision.face_feasible and decision.head_feasible
    assert decision.estimated_observations == 1
    assert decision.selected_top == 0 < decision.baseline_top
    assert decision.baseline.weighted_head_loss > decision.selected.weighted_head_loss == 0
    assert decision.selected.worst_face_loss == decision.selected.eyes_out == 0
    restored = load_plan_json(dump_plan_json(plan))
    assert restored == plan
    assert review_headroom(restored) == (decision,)
    assert _plan((_observed(F(70), F(162)),), (F(99),), sar=sar) == plan


def test_source_clipped_head_asks_for_no_offscreen_clearance() -> None:
    (decision,) = review_headroom(_plan((_observed(F(5), F(230)),), (F(65),)))
    assert decision.selected_top == 0
    assert decision.head_feasible
    assert decision.selected.weighted_head_loss == decision.selected.clearance_loss == 0


def test_missing_eyes_leave_face_only_and_empty_shot_stays_centered() -> None:
    (fallback,) = review_headroom(_plan((_observed(F(18), F(86)),), (None,)))
    assert fallback.head_feasible is None and fallback.estimated_observations == 0
    assert fallback.selected.weighted_head_loss == fallback.selected.worst_face_loss == 0
    (empty,) = review_headroom(_plan((), ()))
    assert empty.selected_top == empty.baseline_top == 60


def test_head_infeasibility_does_not_override_observed_face_feasibility() -> None:
    plan = _plan((_observed(F(42), F(128)), _observed(F(300), F(386), 1)), (F(81), F(332)))
    (decision,) = review_headroom(plan)
    assert decision.face_feasible and decision.head_feasible is False
    assert decision.selected_top == 26
    assert decision.selected.weighted_head_loss > 0
    assert decision.selected.worst_face_loss == decision.selected.eyes_out == 0


def test_grid_infeasibility_and_compromise() -> None:
    # The only continuous top retaining both boxes is 11, off the 2-row grid.
    plan = _plan((_observed(F(11), F(70)), _observed(F(300), F(371), 1)), (F(40), F(330)))
    (decision,) = review_headroom(plan)
    assert plan.shots[0].reason == CropReason.INFEASIBLE_BEST_RETENTION
    assert not decision.face_feasible and not decision.head_feasible
    assert decision.selected_top == 10  # 1/71 lost, versus 1/59 at row 12
    assert decision.selected.eyes_out == 0
    assert decision.selected.worst_face_loss == F(1, 71)


@pytest.mark.parametrize(
    ("boxes", "eyes", "baseline", "unguarded"),
    [
        (((40, 120), (350, 435)), (60, 384), 40, 56),  # upper crop edge
        (((45, 130), (360, 440)), (96, 420), 80, 64),  # lower crop edge
    ],
)
def test_infeasible_compromise_does_not_add_edge_risk(
    boxes: tuple[tuple[int, int], ...], eyes: tuple[int, ...], baseline: int, unguarded: int
) -> None:
    observations = tuple(_observed(F(top), F(bottom), i) for i, (top, bottom) in enumerate(boxes))
    plan = _plan(observations, tuple(map(F, eyes)))
    (decision,) = review_headroom(plan)
    assert not decision.face_feasible
    assert decision.selected_top == decision.baseline_top == baseline
    assert decision.eye_edge_guard_applied
    assert decision.selected.eyes_out == decision.selected.eyes_near_edge == 0
    assert review_headroom(load_plan_json(dump_plan_json(plan))) == (decision,)
    assert _plan(observations, tuple(map(F, eyes))) == plan

    legacy = replace(
        plan,
        shots=(
            replace(
                plan.shots[0], composed_top=unguarded, composition_reason=CompositionReason.ADJUSTED
            ),
        ),
        composition_profile_id=STATIC_HEADROOM_V1_PROFILE_ID,
    )
    (old,) = review_headroom(load_plan_json(dump_plan_json(legacy)))
    assert old.selected_top == unguarded
    assert old.selected.eyes_out == 0
    assert old.selected.eyes_near_edge is None
    assert not old.eye_edge_guard_applied
    (edge,) = review_headroom(replace(legacy, composition_profile_id=STATIC_HEADROOM_PROFILE_ID))
    assert edge.selected.eyes_near_edge == 1
    assert edge.selected.worst_face_loss < decision.selected.worst_face_loss


@pytest.mark.parametrize("eye", [F(80), None])
def test_infeasible_compromise_keeps_gain_if_eye_is_clear_or_missing(eye: F | None) -> None:
    (decision,) = review_headroom(
        _plan((_observed(F(40), F(120)), _observed(F(350), F(435), 1)), (eye, F(384)))
    )
    assert decision.selected_top == 56 != decision.baseline_top
    assert decision.selected.eyes_out == decision.selected.eyes_near_edge == 0
    assert not decision.eye_edge_guard_applied


def test_edge_guard_cannot_sacrifice_an_observed_eye_for_uncertainty() -> None:
    (decision,) = review_headroom(
        _plan((_observed(F(45), F(126)), _observed(F(350), F(433), 1)), (F(62), F(414)))
    )
    assert decision.baseline.eyes_out == 1 and decision.selected.eyes_out == 0
    assert decision.selected.eyes_near_edge == 2
    assert not decision.eye_edge_guard_applied


@pytest.mark.parametrize("kwargs", [{"policy": PlanningPolicy.AUTO}, {"composition": True}])
def test_headroom_rejects_other_profiles(kwargs: dict[str, PlanningPolicy | bool]) -> None:
    # Runtime deliberately accepts **kwargs here to exercise public validation.
    with pytest.raises(PlanValidationError, match="requires static-only"):
        plan_video("not-inspected.mkv", static_headroom=True, **kwargs)  # pyright: ignore[reportArgumentType]


class _HighDetector:
    input_size = (128, 128)

    def detect(self, canvas_bgr: NDArray[uint8]) -> list[RawDetection]:
        return [RawDetection(32, 24, 72, 48, 0.99, eyes=((42, 30), (60, 30)))]


def test_saved_profile_replays_with_stationary_crop(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=128x128:r=25",
            "-frames:v",
            "6",
            "-c:v",
            "ffv1",
            str(source),
        ],
        check=True,
    )
    first = plan_video(source, face_detector=_HighDetector(), static_headroom=True).plan
    saved = load_plan_json(dump_plan_json(first))
    assert saved == first
    assert len({saved.crop_at_frame(i).top for i in range(6)}) == 1
    assert review_headroom(saved)[0].estimated_observations == 6
    result = replay_crop_plan(saved, source, tmp_path / "wide.mkv")
    assert result.verification is not None and result.verification.passed
