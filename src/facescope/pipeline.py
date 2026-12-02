"""End-to-end offline video planning pipeline connecting inspection, analysis, and static crop."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import cast

from facescope._limits import check_media_raster
from facescope.analysis import (
    YUNET_MODEL_SHA256,
    CutDetector,
    FaceDetector,
    TrackingConfig,
    analyze_video,
)
from facescope.errors import InvalidCandidateError, PlanValidationError, SolverError
from facescope.geometry import output_pixel_format, select_output_raster
from facescope.inspection import InspectedSource, inspect_mkv_source
from facescope.motion import DEFAULT_MOTION_PROFILE, MotionProfile
from facescope.plan import (
    CropPlan,
    CropReason,
    GridSpec,
    PlanningPolicy,
    RefinementReason,
    ShotPlan,
    ShotStrategy,
    validate_crop_plan,
)
from facescope.planner import (
    COMPOSITION_PROFILE_ID,
    FaceObservation,
    ImportanceWeights,
    can_consider_motion,
    plan_static_shots,
    refine_fixed_shot,
    select_applied_shot,
    select_refined_motion,
)
from facescope.progress import ExecutionControl, ProgressEvent, ProgressStage
from facescope.solver import solve_refined_candidate, solve_shot_candidate

REFINEMENT_PROFILE_ID = "moving-composition-trial-v1"


@dataclass(frozen=True, slots=True)
class PlanningResult:
    """Result of end-to-end planning for one MKV source."""

    plan: CropPlan
    inspected: InspectedSource
    analysis_seconds: float
    planning_seconds: float


def _apply_motion(
    static: CropPlan,
    inspected: InspectedSource,
    profile: MotionProfile,
    *,
    strict: bool,
    check: Callable[[], None] | None,
) -> CropPlan:
    shots: list[ShotPlan] = []
    for shot in static.shots:
        if check is not None:
            check()
        if not can_consider_motion(shot):
            shots.append(shot)
            continue
        timestamps = inspected.frame_pts_times[shot.start_frame : shot.end_frame_exclusive]
        try:
            candidate = solve_shot_candidate(shot, static.source_geometry, timestamps, profile)
            applied = select_applied_shot(
                shot,
                candidate,
                source_geometry=static.source_geometry,
                shot_timestamps=timestamps,
                max_speed=profile.max_speed,
                max_acceleration=profile.max_acceleration,
            )
        except (SolverError, InvalidCandidateError) as exc:
            if strict:
                raise
            reason = (
                CropReason.SOLVER_FAILED
                if isinstance(exc, SolverError)
                else CropReason.INVALID_CANDIDATE
            )
            applied = replace(shot, reason=reason)
        shots.append(applied)
    plan = replace(
        static, shots=tuple(shots), policy=PlanningPolicy.AUTO, profile_id=profile.profile_id
    )
    validate_crop_plan(plan)
    return plan


def _attach_eyes(
    baseline: CropPlan, observations: Sequence[FaceObservation], *, fixed: bool
) -> CropPlan:
    eye_heights = {
        (obs.frame_index, obs.track_id): (obs.eyes[0][1] + obs.eyes[1][1]) / 2
        for obs in observations
        if obs.eyes is not None
    }
    shots = tuple(
        replace(
            shot,
            protected_regions=tuple(
                replace(
                    region, eye_midpoint_y=eye_heights.get((region.frame_index, region.track_id))
                )
                for region in shot.protected_regions
            ),
        )
        if fixed or shot.strategy == ShotStrategy.DYNAMIC
        else shot
        for shot in baseline.shots
    )
    return replace(baseline, shots=shots)


def _apply_refinement(
    baseline: CropPlan,
    inspected: InspectedSource,
    profile: MotionProfile,
    *,
    strict: bool,
    check: Callable[[], None] | None,
) -> CropPlan:
    shots: list[ShotPlan] = []
    geom = baseline.source_geometry
    for shot in baseline.shots:
        if check is not None:
            check()
        if shot.strategy != ShotStrategy.DYNAMIC:
            shots.append(shot)
            continue
        selected = shot
        if not any(reg.eye_midpoint_y is not None for reg in shot.protected_regions):
            reason = RefinementReason.NO_USABLE_EYES
        else:
            times = inspected.frame_pts_times[shot.start_frame : shot.end_frame_exclusive]
            try:
                rows = solve_refined_candidate(shot, geom, times, profile)
                if rows is None:
                    reason = RefinementReason.BUDGET_EXHAUSTED
                else:
                    selected = select_refined_motion(shot, rows, geom, times, profile)
                    reason = (
                        RefinementReason.NO_IMPROVEMENT
                        if selected is shot
                        else RefinementReason.ADJUSTED
                    )
            except (SolverError, InvalidCandidateError) as exc:
                if strict:
                    raise
                reason = (
                    RefinementReason.SOLVER_FAILED
                    if isinstance(exc, SolverError)
                    else RefinementReason.INVALID_CANDIDATE
                )
        shots.append(
            replace(
                selected,
                refinement_reason=reason,
                original_motion_tops=shot.applied_tops
                if reason == RefinementReason.ADJUSTED
                else (),
            )
        )
    return replace(baseline, shots=tuple(shots), refinement_profile_id=REFINEMENT_PROFILE_ID)


def plan_video(
    source_path: str | os.PathLike[str],
    *,
    target_dar: Fraction = Fraction(16, 9),
    output_grid: GridSpec | None = None,
    model_path: str | os.PathLike[str] | None = None,
    face_detector: FaceDetector | None = None,
    cut_detector: CutDetector | None = None,
    canvas_size: tuple[int, int] | None = None,
    tracking_config: TrackingConfig | None = None,
    importance_weights: ImportanceWeights | None = None,
    expected_model_sha256: str | None = YUNET_MODEL_SHA256,
    policy: PlanningPolicy = PlanningPolicy.STATIC_ONLY,
    motion_profile: MotionProfile | None = None,
    strict: bool = False,
    composition: bool = False,
    refine_motion: bool = False,
    progress: Callable[[ProgressEvent], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> PlanningResult:
    """Analyze media once and plan. Strict mode raises on optimization failures only."""
    if not isinstance(cast(object, policy), PlanningPolicy):
        raise PlanValidationError("policy must be a PlanningPolicy")
    if policy == PlanningPolicy.AUTO:
        if motion_profile is None:
            motion_profile = DEFAULT_MOTION_PROFILE
        elif not isinstance(cast(object, motion_profile), MotionProfile):
            raise PlanValidationError("motion_profile must be a MotionProfile")
    elif motion_profile is not None:
        raise PlanValidationError("motion_profile must be omitted for static-only planning")
    if not isinstance(cast(object, strict), bool):
        raise PlanValidationError("strict must be a bool")
    if not isinstance(cast(object, composition), bool):
        raise PlanValidationError("composition must be a bool")
    if not isinstance(cast(object, refine_motion), bool):
        raise PlanValidationError("refine_motion must be a bool")
    if refine_motion and policy != PlanningPolicy.AUTO:
        raise PlanValidationError("refine_motion requires AUTO policy")
    resolved_grid = GridSpec(x_step=2, y_step=2) if output_grid is None else output_grid
    output_pixel_format(resolved_grid)
    control = ExecutionControl(progress, cancel)
    control.report(ProgressEvent(ProgressStage.PROBING))
    check = None if cancel is None else control.check
    inspected = inspect_mkv_source(source_path, check=check)
    target = select_output_raster(inspected.source_geometry, target_dar, resolved_grid)
    check_media_raster(
        target.output_width, target.output_height, label="Output raster", error=PlanValidationError
    )

    control.report(ProgressEvent(ProgressStage.PLANNING, 0, inspected.source_geometry.frame_count))
    started = time.perf_counter()
    shot_ranges, observations = analyze_video(
        inspected,
        face_detector=face_detector,
        model_path=model_path,
        cut_detector=cut_detector,
        canvas_size=canvas_size,
        tracking_config=tracking_config,
        expected_model_sha256=expected_model_sha256,
        control=control if progress is not None or cancel is not None else None,
    )
    analysis_seconds = time.perf_counter() - started

    started = time.perf_counter()
    plan = plan_static_shots(
        source=inspected.source_identity,
        stream=inspected.stream_identity,
        source_geometry=inspected.source_geometry,
        target_dar=target_dar,
        output_grid=resolved_grid,
        shot_ranges=shot_ranges,
        observations=observations,
        weights=importance_weights,
        check=check,
    )
    if motion_profile is not None:
        plan = _apply_motion(plan, inspected, motion_profile, strict=strict, check=check)
    if composition or refine_motion:
        plan = _attach_eyes(plan, observations, fixed=composition)
    if composition:
        plan = replace(
            plan,
            shots=tuple(refine_fixed_shot(shot, plan.source_geometry) for shot in plan.shots),
            composition_profile_id=COMPOSITION_PROFILE_ID,
        )
    if refine_motion and motion_profile is not None:
        plan = _apply_refinement(plan, inspected, motion_profile, strict=strict, check=check)
    control.check()
    validate_crop_plan(plan)
    control.check()
    return PlanningResult(
        plan=plan,
        inspected=inspected,
        analysis_seconds=analysis_seconds,
        planning_seconds=time.perf_counter() - started,
    )
