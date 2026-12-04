"""End-to-end offline video planning pipeline connecting inspection, analysis, and static crop."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import cast

import numpy as np
from numpy.typing import NDArray

from facescope._limits import check_media_raster
from facescope._normalization import normalized_media
from facescope.analysis import (
    YUNET_MODEL_SHA256,
    CutDetector,
    FaceDetector,
    TrackingConfig,
    _iter_analyzed_shots,  # pyright: ignore[reportPrivateUsage]
    analyze_frame_shots,
)
from facescope.errors import InvalidCandidateError, PlanValidationError, SolverError
from facescope.geometry import output_pixel_format, select_output_raster
from facescope.handoff import FrameCropPlan, PlanningClip
from facescope.headroom import refine_headroom_shot
from facescope.inspection import InspectedSource, detect_active_columns, inspect_standalone_source
from facescope.motion import DEFAULT_MOTION_PROFILE, MotionProfile
from facescope.plan import (
    ACTIVE_BOUNDS_SCHEMA_VERSION,
    PLAN_SCHEMA_VERSION,
    STATIC_HEADROOM_PROFILE_ID,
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
    plan_static_shot,
    refine_fixed_shot,
    select_applied_shot,
    select_refined_motion,
)
from facescope.progress import ExecutionControl, ProgressEvent, ProgressStage
from facescope.solver import solve_refined_candidate, solve_shot_candidate

REFINEMENT_PROFILE_ID = "moving-composition-trial-v1"
_SHOT_ANALYSIS_WINDOW = 3600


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
        if shot.end_frame_exclusive - shot.start_frame > _SHOT_ANALYSIS_WINDOW:
            shots.append(replace(shot, reason=CropReason.ANALYSIS_WINDOW_EXCEEDED))
            continue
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
    return replace(
        static, shots=tuple(shots), policy=PlanningPolicy.AUTO, profile_id=profile.profile_id
    )


def _attach_eyes(shot: ShotPlan, observations: Sequence[FaceObservation]) -> ShotPlan:
    eye_heights = {
        (obs.frame_index, obs.track_id): (obs.eyes[0][1] + obs.eyes[1][1]) / 2
        for obs in observations
        if obs.eyes is not None
    }
    return replace(
        shot,
        protected_regions=tuple(
            replace(region, eye_midpoint_y=eye_heights.get((region.frame_index, region.track_id)))
            for region in shot.protected_regions
        ),
    )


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


def plan_frames(
    frames: Iterable[NDArray[np.uint8]],
    *,
    clip: PlanningClip,
    target_dar: Fraction = Fraction(16, 9),
    model_path: str | os.PathLike[str] | None = None,
    face_detector: FaceDetector | None = None,
    cut_detector: CutDetector | None = None,
    canvas_size: tuple[int, int] | None = None,
    tracking_config: TrackingConfig | None = None,
    importance_weights: ImportanceWeights | None = None,
    expected_model_sha256: str | None = YUNET_MODEL_SHA256,
    progress: Callable[[ProgressEvent], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> FrameCropPlan:
    """Plan static per-shot crops from adapter-certified, presentation-ordered BGR arrays.

    The caller owns the iterable and verifies progressive CFR, cleaned-clip facts and
    identity. FaceScope checks array shapes, dtype and exact count, but cannot infer
    timestamps, scan mode or chroma layout of the cleanup graph from BGR pixels.
    """
    control = ExecutionControl(progress, cancel)
    control.check()
    clip.validate()
    geometry = clip.geometry
    target = select_output_raster(geometry, target_dar, geometry.grid)
    check_media_raster(
        target.output_width, target.output_height, label="Output raster", error=PlanValidationError
    )
    control.report(ProgressEvent(ProgressStage.PLANNING, 0, clip.frame_count))
    analyzed = analyze_frame_shots(
        frames,
        geometry=geometry,
        frame_rate=clip.frame_rate,
        face_detector=face_detector,
        model_path=model_path,
        cut_detector=cut_detector,
        canvas_size=canvas_size,
        tracking_config=tracking_config,
        expected_model_sha256=expected_model_sha256,
        control=control if progress is not None or cancel is not None else None,
        analysis_window=_SHOT_ANALYSIS_WINDOW,
    )
    shots: list[ShotPlan] = []
    with closing(analyzed):
        for start, end, observations in analyzed:
            shots.append(
                plan_static_shot(
                    start_frame=start,
                    end_frame_exclusive=end,
                    source_geometry=geometry,
                    target=target,
                    observations=observations,
                    weights=importance_weights,
                )
            )
    control.check()
    return FrameCropPlan(clip, target, tuple(shots))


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
    static_headroom: bool = False,
    refine_motion: bool = False,
    detect_pillarbox: bool = False,
    max_frames: int | None = None,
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
    if not isinstance(cast(object, static_headroom), bool):
        raise PlanValidationError("static_headroom must be a bool")
    if static_headroom and (policy != PlanningPolicy.STATIC_ONLY or composition):
        raise PlanValidationError(
            "static_headroom requires static-only planning without composition"
        )
    if not isinstance(cast(object, refine_motion), bool):
        raise PlanValidationError("refine_motion must be a bool")
    if refine_motion and policy != PlanningPolicy.AUTO:
        raise PlanValidationError("refine_motion requires AUTO policy")
    if not isinstance(cast(object, detect_pillarbox), bool):
        raise PlanValidationError("detect_pillarbox must be a bool")
    resolved_grid = GridSpec(x_step=2, y_step=2) if output_grid is None else output_grid
    output_pixel_format(resolved_grid)
    control = ExecutionControl(progress, cancel)
    control.report(ProgressEvent(ProgressStage.PROBING))
    check = None if cancel is None else control.check
    inspected = inspect_standalone_source(source_path, max_frames=max_frames, check=check)
    # Stream copy is verified before planning; equivalent decoded frames come from the original.
    with normalized_media(inspected, max_frames=max_frames, control=control):
        pass
    if detect_pillarbox:
        active = detect_active_columns(inspected, check=check)
        if active is not None:
            inspected = replace(
                inspected,
                source_geometry=replace(
                    inspected.source_geometry,
                    active_x=active.x,
                    active_width=active.width,
                ),
            )
    target = select_output_raster(inspected.source_geometry, target_dar, resolved_grid)
    check_media_raster(
        target.output_width, target.output_height, label="Output raster", error=PlanValidationError
    )

    control.report(ProgressEvent(ProgressStage.PLANNING, 0, inspected.source_geometry.frame_count))
    shots: list[ShotPlan] = []
    analysis_seconds = 0.0
    planning_seconds = 0.0
    analyzed = _iter_analyzed_shots(
        inspected,
        face_detector=face_detector,
        model_path=model_path,
        cut_detector=cut_detector,
        canvas_size=canvas_size,
        tracking_config=tracking_config,
        expected_model_sha256=expected_model_sha256,
        control=control if progress is not None or cancel is not None else None,
        analysis_window=_SHOT_ANALYSIS_WINDOW,
    )
    with closing(analyzed):
        while True:
            started = time.perf_counter()
            result = next(analyzed, None)
            analysis_seconds += time.perf_counter() - started
            if result is None:
                break
            started = time.perf_counter()
            start, end, observations = result
            shot = plan_static_shot(
                start_frame=start,
                end_frame_exclusive=end,
                source_geometry=inspected.source_geometry,
                target=target,
                observations=observations,
                weights=importance_weights,
            )
            if static_headroom or composition or (refine_motion and can_consider_motion(shot)):
                shot = _attach_eyes(shot, observations)
            if static_headroom:
                shot = refine_headroom_shot(shot, inspected.source_geometry)
            shots.append(shot)
            planning_seconds += time.perf_counter() - started

    started = time.perf_counter()
    plan = CropPlan(
        schema_version=(
            PLAN_SCHEMA_VERSION
            if inspected.source_geometry.active_width is None
            else ACTIVE_BOUNDS_SCHEMA_VERSION
        ),
        source=inspected.source_identity,
        stream=inspected.stream_identity,
        source_geometry=inspected.source_geometry,
        target=target,
        shots=tuple(shots),
        composition_profile_id=STATIC_HEADROOM_PROFILE_ID if static_headroom else None,
    )
    if motion_profile is not None:
        plan = _apply_motion(plan, inspected, motion_profile, strict=strict, check=check)
    if composition:
        plan = replace(
            plan,
            shots=tuple(refine_fixed_shot(shot, plan.source_geometry) for shot in plan.shots),
            composition_profile_id=COMPOSITION_PROFILE_ID,
        )
    elif refine_motion:
        plan = replace(
            plan,
            shots=tuple(
                shot
                if shot.strategy == ShotStrategy.DYNAMIC
                else replace(
                    shot,
                    protected_regions=tuple(
                        replace(region, eye_midpoint_y=None)
                        if region.eye_midpoint_y is not None
                        else region
                        for region in shot.protected_regions
                    ),
                )
                for shot in plan.shots
            ),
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
        planning_seconds=planning_seconds + time.perf_counter() - started,
    )
