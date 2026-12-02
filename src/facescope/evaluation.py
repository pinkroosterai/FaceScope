"""Retention and motion comparisons on the same protected face evidence."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import pairwise
from math import isfinite

from facescope.errors import PlanValidationError, SourceMismatchError
from facescope.geometry import centered_crop_top, legal_crop_tops, select_crop_height
from facescope.inspection import InspectedSource
from facescope.motion import MotionMetrics, measure_motion
from facescope.plan import (
    ClippedObservation,
    CompositionReason,
    CropPlan,
    CropReason,
    ProtectedRegionEvidence,
    RefinementReason,
    ShotPlan,
    ShotStrategy,
    validate_crop_plan,
)
from facescope.planner import composition_loss, retained_vertical_fraction


@dataclass(frozen=True, slots=True)
class ShotEvaluation:
    """Per-shot retention, clipping, and within-shot travel metrics vs. center crop."""

    shot_index: int
    start_frame: int
    end_frame_exclusive: int
    reason: CropReason
    applied_top: int
    center_top: int
    observation_count: int
    weighted_retained_fraction: Fraction
    center_weighted_retained_fraction: Fraction
    clipped_count: int
    center_clipped_count: int
    within_shot_travel: Fraction


@dataclass(frozen=True, slots=True)
class PlanEvaluationReport:
    """Whole-plan retention, clipping, travel, and timing summary."""

    source_duration_seconds: float
    analysis_seconds: float | None
    render_seconds: float | None
    analysis_realtime_ratio: float | None
    render_realtime_ratio: float | None
    total_observations: int
    weighted_retained_fraction: Fraction
    center_weighted_retained_fraction: Fraction
    clipped_observation_count: int
    center_clipped_observation_count: int
    max_within_shot_travel: Fraction
    shots: tuple[ShotEvaluation, ...]


def evaluate_crop_plan(
    plan: CropPlan,
    *,
    frame_rate: Fraction,
    analysis_seconds: float | None = None,
    render_seconds: float | None = None,
) -> PlanEvaluationReport:
    """Evaluate face retention, clipping, travel, and timing ratios for a CropPlan."""
    validate_crop_plan(plan)
    if frame_rate <= 0:
        raise PlanValidationError(f"frame_rate must be > 0, got {frame_rate}")
    if analysis_seconds is not None and analysis_seconds < 0:
        raise PlanValidationError(f"analysis_seconds must be >= 0, got {analysis_seconds}")
    if render_seconds is not None and render_seconds < 0:
        raise PlanValidationError(f"render_seconds must be >= 0, got {render_seconds}")

    crop_height = select_crop_height(plan.source_geometry, plan.target.dar)
    center_top = centered_crop_top(plan.source_geometry, crop_height)

    shot_evals: list[ShotEvaluation] = []
    total_obs = 0
    total_weight = Fraction(0, 1)
    total_applied_weighted = Fraction(0, 1)
    total_center_weighted = Fraction(0, 1)
    total_clipped = 0
    total_center_clipped = 0

    for idx, shot in enumerate(plan.shots):
        applied_top = int(shot.crop_at_frame(shot.start_frame).top)
        applied_h = int(shot.crop.height)
        regions = shot.protected_regions
        obs_count = len(regions)

        if obs_count == 0:
            shot_applied_ret = Fraction(1, 1)
            shot_center_ret = Fraction(1, 1)
            shot_clipped = 0
            shot_center_clipped = 0
        else:
            shot_w_sum = sum((reg.weight for reg in regions), start=Fraction(0, 1))
            applied_num = Fraction(0, 1)
            center_num = Fraction(0, 1)
            shot_clipped = 0
            shot_center_clipped = 0
            for reg in regions:
                top = int(shot.crop_at_frame(reg.frame_index).top)
                ret_a = retained_vertical_fraction(reg.top, reg.bottom, top, applied_h)
                ret_c = retained_vertical_fraction(reg.top, reg.bottom, center_top, crop_height)
                applied_num += reg.weight * ret_a
                center_num += reg.weight * ret_c
                if ret_a < 1:
                    shot_clipped += 1
                if ret_c < 1:
                    shot_center_clipped += 1

            shot_applied_ret = applied_num / shot_w_sum
            shot_center_ret = center_num / shot_w_sum
            total_obs += obs_count
            total_weight += shot_w_sum
            total_applied_weighted += applied_num
            total_center_weighted += center_num
            total_clipped += shot_clipped
            total_center_clipped += shot_center_clipped

        shot_evals.append(
            ShotEvaluation(
                shot_index=idx,
                start_frame=shot.start_frame,
                end_frame_exclusive=shot.end_frame_exclusive,
                reason=shot.reason,
                applied_top=applied_top,
                center_top=center_top,
                observation_count=obs_count,
                weighted_retained_fraction=shot_applied_ret,
                center_weighted_retained_fraction=shot_center_ret,
                clipped_count=shot_clipped,
                center_clipped_count=shot_center_clipped,
                within_shot_travel=Fraction(
                    sum(abs(b - a) for a, b in pairwise(shot.applied_tops))
                ),
            )
        )

    overall_applied = Fraction(1, 1) if total_weight == 0 else total_applied_weighted / total_weight
    overall_center = Fraction(1, 1) if total_weight == 0 else total_center_weighted / total_weight
    duration_sec = float(Fraction(plan.source_geometry.frame_count, 1) / frame_rate)
    analysis_ratio = None if analysis_seconds is None else analysis_seconds / duration_sec
    render_ratio = None if render_seconds is None else render_seconds / duration_sec

    return PlanEvaluationReport(
        source_duration_seconds=duration_sec,
        analysis_seconds=analysis_seconds,
        render_seconds=render_seconds,
        analysis_realtime_ratio=analysis_ratio,
        render_realtime_ratio=render_ratio,
        total_observations=total_obs,
        weighted_retained_fraction=overall_applied,
        center_weighted_retained_fraction=overall_center,
        clipped_observation_count=total_clipped,
        center_clipped_observation_count=total_center_clipped,
        max_within_shot_travel=max(shot.within_shot_travel for shot in shot_evals),
        shots=tuple(shot_evals),
    )


@dataclass(frozen=True, slots=True)
class PathComparison:
    """One aligned path scored on a shot; missing evidence has no retention value."""

    label: str
    tops: tuple[int, ...]
    retention: Fraction | None
    retention_delta_vs_static: Fraction | None
    clipped: tuple[ClippedObservation, ...]
    clipped_delta_vs_static: int
    motion: MotionMetrics


@dataclass(frozen=True, slots=True)
class ShotComparison:
    """Four controls and outputs for one half-open shot range."""

    start_frame: int
    end_frame_exclusive: int
    strategy: ShotStrategy
    reason: CropReason
    protected_regions: tuple[ProtectedRegionEvidence, ...]
    paths: tuple[PathComparison, ...]


@dataclass(frozen=True, slots=True)
class CropComparison:
    """Shot-local comparisons, fallback reasons and wall time per second of source."""

    shots: tuple[ShotComparison, ...]
    fallback_counts: dict[CropReason, int]
    fallback_rate: Fraction
    source_duration_seconds: float
    analysis_seconds: float | None
    planning_seconds: float | None
    render_seconds: float | None
    analysis_realtime_ratio: float | None
    planning_realtime_ratio: float | None
    render_realtime_ratio: float | None


COMPARISON_LABELS = ("Center", "Best static", "Smoothed tracking", "Selected")


def comparison_paths(plan: CropPlan, shot: ShotPlan) -> tuple[tuple[int, ...], ...]:
    """Build the four paths; smoothing is evaluation-only, and resets at every cut."""
    count = shot.end_frame_exclusive - shot.start_frame
    height, static = int(shot.crop.height), int(shot.crop.top)
    center = centered_crop_top(plan.source_geometry, height)
    legal = legal_crop_tops(plan.source_geometry, height)
    targets: dict[int, tuple[Fraction, Fraction]] = {}
    for box in shot.protected_regions:
        total, weight = targets.get(box.frame_index, (Fraction(0), Fraction(0)))
        targets[box.frame_index] = (
            total + box.weight * (box.top + box.bottom - height) / 2,
            weight + box.weight,
        )
    position = Fraction(static)
    tracked: list[int] = []
    for frame in range(shot.start_frame, shot.end_frame_exclusive):
        if frame in targets:
            weighted, weight = targets[frame]
            target = min(Fraction(legal[-1]), max(Fraction(legal[0]), weighted / weight))
            position = (3 * position + target) / 4
        tracked.append(round(position / legal.step) * legal.step)
    return (
        (center,) * count,
        (static,) * count,
        tuple(tracked),
        shot.applied_tops or (int(shot.crop_at_frame(shot.start_frame).top),) * count,
    )


def _score_path(
    shot: ShotPlan, tops: tuple[int, ...]
) -> tuple[Fraction | None, tuple[ClippedObservation, ...]]:
    weight_sum = retained_sum = Fraction(0)
    clips: list[ClippedObservation] = []
    for box in shot.protected_regions:
        retained = retained_vertical_fraction(
            box.top, box.bottom, tops[box.frame_index - shot.start_frame], int(shot.crop.height)
        )
        weight_sum += box.weight
        retained_sum += box.weight * retained
        if retained < 1:
            clips.append(ClippedObservation(box.frame_index, box.track_id, retained, box.weight))
    return retained_sum / weight_sum if weight_sum else None, tuple(clips)


@dataclass(frozen=True, slots=True)
class CompositionMetrics:
    """Weighted picture-height fractions and face retention for one path."""

    eye_deviation: Fraction | None
    box_top_clearance: Fraction | None
    retention: Fraction | None
    clipped: tuple[ClippedObservation, ...]
    loss: Fraction


@dataclass(frozen=True, slots=True)
class CompositionComparison:
    """One shot compared to the exact placement selected before composition."""

    start_frame: int
    end_frame_exclusive: int
    reason: CompositionReason
    baseline_tops: tuple[int, ...]
    selected_tops: tuple[int, ...]
    observation_count: int
    usable_eye_count: int
    worsened_observation_count: int
    baseline: CompositionMetrics
    selected: CompositionMetrics


def _composition_metrics(
    shot: ShotPlan, tops: tuple[int, ...], source_height: int
) -> CompositionMetrics:
    height = int(shot.crop.height)
    eye_sum = eye_weight = clearance_sum = total_weight = Fraction(0)
    loss = Fraction(0)
    for region in shot.protected_regions:
        top = tops[region.frame_index - shot.start_frame]
        loss += composition_loss((region,), top, height, source_height)
        clearance_sum += region.weight * (region.top - top) / height
        total_weight += region.weight
        eye = region.eye_midpoint_y
        if eye is not None:
            eye_sum += region.weight * abs((eye - top) / height - eye / source_height)
            eye_weight += region.weight
    retention, clips = _score_path(shot, tops)
    return CompositionMetrics(
        eye_sum / eye_weight if eye_weight else None,
        clearance_sum / total_weight if total_weight else None,
        retention,
        clips,
        loss,
    )


def _worsened(baseline: CompositionMetrics, selected: CompositionMetrics) -> int:
    before = {
        (clip.frame_index, clip.track_id): clip.retained_fraction for clip in baseline.clipped
    }
    return sum(
        clip.retained_fraction < before.get((clip.frame_index, clip.track_id), Fraction(1))
        for clip in selected.clipped
    )


def compare_composition(plan: CropPlan) -> tuple[CompositionComparison, ...]:
    """Compare baseline and selected rows on identical saved evidence, without analysis."""
    validate_crop_plan(plan)
    if plan.composition_profile_id is None:
        raise PlanValidationError("Composition comparison requires a composition plan")
    comparisons: list[CompositionComparison] = []
    for shot in plan.shots:
        count = shot.end_frame_exclusive - shot.start_frame
        moving = shot.original_motion_tops or shot.applied_tops
        baseline_tops = moving or (int(shot.crop.top),) * count
        selected_tops = moving or (int(shot.crop_at_frame(shot.start_frame).top),) * count
        height = plan.source_geometry.stored_height
        baseline = _composition_metrics(shot, baseline_tops, height)
        selected = _composition_metrics(shot, selected_tops, height)
        assert shot.composition_reason is not None
        comparisons.append(
            CompositionComparison(
                shot.start_frame,
                shot.end_frame_exclusive,
                shot.composition_reason,
                baseline_tops,
                selected_tops,
                len(shot.protected_regions),
                sum(region.eye_midpoint_y is not None for region in shot.protected_regions),
                _worsened(baseline, selected),
                baseline,
                selected,
            )
        )
    return tuple(comparisons)


@dataclass(frozen=True, slots=True)
class MotionRefinementComparison:
    """One moving shot compared with its original AUTO path on inspected timing."""

    start_frame: int
    end_frame_exclusive: int
    reason: RefinementReason
    baseline_tops: tuple[int, ...]
    selected_tops: tuple[int, ...]
    observation_count: int
    usable_eye_count: int
    worsened_observation_count: int
    baseline: CompositionMetrics
    selected: CompositionMetrics
    baseline_motion: MotionMetrics
    selected_motion: MotionMetrics


def compare_motion_refinement(
    plan: CropPlan, inspected: InspectedSource
) -> tuple[MotionRefinementComparison, ...]:
    """Report original and selected moving paths against identical observations and PTS."""
    validate_crop_plan(plan)
    if plan.refinement_profile_id is None:
        raise PlanValidationError("Motion refinement comparison requires a refinement plan")
    timing_geometry = replace(inspected.source_geometry, active_x=0, active_width=None)
    if (inspected.source_identity, inspected.stream_identity, timing_geometry) != (
        plan.source,
        plan.stream,
        replace(plan.source_geometry, active_x=0, active_width=None),
    ):
        raise SourceMismatchError(
            "Motion refinement timing must come from the planned source stream"
        )
    timestamps = inspected.frame_pts_times
    if len(timestamps) != plan.source_geometry.frame_count or any(
        b <= a for a, b in pairwise(timestamps)
    ):
        raise PlanValidationError("Comparison requires increasing timestamps for every frame")
    results: list[MotionRefinementComparison] = []
    for shot in plan.shots:
        if shot.refinement_reason is None:
            continue
        start, end = shot.start_frame, shot.end_frame_exclusive
        before = shot.original_motion_tops or shot.applied_tops
        after = shot.applied_tops
        height = plan.source_geometry.stored_height
        prior = _composition_metrics(shot, before, height)
        selected = _composition_metrics(shot, after, height)
        crop_height = int(shot.crop.height)
        results.append(
            MotionRefinementComparison(
                start,
                end,
                shot.refinement_reason,
                before,
                after,
                len(shot.protected_regions),
                sum(region.eye_midpoint_y is not None for region in shot.protected_regions),
                _worsened(prior, selected),
                prior,
                selected,
                measure_motion(before, timestamps[start:end], crop_height),
                measure_motion(after, timestamps[start:end], crop_height),
            )
        )
    return tuple(results)


def compare_crop_paths(
    plan: CropPlan,
    timestamps: Sequence[Fraction],
    *,
    source_duration_seconds: float,
    analysis_seconds: float | None = None,
    planning_seconds: float | None = None,
    render_seconds: float | None = None,
) -> CropComparison:
    """Compare center, exact static, smoothed tracking and selected output across shots."""
    validate_crop_plan(plan)
    if len(timestamps) != plan.source_geometry.frame_count or any(
        b <= a for a, b in pairwise(timestamps)
    ):
        raise PlanValidationError("Comparison requires increasing timestamps for every frame")
    if (
        not isfinite(source_duration_seconds)
        or source_duration_seconds <= 0
        or any(
            t is not None and (not isfinite(t) or t < 0)
            for t in (analysis_seconds, planning_seconds, render_seconds)
        )
    ):
        raise PlanValidationError("Comparison requires positive duration and nonnegative timings")
    shots: list[ShotComparison] = []
    fallbacks: dict[CropReason, int] = {}
    for shot in plan.shots:
        start, end = shot.start_frame, shot.end_frame_exclusive
        paths = comparison_paths(plan, shot)
        scored = tuple(_score_path(shot, tops) for tops in paths)
        reference, static_clips = scored[1]
        variants = tuple(
            PathComparison(
                label,
                tops,
                retention,
                retention - reference if retention is not None and reference is not None else None,
                clips,
                len(clips) - len(static_clips),
                measure_motion(tops, timestamps[start:end], int(shot.crop.height)),
            )
            for label, tops, (retention, clips) in zip(
                COMPARISON_LABELS, paths, scored, strict=True
            )
        )
        shots.append(
            ShotComparison(start, end, shot.strategy, shot.reason, shot.protected_regions, variants)
        )
        if shot.reason in (
            CropReason.INSUFFICIENT_GAIN,
            CropReason.SOLVER_FAILED,
            CropReason.INVALID_CANDIDATE,
        ):
            fallbacks[shot.reason] = fallbacks.get(shot.reason, 0) + 1
    ratios = tuple(
        t / source_duration_seconds if t is not None else None
        for t in (analysis_seconds, planning_seconds, render_seconds)
    )
    return CropComparison(
        tuple(shots),
        fallbacks,
        Fraction(sum(fallbacks.values()), len(shots)),
        source_duration_seconds,
        analysis_seconds,
        planning_seconds,
        render_seconds,
        ratios[0],
        ratios[1],
        ratios[2],
    )
