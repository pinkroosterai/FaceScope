"""Evaluation metrics comparing FaceScope static plans against center-crop baselines."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from facescope.errors import PlanValidationError
from facescope.geometry import centered_crop_top, select_crop_height
from facescope.plan import CropPlan, CropReason, validate_crop_plan
from facescope.planner import retained_vertical_fraction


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
        applied_top = int(shot.crop.top)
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
                ret_a = retained_vertical_fraction(reg.top, reg.bottom, applied_top, applied_h)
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
                within_shot_travel=Fraction(0, 1),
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
        max_within_shot_travel=Fraction(0, 1),
        shots=tuple(shot_evals),
    )
