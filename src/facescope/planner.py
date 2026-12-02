"""Static per-shot crop planning from shot-local display-space face observations."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from math import ceil, floor
from typing import Final

from facescope.errors import InvalidCandidateError, PlanValidationError
from facescope.geometry import (
    centered_crop_top,
    legal_crop_tops,
    select_crop_height,
    select_output_raster,
)
from facescope.motion import MotionProfile, measure_motion
from facescope.plan import (
    ACTIVE_BOUNDS_SCHEMA_VERSION,
    PLAN_SCHEMA_VERSION,
    AppliedRect,
    ClippedObservation,
    CompositionReason,
    CropPlan,
    CropReason,
    GridSpec,
    ProtectedRegionEvidence,
    ShotPlan,
    ShotStrategy,
    SourceGeometry,
    SourceIdentity,
    StreamIdentity,
    TargetSpec,
    validate_crop_plan,
)
from facescope.rationals import (
    encode_rational,
    require_non_negative_int,
    require_non_negative_rational,
    require_positive_rational,
    require_strict_int,
)


@dataclass(frozen=True, slots=True)
class FaceObservation:
    """Single face detection in display space associated with a shot-local track."""

    frame_index: int
    track_id: int
    left: Fraction
    top: Fraction
    right: Fraction
    bottom: Fraction
    confidence: Fraction
    eyes: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]] | None = None


@dataclass(frozen=True, slots=True)
class ImportanceWeights:
    """Non-negative rational weights for size, persistence, and detection confidence."""

    size: Fraction = Fraction(1, 3)
    persistence: Fraction = Fraction(1, 3)
    confidence: Fraction = Fraction(1, 3)


def retained_vertical_fraction(
    region_top: Fraction,
    region_bottom: Fraction,
    crop_top: int,
    crop_height: int,
) -> Fraction:
    """Return exact fraction of region height retained inside [crop_top, crop_top + h)."""
    region_height = region_bottom - region_top
    if region_height <= 0:
        raise PlanValidationError("Protected region must have positive height")
    crop_bottom = Fraction(crop_top + crop_height, 1)
    overlap = min(region_bottom, crop_bottom) - max(region_top, Fraction(crop_top, 1))
    if overlap <= 0:
        return Fraction(0, 1)
    return overlap / region_height


COMPOSITION_PROFILE_ID: Final[str] = "fixed-composition-trial-v1"
_CLEARANCE_TARGET: Final[Fraction] = Fraction(1, 3)
_CLEARANCE_WEIGHT: Final[Fraction] = Fraction(1, 2)


def composition_loss(
    regions: Sequence[ProtectedRegionEvidence], top: int, height: int, source_height: int
) -> Fraction:
    """Score weighted eye displacement and face-box clearance in picture-height units."""
    loss = Fraction(0)
    for region in regions:
        eye_y = region.eye_midpoint_y
        if eye_y is not None:
            loss += region.weight * abs((eye_y - top) / height - eye_y / source_height)
        clearance = region.top - top
        target = min(region.top, (region.bottom - region.top) * _CLEARANCE_TARGET)
        loss += region.weight * _CLEARANCE_WEIGHT * max(Fraction(0), target - clearance) / height
    return loss


def refine_fixed_shot(shot: ShotPlan, geometry: SourceGeometry) -> ShotPlan:
    """Compare aligned fixed rows without reducing any observed face's retention."""
    if shot.strategy == ShotStrategy.DYNAMIC:
        return replace(shot, composition_reason=CompositionReason.MOVING_UNCHANGED)

    regions = shot.protected_regions
    if not any(region.eye_midpoint_y is not None for region in regions):
        return replace(shot, composition_reason=CompositionReason.NO_USABLE_EYES)

    baseline = int(shot.crop.top)
    height = int(shot.crop.height)
    legal = legal_crop_tops(geometry, height)
    low, high = Fraction(legal[0]), Fraction(legal[-1])
    for region in regions:
        overlap = min(region.bottom, baseline + height) - max(region.top, baseline)
        if overlap > 0:
            low = max(low, region.top + overlap - height)
            high = min(high, region.bottom - overlap)

    step = legal.step
    minimum, maximum = ceil(low / step), floor(high / step)
    origin = baseline // step

    def loss(index: int) -> Fraction:
        return composition_loss(regions, index * step, height, geometry.stored_height)

    # The loss is convex (absolute displacement and a one-sided deficit).
    # Search only toward a strictly improving neighbor, stopping at the closest tied minimum.
    baseline_loss = loss(origin)
    if origin > minimum and loss(origin - 1) < baseline_loss:
        left, right = minimum, origin - 1
        while left < right:
            mid = (left + right) // 2
            if loss(mid) < loss(mid + 1):
                right = mid
            else:
                left = mid + 1
    elif origin < maximum and loss(origin + 1) < baseline_loss:
        left, right = origin + 1, maximum
        while left < right:
            mid = (left + right) // 2
            if loss(mid) <= loss(mid + 1):
                right = mid
            else:
                left = mid + 1
    else:
        return replace(shot, composition_reason=CompositionReason.NO_IMPROVEMENT)

    return replace(shot, composition_reason=CompositionReason.ADJUSTED, composed_top=left * step)


def _validate_weights(weights: ImportanceWeights) -> ImportanceWeights:
    return ImportanceWeights(
        size=require_non_negative_rational(weights.size, field="weights.size"),
        persistence=require_non_negative_rational(weights.persistence, field="weights.persistence"),
        confidence=require_non_negative_rational(weights.confidence, field="weights.confidence"),
    )


def _quantize_simplex_weights(weights: Sequence[Fraction]) -> list[Fraction]:
    """Apportion exact weights onto a bounded integer simplex keeping sum==1 and all weights > 0."""
    scale = max(1_000_000, 100 * len(weights))
    # Reserve 1 unit per observation so every positive weight stays strictly > 0
    distributable = scale - len(weights)
    scaled = [w * distributable for w in weights]
    floors = [1 + int(val) for val in scaled]
    remainder_units = scale - sum(floors)
    remainders = [(val - int(val), idx) for idx, val in enumerate(scaled)]
    remainders.sort(key=lambda item: (-item[0], item[1]))
    for _, idx in remainders[:remainder_units]:
        floors[idx] += 1
    return [Fraction(count, scale) for count in floors]


def score_shot_observations(
    *,
    start_frame: int,
    end_frame_exclusive: int,
    source_geometry: SourceGeometry,
    observations: Sequence[FaceObservation],
    weights: ImportanceWeights | None = None,
) -> tuple[ProtectedRegionEvidence, ...]:
    """Normalize size, persistence, and confidence into exact shot-local protected regions."""
    if start_frame < 0 or start_frame >= end_frame_exclusive:
        raise PlanValidationError(f"Invalid shot range [{start_frame}, {end_frame_exclusive})")
    if end_frame_exclusive > source_geometry.frame_count:
        raise PlanValidationError(
            f"Shot end {end_frame_exclusive} exceeds frame_count {source_geometry.frame_count}"
        )
    if not observations:
        return ()

    w_cfg = _validate_weights(ImportanceWeights() if weights is None else weights)
    shot_len = end_frame_exclusive - start_frame
    disp_left, disp_right = source_geometry.active_left, source_geometry.active_right
    disp_h = source_geometry.display_height
    frame_area = source_geometry.active_display_width * disp_h

    clamped: list[tuple[int, int, Fraction, Fraction, Fraction, Fraction, Fraction, Fraction]] = []
    track_frames: dict[int, set[int]] = defaultdict(set)

    for idx, obs in enumerate(observations):
        prefix = f"observations[{idx}]"
        f_idx = require_non_negative_int(obs.frame_index, field=f"{prefix}.frame_index")
        if not (start_frame <= f_idx < end_frame_exclusive):
            raise PlanValidationError(
                f"{prefix}.frame_index ({f_idx}) outside shot "
                f"[{start_frame}, {end_frame_exclusive})"
            )
        t_id = require_non_negative_int(obs.track_id, field=f"{prefix}.track_id")
        conf = require_positive_rational(obs.confidence, field=f"{prefix}.confidence")
        if conf > 1:
            raise PlanValidationError(
                f"{prefix}.confidence must be <= 1, got {encode_rational(conf)}"
            )

        left = max(disp_left, min(disp_right, obs.left))
        top = max(Fraction(0, 1), min(disp_h, obs.top))
        right = max(disp_left, min(disp_right, obs.right))
        bottom = max(Fraction(0, 1), min(disp_h, obs.bottom))
        if left >= right or top >= bottom:
            raise PlanValidationError(
                f"{prefix} does not intersect source display bounds with positive area"
            )
        rel_area = ((right - left) * (bottom - top)) / frame_area
        clamped.append((f_idx, t_id, left, top, right, bottom, conf, rel_area))
        track_frames[t_id].add(f_idx)

    max_rel_area = max(item[7] for item in clamped)
    w_sum = w_cfg.size + w_cfg.persistence + w_cfg.confidence

    raw_scores: list[Fraction] = []
    if w_sum == 0:
        raw_scores = [Fraction(1, 1) for _ in clamped]
    else:
        for _, t_id, _, _, _, _, conf, rel_area in clamped:
            size_norm = rel_area / max_rel_area
            persistence = Fraction(len(track_frames[t_id]), shot_len)
            raw = (
                w_cfg.size * size_norm + w_cfg.persistence * persistence + w_cfg.confidence * conf
            ) / w_sum
            raw_scores.append(raw)

    total_raw = sum(raw_scores, start=Fraction(0, 1))
    if total_raw <= 0:
        normalized_weights = [Fraction(1, len(clamped)) for _ in clamped]
    else:
        normalized_weights = [score / total_raw for score in raw_scores]
        if any(w.denominator > 1_000_000 for w in normalized_weights):
            normalized_weights = _quantize_simplex_weights(normalized_weights)

    evidence = [
        ProtectedRegionEvidence(
            frame_index=f_idx,
            track_id=t_id,
            left=left,
            top=top,
            right=right,
            bottom=bottom,
            weight=weight,
            confidence=conf,
        )
        for (f_idx, t_id, left, top, right, bottom, conf, _), weight in zip(
            clamped, normalized_weights, strict=True
        )
    ]
    evidence.sort(key=lambda r: (r.frame_index, r.track_id, r.top, r.left))
    return tuple(evidence)


def plan_static_shot(
    *,
    start_frame: int,
    end_frame_exclusive: int,
    source_geometry: SourceGeometry,
    target: TargetSpec,
    observations: Sequence[FaceObservation],
    weights: ImportanceWeights | None = None,
) -> ShotPlan:
    """Select the optimal static crop and explainable evidence for one shot."""
    crop_height = select_crop_height(source_geometry, target.dar)
    candidates = list(legal_crop_tops(source_geometry, crop_height))
    protected = score_shot_observations(
        start_frame=start_frame,
        end_frame_exclusive=end_frame_exclusive,
        source_geometry=source_geometry,
        observations=observations,
        weights=weights,
    )

    clipped: tuple[ClippedObservation, ...] = ()
    if not protected:
        chosen_top = centered_crop_top(source_geometry, crop_height, candidates)
        reason = CropReason.CENTERED_NO_FACES
    else:
        # Admissible tops satisfying y <= top_i and bottom_i <= y + crop_height for all regions
        feasible = [
            y
            for y in candidates
            if all(y <= reg.top and reg.bottom <= y + crop_height for reg in protected)
        ]
        if feasible:
            chosen_top = centered_crop_top(source_geometry, crop_height, feasible)
            reason = CropReason.ALL_FACES_RETAINED
        else:
            center_top = Fraction(source_geometry.stored_height - crop_height, 2)

            def _score_top(y: int) -> Fraction:
                return sum(
                    (
                        reg.weight * retained_vertical_fraction(reg.top, reg.bottom, y, crop_height)
                        for reg in protected
                    ),
                    start=Fraction(0, 1),
                )

            chosen_top = min(
                candidates,
                key=lambda y: (-_score_top(y), abs(Fraction(y, 1) - center_top), y),
            )
            reason = CropReason.INFEASIBLE_BEST_RETENTION
            clipped = tuple(
                ClippedObservation(
                    frame_index=reg.frame_index,
                    track_id=reg.track_id,
                    retained_fraction=retained_vertical_fraction(
                        reg.top, reg.bottom, chosen_top, crop_height
                    ),
                    weight=reg.weight,
                )
                for reg in protected
                if retained_vertical_fraction(reg.top, reg.bottom, chosen_top, crop_height) < 1
            )

    return ShotPlan(
        start_frame=start_frame,
        end_frame_exclusive=end_frame_exclusive,
        strategy=ShotStrategy.STATIC,
        crop=AppliedRect(
            left=source_geometry.active_left,
            top=Fraction(chosen_top, 1),
            right=source_geometry.active_right,
            bottom=Fraction(chosen_top + crop_height, 1),
        ),
        reason=reason,
        protected_regions=protected,
        clipped_observations=clipped,
    )


def can_consider_motion(static: ShotPlan) -> bool:
    """Whether the exact static decision leaves evidence to rescue in a moveable shot."""
    return static.end_frame_exclusive - static.start_frame > 1 and bool(static.clipped_observations)


def select_applied_shot(
    static: ShotPlan,
    candidate_tops: Sequence[int],
    *,
    source_geometry: SourceGeometry,
    shot_timestamps: Sequence[Fraction],
    max_speed: Fraction,
    max_acceleration: Fraction,
) -> ShotPlan:
    """Judge aligned rows against an exact Phase 1 shot, independent of solver scores.

    Invalid optimizer output raises InvalidCandidateError. A valid non-gain takes the
    exact static rectangle and evidence with an insufficient-gain reason.
    """
    if not can_consider_motion(static):
        return static
    speed_limit = require_positive_rational(max_speed, field="max_speed")
    accel_limit = require_positive_rational(max_acceleration, field="max_acceleration")
    if len(shot_timestamps) != static.end_frame_exclusive - static.start_frame:
        raise PlanValidationError("Expected one timestamp per shot frame")
    if len(candidate_tops) != len(shot_timestamps):
        raise InvalidCandidateError("Candidate must cover every shot frame")
    height = int(static.crop.height)
    legal = legal_crop_tops(source_geometry, height)
    tops: list[int] = []
    for i, raw_top in enumerate(candidate_tops):
        try:
            top = require_strict_int(raw_top, field=f"candidate_tops[{i}]")
        except PlanValidationError as exc:
            raise InvalidCandidateError(str(exc)) from exc
        if top not in legal:
            raise InvalidCandidateError(
                f"Candidate top at shot offset {i} is out of bounds or off-grid"
            )
        tops.append(top)
    motion = measure_motion(tops, shot_timestamps, height)
    if motion.peak_speed is not None and motion.peak_speed > speed_limit:
        raise InvalidCandidateError("Aligned candidate exceeds speed limit")
    if motion.peak_acceleration is not None and motion.peak_acceleration > accel_limit:
        raise InvalidCandidateError("Aligned candidate exceeds acceleration limit")

    static_top = int(static.crop.top)
    gain = Fraction(0)
    clipped: list[ClippedObservation] = []
    rescues: set[tuple[int, int]] = set()
    for reg in static.protected_regions:
        baseline = retained_vertical_fraction(reg.top, reg.bottom, static_top, height)
        top = tops[reg.frame_index - static.start_frame]
        applied = retained_vertical_fraction(reg.top, reg.bottom, top, height)
        gain += reg.weight * (applied - baseline)
        if applied < 1:
            clipped.append(ClippedObservation(reg.frame_index, reg.track_id, applied, reg.weight))
        elif baseline < 1:
            rescues.add((reg.frame_index, reg.track_id))

    sustained = any((frame + 1, track) in rescues for frame, track in rescues)
    if gain <= 0 or len(clipped) > len(static.clipped_observations) or not sustained:
        return replace(static, reason=CropReason.INSUFFICIENT_GAIN)
    return replace(
        static,
        strategy=ShotStrategy.DYNAMIC,
        reason=CropReason.MOTION_SELECTED,
        applied_tops=tuple(tops),
        clipped_observations=tuple(clipped),
    )


def select_refined_motion(
    baseline: ShotPlan,
    candidate_tops: Sequence[int],
    geometry: SourceGeometry,
    timestamps: Sequence[Fraction],
    profile: MotionProfile,
) -> ShotPlan:
    """Validate a moving candidate independently; keep baseline without exact composition gain."""
    if baseline.strategy != ShotStrategy.DYNAMIC:
        raise PlanValidationError("Motion refinement requires an already moving shot")
    if not any(reg.eye_midpoint_y is not None for reg in baseline.protected_regions):
        return baseline

    height, top = int(baseline.crop.height), int(baseline.crop.top)
    static_clips: list[ClippedObservation] = []
    for region in baseline.protected_regions:
        retained = retained_vertical_fraction(region.top, region.bottom, top, height)
        if retained < 1:
            static_clips.append(
                ClippedObservation(region.frame_index, region.track_id, retained, region.weight)
            )
    static = replace(
        baseline,
        strategy=ShotStrategy.STATIC,
        reason=CropReason.INFEASIBLE_BEST_RETENTION,
        applied_tops=(),
        clipped_observations=tuple(static_clips),
    )
    checked = select_applied_shot(
        static,
        candidate_tops,
        source_geometry=geometry,
        shot_timestamps=timestamps,
        max_speed=profile.max_speed,
        max_acceleration=profile.max_acceleration,
    )
    if checked.strategy != ShotStrategy.DYNAMIC or len(set(checked.applied_tops)) < 2:
        raise InvalidCandidateError("Refined candidate fails existing motion selection")

    before = after = Fraction(0)
    for region in baseline.protected_regions:
        offset = region.frame_index - baseline.start_frame
        original_top = baseline.applied_tops[offset]
        selected_top = checked.applied_tops[offset]
        if retained_vertical_fraction(
            region.top, region.bottom, selected_top, height
        ) < retained_vertical_fraction(region.top, region.bottom, original_top, height):
            raise InvalidCandidateError("Refined candidate worsens retention for an observation")
        before += composition_loss((region,), original_top, height, geometry.stored_height)
        after += composition_loss((region,), selected_top, height, geometry.stored_height)
    if after >= before:
        return baseline
    return replace(
        baseline,
        applied_tops=checked.applied_tops,
        clipped_observations=checked.clipped_observations,
    )


def plan_static_shots(
    *,
    source: SourceIdentity,
    stream: StreamIdentity,
    source_geometry: SourceGeometry,
    target_dar: Fraction,
    output_grid: GridSpec,
    shot_ranges: Sequence[tuple[int, int]],
    observations: Sequence[FaceObservation],
    weights: ImportanceWeights | None = None,
    check: Callable[[], None] | None = None,
) -> CropPlan:
    """Build and validate a complete CropPlan from shot ranges and shot-local observations."""
    target = select_output_raster(source_geometry, target_dar, output_grid)
    for i, observation in enumerate(observations):
        if check is not None and i % 128 == 0:
            check()
        frame = require_non_negative_int(
            observation.frame_index, field=f"observations[{i}].frame_index"
        )
        if frame >= source_geometry.frame_count:
            raise PlanValidationError(f"Observation frame {frame} is outside source")
    shots: list[ShotPlan] = []
    for start_frame, end_frame_exclusive in shot_ranges:
        if check is not None:
            check()
        shot_obs = [
            obs for obs in observations if start_frame <= obs.frame_index < end_frame_exclusive
        ]
        shots.append(
            plan_static_shot(
                start_frame=start_frame,
                end_frame_exclusive=end_frame_exclusive,
                source_geometry=source_geometry,
                target=target,
                observations=shot_obs,
                weights=weights,
            )
        )

    plan = CropPlan(
        schema_version=(
            PLAN_SCHEMA_VERSION
            if source_geometry.active_width is None
            else ACTIVE_BOUNDS_SCHEMA_VERSION
        ),
        source=source,
        stream=stream,
        source_geometry=source_geometry,
        target=target,
        shots=tuple(shots),
    )
    validate_crop_plan(plan)
    return plan
