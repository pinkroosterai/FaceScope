"""Static per-shot crop planning from shot-local display-space face observations."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from facescope.errors import PlanValidationError
from facescope.geometry import (
    centered_crop_top,
    legal_crop_tops,
    select_crop_height,
    select_output_raster,
)
from facescope.plan import (
    PLAN_SCHEMA_VERSION,
    AppliedRect,
    ClippedObservation,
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
    disp_w = source_geometry.display_width
    disp_h = source_geometry.display_height
    frame_area = disp_w * disp_h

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

        left = max(Fraction(0, 1), min(disp_w, obs.left))
        top = max(Fraction(0, 1), min(disp_h, obs.top))
        right = max(Fraction(0, 1), min(disp_w, obs.right))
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
            left=Fraction(0, 1),
            top=Fraction(chosen_top, 1),
            right=source_geometry.display_width,
            bottom=Fraction(chosen_top + crop_height, 1),
        ),
        reason=reason,
        protected_regions=protected,
        clipped_observations=clipped,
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
) -> CropPlan:
    """Build and validate a complete CropPlan from shot ranges and shot-local observations."""
    target = select_output_raster(source_geometry, target_dar, output_grid)
    shots: list[ShotPlan] = []
    for start_frame, end_frame_exclusive in shot_ranges:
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
        schema_version=PLAN_SCHEMA_VERSION,
        source=source,
        stream=stream,
        source_geometry=source_geometry,
        target=target,
        shots=tuple(shots),
    )
    validate_crop_plan(plan)
    return plan
