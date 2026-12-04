"""Selection and review for the opt-in fixed headroom profile."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from math import ceil, floor
from operator import itemgetter

from facescope.errors import PlanValidationError
from facescope.geometry import legal_crop_tops
from facescope.plan import (
    STATIC_HEADROOM_PROFILE_ID,
    STATIC_HEADROOM_V1_PROFILE_ID,
    CompositionReason,
    CropPlan,
    ProtectedRegionEvidence,
    ShotPlan,
    SourceGeometry,
)
from facescope.planner import refine_fixed_shot, retained_vertical_fraction


@dataclass(frozen=True, slots=True)
class HeadroomScore:
    """Observed and estimated losses (lower is better).

    ``eyes_near_edge`` counts at-risk, in-crop midpoints only on v2 compromises.
    It is not part of ``eyes_out`` and is ``None`` when the guard is not evaluated.
    """

    eyes_out: int
    worst_face_loss: Fraction
    weighted_face_loss: Fraction
    weighted_head_loss: Fraction
    clearance_loss: Fraction
    eye_placement_loss: Fraction
    eyes_near_edge: int | None = None


@dataclass(frozen=True, slots=True)
class HeadroomDecision:
    """Why one stationary crop was selected, relative to static + composition.

    ``eye_edge_guard_applied`` indicates that the legacy composition row was
    kept instead of the usual headroom compromise due to added eye-edge risk.
    """

    shot_start: int
    baseline_top: int
    selected_top: int
    face_feasible: bool
    head_feasible: bool | None
    estimated_observations: int
    baseline: HeadroomScore
    selected: HeadroomScore
    eye_edge_guard_applied: bool = False


@dataclass(frozen=True, slots=True)
class _Evidence:
    region: ProtectedRegionEvidence
    head_top: Fraction | None
    clearance_top: Fraction


def _evidence(regions: Sequence[ProtectedRegionEvidence]) -> tuple[_Evidence, ...]:
    result: list[_Evidence] = []
    for region in regions:
        face_height = region.bottom - region.top
        # YuNet's box describes the face, not the crown. Trust the extension only
        # when the eye line is supported, never inventing picture above row zero.
        head = max(Fraction(0), region.top - face_height * Fraction(3, 5))
        head_top = head if region.eye_midpoint_y is not None else None
        anchor = region.top if head_top is None else head_top
        result.append(_Evidence(region, head_top, max(Fraction(0), anchor - face_height / 6)))
    return tuple(result)


def _soft(
    evidence: Sequence[_Evidence], top: int, height: int, source_height: int
) -> tuple[Fraction, Fraction]:
    clearance = eyes = Fraction(0)
    for item in evidence:
        eye = item.region.eye_midpoint_y
        if top > item.clearance_top:
            clearance += item.region.weight * (top - item.clearance_top) / height
        if eye is not None:
            eyes += item.region.weight * abs((eye - top) / height - eye / source_height)
    return clearance, eyes


def _head_loss(evidence: Sequence[_Evidence], top: int, height: int) -> Fraction:
    loss = Fraction(0)
    for item in evidence:
        if item.head_top is not None:
            region = item.region
            loss += region.weight * (
                1 - retained_vertical_fraction(item.head_top, region.bottom, top, height)
            )
    return loss


def _eyes_out(evidence: Sequence[_Evidence], top: int, height: int) -> int:
    return sum(
        eye is not None and not top <= eye < top + height
        for eye in (item.region.eye_midpoint_y for item in evidence)
    )


def _eye_near_edge(item: _Evidence, top: int, height: int, source_height: int) -> bool:
    region = item.region
    eye = region.eye_midpoint_y
    if eye is None or not top <= eye < top + height:
        return False
    # A two-eye midpoint can sit inside the crop while one eye straddles the
    # boundary. Use a face-relative proxy, not a measured eye loss.
    margin = (region.bottom - region.top) / 8
    bottom = top + height
    return (top > 0 and eye - top < margin) or (bottom < source_height and bottom - eye < margin)


def _guard_eye_edges(
    evidence: Sequence[_Evidence], selected: int, baseline: int, height: int, source_height: int
) -> int:
    if selected == baseline:
        return selected
    adds_risk = any(
        _eye_near_edge(item, selected, height, source_height)
        and item.region.eye_midpoint_y is not None
        and baseline <= item.region.eye_midpoint_y < baseline + height
        and not _eye_near_edge(item, baseline, height, source_height)
        for item in evidence
    )
    if adds_risk and _eyes_out(evidence, baseline, height) <= _eyes_out(evidence, selected, height):
        return baseline
    return selected


def _face_losses(evidence: Sequence[_Evidence], top: int, height: int) -> tuple[Fraction, Fraction]:
    worst = weighted = Fraction(0)
    for item in evidence:
        region = item.region
        if top <= region.top and region.bottom <= top + height:
            continue
        lost = 1 - retained_vertical_fraction(region.top, region.bottom, top, height)
        worst = max(worst, lost)
        weighted += region.weight * lost
    return worst, weighted


def _score(
    evidence: Sequence[_Evidence], top: int, height: int, source_height: int, *, edge: bool
) -> HeadroomScore:
    worst, weighted = _face_losses(evidence, top, height)
    clearance, eyes = _soft(evidence, top, height, source_height)
    return HeadroomScore(
        _eyes_out(evidence, top, height),
        worst,
        weighted,
        _head_loss(evidence, top, height),
        clearance,
        eyes,
        sum(_eye_near_edge(item, top, height, source_height) for item in evidence)
        if edge
        else None,
    )


def _bounds(
    evidence: Sequence[_Evidence], legal: range, height: int, *, heads: bool
) -> tuple[int, int]:
    low, high = legal[0], legal[-1]
    for item in evidence:
        region = item.region
        low = max(low, ceil(region.bottom - height))
        visible_top = item.head_top if heads and item.head_top is not None else region.top
        high = min(high, floor(visible_top))
    step = legal.step
    return (low + step - 1) // step, high // step


def _baseline_top(shot: ShotPlan, geometry: SourceGeometry) -> int:
    old = refine_fixed_shot(replace(shot, composed_top=None, composition_reason=None), geometry)
    return int(old.crop.top) if old.composed_top is None else old.composed_top


def _convex_minimum(
    low: int, high: int, key: Callable[[int], tuple[Fraction, Fraction, int, int]]
) -> int:
    # Within the face-feasible interval, every crop overlaps every head. Lost
    # height, clearance deficit and eye displacement are then convex in the row.
    while low < high:
        mid = (low + high) // 2
        if key(mid) <= key(mid + 1):
            high = mid
        else:
            low = mid + 1
    return low


def _best_compromise(
    evidence: Sequence[_Evidence], legal: range, height: int, source_height: int, baseline: int
) -> int:
    # Narrow by observed losses before scoring the softer objectives. Those
    # scores cannot win back a worse observed loss, and are rarely needed.
    eye_rows = [(top, _eyes_out(evidence, top, height)) for top in legal]
    fewest_eyes_out = min(eye_rows, key=itemgetter(1))[1]
    face_rows = [
        (top, _face_losses(evidence, top, height))
        for top, eyes_out in eye_rows
        if eyes_out == fewest_eyes_out
    ]
    least_face_loss = min(face_rows, key=itemgetter(1))[1]

    def compromise(top: int) -> tuple[Fraction, Fraction, int, int]:
        clearance, eyes = _soft(evidence, top, height, source_height)
        return _head_loss(evidence, top, height), clearance + eyes / 4, abs(top - baseline), top

    return min((top for top, loss in face_rows if loss == least_face_loss), key=compromise)


def refine_headroom_shot(shot: ShotPlan, geometry: SourceGeometry) -> ShotPlan:
    """Select one aligned row; leave the legacy static reference intact for replay."""
    evidence = _evidence(shot.protected_regions)
    reference = int(shot.crop.top)
    if not evidence:
        return replace(shot, composition_reason=CompositionReason.NO_IMPROVEMENT)
    baseline = _baseline_top(shot, geometry)
    height = int(shot.crop.height)
    legal = legal_crop_tops(geometry, height)
    low, high = _bounds(evidence, legal, height, heads=False)
    if low <= high:
        head_low, head_high = _bounds(evidence, legal, height, heads=True)
        head_feasible = head_low <= head_high
        if head_feasible:
            low, high = head_low, head_high

        def key(index: int) -> tuple[Fraction, Fraction, int, int]:
            top = index * legal.step
            head = Fraction(0) if head_feasible else _head_loss(evidence, top, height)
            clearance, eyes = _soft(evidence, top, height, geometry.stored_height)
            return head, clearance + eyes / 4, abs(top - baseline), top

        selected = _convex_minimum(low, high, key) * legal.step
    else:
        proposed = _best_compromise(evidence, legal, height, geometry.stored_height, baseline)
        selected = _guard_eye_edges(evidence, proposed, baseline, height, geometry.stored_height)
    if selected == reference:
        return replace(shot, composition_reason=CompositionReason.NO_IMPROVEMENT)
    return replace(shot, composition_reason=CompositionReason.ADJUSTED, composed_top=selected)


def review_headroom(plan: CropPlan) -> tuple[HeadroomDecision, ...]:
    """Explain the applied fixed rows from saved evidence without re-running detection."""
    if plan.composition_profile_id not in (
        STATIC_HEADROOM_V1_PROFILE_ID,
        STATIC_HEADROOM_PROFILE_ID,
    ):
        raise PlanValidationError("Headroom review requires a static headroom plan")
    geometry = plan.source_geometry
    decisions: list[HeadroomDecision] = []
    for shot in plan.shots:
        evidence = _evidence(shot.protected_regions)
        height = int(shot.crop.height)
        legal = legal_crop_tops(geometry, height)
        face_low, face_high = _bounds(evidence, legal, height, heads=False)
        head_low, head_high = _bounds(evidence, legal, height, heads=True)
        count = sum(item.head_top is not None for item in evidence)
        baseline = _baseline_top(shot, geometry)
        selected = int(shot.crop_at_frame(shot.start_frame).top)
        check_edge = (
            face_low > face_high and plan.composition_profile_id == STATIC_HEADROOM_PROFILE_ID
        )
        guarded = False
        if check_edge:
            proposed = _best_compromise(evidence, legal, height, geometry.stored_height, baseline)
            guarded = (
                proposed != selected
                and _guard_eye_edges(evidence, proposed, baseline, height, geometry.stored_height)
                == selected
            )
        decisions.append(
            HeadroomDecision(
                shot.start_frame,
                baseline,
                selected,
                face_low <= face_high,
                head_low <= head_high if count else None,
                count,
                _score(evidence, baseline, height, geometry.stored_height, edge=check_edge),
                _score(evidence, selected, height, geometry.stored_height, edge=check_edge),
                guarded,
            )
        )
    return tuple(decisions)
