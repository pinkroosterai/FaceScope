"""Versioned, source-bound, display-space crop plan contract and model-free validation."""

from __future__ import annotations

import hashlib
import json
import os
import re
from bisect import bisect_right
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from fractions import Fraction
from pathlib import Path
from typing import Final, NoReturn, cast

from facescope.errors import PlanValidationError, PlanVersionError, SourceMismatchError
from facescope.geometry import centered_crop_top, legal_crop_tops, select_crop_height
from facescope.rationals import (
    encode_rational,
    parse_rational,
    require_non_negative_int,
    require_non_negative_rational,
    require_positive_int,
    require_positive_rational,
    require_strict_int,
)

PLAN_SCHEMA_VERSION: Final[int] = 4
ACTIVE_BOUNDS_SCHEMA_VERSION: Final[int] = 5
_SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


class ShotStrategy(StrEnum):
    """Reframing strategy recorded per shot."""

    STATIC = "static"
    DYNAMIC = "dynamic"


class PlanningPolicy(StrEnum):
    """Caller policy recorded for the complete plan."""

    STATIC_ONLY = "static_only"
    AUTO = "auto"


STATIC_HEADROOM_V1_PROFILE_ID = "static-headroom-v1"
STATIC_HEADROOM_PROFILE_ID = "static-headroom-v2"


class CompositionReason(StrEnum):
    """Outcome of comparing composition against the Phase 2 result."""

    ADJUSTED = "adjusted"
    MOVING_UNCHANGED = "moving_unchanged"
    CENTER_OVERRIDE = "center_override"
    NO_USABLE_EYES = "no_usable_eyes"
    NO_IMPROVEMENT = "no_improvement"


class RefinementReason(StrEnum):
    """Result of refining an already-moving AUTO path."""

    ADJUSTED = "adjusted"
    NO_USABLE_EYES = "no_usable_eyes"
    NO_IMPROVEMENT = "no_improvement"
    BUDGET_EXHAUSTED = "budget_exhausted"
    SOLVER_FAILED = "solver_failed"
    INVALID_CANDIDATE = "invalid_candidate"


class CropReason(StrEnum):
    """Explainable decision category for a shot's applied crop."""

    CENTERED_NO_FACES = "centered_no_faces"
    ALL_FACES_RETAINED = "all_faces_retained"
    INFEASIBLE_BEST_RETENTION = "infeasible_best_retention"
    MOTION_SELECTED = "motion_selected"
    INSUFFICIENT_GAIN = "insufficient_gain"
    SOLVER_FAILED = "solver_failed"
    INVALID_CANDIDATE = "invalid_candidate"
    ANALYSIS_WINDOW_EXCEEDED = "analysis_window_exceeded"
    CENTER_OVERRIDE = "center_override"
    CENTER_OVERRIDE_NO_FACES = "center_override_no_faces"


_CENTER_OVERRIDES = (CropReason.CENTER_OVERRIDE, CropReason.CENTER_OVERRIDE_NO_FACES)
_KNOWN_NO_FACES = (
    CropReason.CENTERED_NO_FACES,
    CropReason.ANALYSIS_WINDOW_EXCEEDED,
    CropReason.CENTER_OVERRIDE_NO_FACES,
)


class ReviewFlag(StrEnum):
    """Review evidence about the applied crop, not an approval decision."""

    NO_FACES_DETECTED = "no_faces_detected"
    MULTIPLE_FACES_CROPPED = "multiple_faces_cropped"
    LOW_DETECTION_SCORE = "low_detection_score"
    EDGE_CLIPPING_RISK = "edge_clipping_risk"


@dataclass(frozen=True, slots=True)
class ShotReview:
    """Evidence availability, flags and a representative frame when flagged."""

    evidence_available: bool
    flags: tuple[ReviewFlag, ...] = ()
    frame_index: int | None = None


@dataclass(frozen=True, slots=True)
class GridSpec:
    """Alignment step constraints in stored pixels."""

    x_step: int
    y_step: int


@dataclass(frozen=True, slots=True)
class SourceIdentity:
    """Content-based source file identity, independent of filename or path."""

    content_sha256: str
    byte_size: int


@dataclass(frozen=True, slots=True)
class StreamIdentity:
    """Selected video stream identity within the source container."""

    stream_index: int
    codec_name: str
    track_uid: str | None = None


@dataclass(frozen=True, slots=True)
class SourceGeometry:
    """Validated source raster dimensions, SAR, frame count, and chroma alignment grid."""

    stored_width: int
    stored_height: int
    sar: Fraction
    frame_count: int
    grid: GridSpec
    active_x: int = 0
    active_width: int | None = None

    @property
    def active_columns(self) -> tuple[int, int]:
        """Half-open active column range in original stored pixels."""
        return self.active_x, self.active_x + self.active_stored_width

    @property
    def active_stored_width(self) -> int:
        return self.stored_width if self.active_width is None else self.active_width

    @property
    def active_left(self) -> Fraction:
        return self.active_x * self.sar

    @property
    def active_right(self) -> Fraction:
        return self.active_left + self.active_display_width

    @property
    def active_display_width(self) -> Fraction:
        return self.active_stored_width * self.sar

    @property
    def active_dar(self) -> Fraction:
        return self.active_display_width / self.display_height

    @property
    def display_width(self) -> Fraction:
        """Exact display width in stored-row units (stored_width * SAR)."""
        return Fraction(self.stored_width, 1) * self.sar

    @property
    def display_height(self) -> Fraction:
        """Exact display height in stored-row units (equals stored_height)."""
        return Fraction(self.stored_height, 1)

    @property
    def dar(self) -> Fraction:
        """Exact display aspect ratio (display_width / display_height)."""
        return self.display_width / self.display_height


@dataclass(frozen=True, slots=True)
class TargetSpec:
    """Target display aspect ratio and legal square-pixel output raster."""

    dar: Fraction
    output_width: int
    output_height: int
    grid: GridSpec


@dataclass(frozen=True, slots=True)
class AppliedRect:
    """Half-open display-space crop edges [left, right) x [top, bottom) after alignment."""

    left: Fraction
    top: Fraction
    right: Fraction
    bottom: Fraction

    @property
    def width(self) -> Fraction:
        """Exact display width of the crop."""
        return self.right - self.left

    @property
    def height(self) -> Fraction:
        """Exact display height of the crop."""
        return self.bottom - self.top


@dataclass(frozen=True, slots=True)
class ProtectedRegionEvidence:
    """Observed face bounding box in display space with shot-local weight and confidence."""

    frame_index: int
    track_id: int
    left: Fraction
    top: Fraction
    right: Fraction
    bottom: Fraction
    weight: Fraction
    confidence: Fraction
    eye_midpoint_y: Fraction | None = None


@dataclass(frozen=True, slots=True)
class ClippedObservation:
    """Per-observation clipping report when no aligned crop retains all protected regions."""

    frame_index: int
    track_id: int
    retained_fraction: Fraction
    weight: Fraction


@dataclass(frozen=True, slots=True)
class ShotPlan:
    """Shot decision; crop is the Phase 1 static reference on protected_regions."""

    start_frame: int
    end_frame_exclusive: int
    strategy: ShotStrategy
    crop: AppliedRect
    reason: CropReason
    protected_regions: tuple[ProtectedRegionEvidence, ...] = ()
    clipped_observations: tuple[ClippedObservation, ...] = ()
    applied_tops: tuple[int, ...] = ()
    composition_reason: CompositionReason | None = None
    composed_top: int | None = None
    refinement_reason: RefinementReason | None = None
    original_motion_tops: tuple[int, ...] = ()

    def crop_at_frame(self, frame_index: int) -> AppliedRect:
        """Return the applied rectangle at a presentation frame in this validated shot."""
        index = require_non_negative_int(frame_index, field="frame_index")
        if not self.start_frame <= index < self.end_frame_exclusive:
            raise PlanValidationError(f"frame_index {index} outside shot range")
        if self.applied_tops:
            top = Fraction(self.applied_tops[index - self.start_frame])
        elif self.composed_top is not None:
            top = Fraction(self.composed_top)
        else:
            return self.crop
        return AppliedRect(self.crop.left, top, self.crop.right, top + self.crop.height)

    def review(self) -> ShotReview:
        """Derive flags from saved face observations and the actual applied crop."""
        if not self.protected_regions:
            if self.reason in _KNOWN_NO_FACES:
                return ShotReview(
                    True,
                    (ReviewFlag.NO_FACES_DETECTED,),
                    (self.start_frame + self.end_frame_exclusive) // 2,
                )
            return ShotReview(False)

        first_track: dict[int, int] = {}
        multiple: set[int] = set()
        clipped: set[int] = set()
        low: int | None = None
        edge: int | None = None
        for region in self.protected_regions:
            frame = region.frame_index
            if first_track.setdefault(frame, region.track_id) != region.track_id:
                multiple.add(frame)
            crop = self.crop_at_frame(frame)
            clearance = min(
                region.left - crop.left,
                crop.right - region.right,
                region.top - crop.top,
                crop.bottom - region.bottom,
            )
            if clearance < 0:
                clipped.add(frame)
            if clearance <= 2:
                edge = frame if edge is None else min(edge, frame)
            if region.confidence < Fraction(7, 10):
                low = frame if low is None else min(low, frame)

        flags: list[ReviewFlag] = []
        if not clipped.isdisjoint(multiple):
            flags.append(ReviewFlag.MULTIPLE_FACES_CROPPED)
        if low is not None:
            flags.append(ReviewFlag.LOW_DETECTION_SCORE)
        if edge is not None:
            flags.append(ReviewFlag.EDGE_CLIPPING_RISK)
        representative = min(clipped) if clipped else low if low is not None else edge
        return ShotReview(True, tuple(flags), representative)


def _center_shot(
    shot: ShotPlan, geometry: SourceGeometry, *, composition_enabled: bool
) -> ShotPlan:
    height = int(shot.crop.height)
    top = Fraction(centered_crop_top(geometry, height))
    bottom = top + height
    clips: list[ClippedObservation] = []
    for region in shot.protected_regions:
        overlap = max(Fraction(0), min(region.bottom, bottom) - max(region.top, top))
        retained = overlap / (region.bottom - region.top)
        if retained < 1:
            clips.append(
                ClippedObservation(region.frame_index, region.track_id, retained, region.weight)
            )
    no_faces = not shot.protected_regions and shot.reason in _KNOWN_NO_FACES
    return replace(
        shot,
        strategy=ShotStrategy.STATIC,
        crop=replace(shot.crop, top=top, bottom=bottom),
        reason=CropReason.CENTER_OVERRIDE_NO_FACES if no_faces else CropReason.CENTER_OVERRIDE,
        clipped_observations=tuple(clips),
        applied_tops=(),
        composition_reason=CompositionReason.CENTER_OVERRIDE if composition_enabled else None,
        composed_top=None,
        refinement_reason=None,
        original_motion_tops=(),
    )


@dataclass(frozen=True, slots=True)
class CropPlan:
    """Versioned, source-bound crop plan ready for validation and single-pass replay."""

    schema_version: int
    source: SourceIdentity
    stream: StreamIdentity
    source_geometry: SourceGeometry
    target: TargetSpec
    shots: tuple[ShotPlan, ...]
    policy: PlanningPolicy = PlanningPolicy.STATIC_ONLY
    profile_id: str | None = None
    composition_profile_id: str | None = None
    refinement_profile_id: str | None = None

    def shot_at_frame(self, frame_index: int) -> ShotPlan:
        """Find the shot containing a presentation frame in this validated plan."""
        index = require_non_negative_int(frame_index, field="frame_index")
        if index >= self.source_geometry.frame_count:
            raise PlanValidationError(f"frame_index {index} outside plan range")
        return self.shots[bisect_right(self.shots, index, key=lambda shot: shot.start_frame) - 1]

    def crop_at_frame(self, frame_index: int) -> AppliedRect:
        """Return the applied rectangle at a presentation frame in this validated plan."""
        return self.shot_at_frame(frame_index).crop_at_frame(frame_index)

    def with_center_crop_override(self, shot_indices: list[int] | None = None) -> CropPlan:
        """Return a source-bound plan with selected (or all) shots centered without detection."""
        validate_crop_plan(self)
        indices: set[int] = set()
        for raw in shot_indices if shot_indices is not None else range(len(self.shots)):
            index = require_non_negative_int(raw, field="shot index")
            if index >= len(self.shots):
                raise PlanValidationError(f"shot index {index} is outside plan")
            indices.add(index)
        overridden = replace(
            self,
            shots=tuple(
                _center_shot(
                    shot,
                    self.source_geometry,
                    composition_enabled=self.composition_profile_id is not None,
                )
                if index in indices
                else shot
                for index, shot in enumerate(self.shots)
            ),
        )
        validate_crop_plan(overridden)
        return overridden


def compute_source_identity(
    source_path: str | os.PathLike[str], *, check: Callable[[], None] | None = None
) -> SourceIdentity:
    """Compute a content-addressed SourceIdentity for an existing non-empty file."""
    path = Path(source_path)
    with path.open("rb") as handle:
        byte_size = os.fstat(handle.fileno()).st_size
        if byte_size <= 0:
            raise PlanValidationError(f"Source file is empty: {path}")
        digest = hashlib.sha256()
        if check is not None:
            check()
        while chunk := handle.read(1024 * 1024):
            if check is not None:
                check()
            digest.update(chunk)
    return SourceIdentity(content_sha256=f"sha256:{digest.hexdigest()}", byte_size=byte_size)


def _validate_grid(grid: GridSpec, *, prefix: str) -> None:
    require_positive_int(grid.x_step, field=f"{prefix}.x_step")
    require_positive_int(grid.y_step, field=f"{prefix}.y_step")


def _validate_non_empty_token(raw: object, *, field: str) -> str:
    if not isinstance(raw, str) or not raw or raw != raw.strip():
        raise PlanValidationError(f"{field} must be a non-empty trimmed string")
    return raw


def _validate_sha256_digest(raw: object, *, field: str) -> None:
    if not isinstance(raw, str) or not _SHA256_RE.fullmatch(raw):
        raise PlanValidationError(f"{field} must match 'sha256:<64 lowercase hex chars>'")


def _validate_source_identity(source: SourceIdentity) -> None:
    _validate_sha256_digest(source.content_sha256, field="source.content_sha256")
    require_positive_int(source.byte_size, field="source.byte_size")


def _validate_stream_identity(stream: StreamIdentity) -> None:
    require_non_negative_int(stream.stream_index, field="stream.stream_index")
    _validate_non_empty_token(stream.codec_name, field="stream.codec_name")
    if stream.track_uid is not None:
        _validate_non_empty_token(stream.track_uid, field="stream.track_uid")


def _validate_source_geometry(geom: SourceGeometry) -> None:
    w = require_positive_int(geom.stored_width, field="source_geometry.stored_width")
    h = require_positive_int(geom.stored_height, field="source_geometry.stored_height")
    require_positive_rational(geom.sar, field="source_geometry.sar")
    require_positive_int(geom.frame_count, field="source_geometry.frame_count")
    _validate_grid(geom.grid, prefix="source_geometry.grid")
    x = require_non_negative_int(geom.active_x, field="source_geometry.active_x")
    if geom.active_width is not None:
        active = require_positive_int(geom.active_width, field="source_geometry.active_width")
        if x + active > w or active == w or x % geom.grid.x_step or active % geom.grid.x_step:
            raise PlanValidationError("Active columns must be a narrower, aligned source range")
    elif x:
        raise PlanValidationError("active_x requires active_width")
    if w % geom.grid.x_step != 0:
        raise PlanValidationError(
            f"source_geometry.stored_width ({w}) must be divisible by "
            f"source_geometry.grid.x_step ({geom.grid.x_step})"
        )
    if h % geom.grid.y_step != 0:
        raise PlanValidationError(
            f"source_geometry.stored_height ({h}) must be divisible by "
            f"source_geometry.grid.y_step ({geom.grid.y_step})"
        )


def _validate_target(target: TargetSpec, source_geom: SourceGeometry) -> None:
    dar = require_positive_rational(target.dar, field="target.dar")
    out_w = require_positive_int(target.output_width, field="target.output_width")
    out_h = require_positive_int(target.output_height, field="target.output_height")
    _validate_grid(target.grid, prefix="target.grid")
    if out_w % target.grid.x_step != 0:
        raise PlanValidationError(
            f"target.output_width ({out_w}) must be divisible by "
            f"target.grid.x_step ({target.grid.x_step})"
        )
    if out_h % target.grid.y_step != 0:
        raise PlanValidationError(
            f"target.output_height ({out_h}) must be divisible by "
            f"target.grid.y_step ({target.grid.y_step})"
        )
    if Fraction(out_w, out_h) != dar:
        raise PlanValidationError(
            f"target raster {out_w}x{out_h} does not match exact target.dar {encode_rational(dar)}"
        )
    if dar < source_geom.active_dar:
        raise PlanValidationError(
            f"target.dar ({encode_rational(dar)}) cannot be narrower than "
            f"active source DAR ({encode_rational(source_geom.active_dar)})"
        )


def _validate_applied_rect(
    rect: AppliedRect,
    *,
    source_geom: SourceGeometry,
    crop_height: int,
    prefix: str,
) -> None:
    left = parse_rational(rect.left, field=f"{prefix}.left")
    top = parse_rational(rect.top, field=f"{prefix}.top")
    right = parse_rational(rect.right, field=f"{prefix}.right")
    bottom = parse_rational(rect.bottom, field=f"{prefix}.bottom")

    if left != source_geom.active_left or right != source_geom.active_right:
        raise PlanValidationError(
            f"{prefix} must cover full display width of the active range "
            f"[{encode_rational(source_geom.active_left)}, "
            f"{encode_rational(source_geom.active_right)}), got "
            f"[{encode_rational(left)}, {encode_rational(right)})"
        )
    stored_left = left / source_geom.sar
    stored_right = right / source_geom.sar
    if stored_left.denominator != 1 or stored_right.denominator != 1:
        raise PlanValidationError(
            f"{prefix} horizontal edges do not map to integral stored columns"
        )
    if (
        stored_left.numerator % source_geom.grid.x_step != 0
        or (stored_right.numerator - stored_left.numerator) % source_geom.grid.x_step != 0
    ):
        raise PlanValidationError(
            f"{prefix} horizontal stored columns are not aligned to "
            f"x_step={source_geom.grid.x_step}"
        )

    if top.denominator != 1 or bottom.denominator != 1:
        raise PlanValidationError(f"{prefix} vertical edges must be exact integer stored rows")
    top_row = top.numerator
    bottom_row = bottom.numerator
    if not (0 <= top_row < bottom_row <= source_geom.stored_height):
        raise PlanValidationError(
            f"{prefix} vertical edges [{top_row}, {bottom_row}) out of bounds "
            f"[0, {source_geom.stored_height}]"
        )
    y_step = source_geom.grid.y_step
    if top_row % y_step != 0 or (bottom_row - top_row) % y_step != 0:
        raise PlanValidationError(
            f"{prefix} vertical edges [{top_row}, {bottom_row}) are not aligned to y_step={y_step}"
        )

    if bottom_row - top_row != crop_height:
        raise PlanValidationError(
            f"{prefix} height must equal the DAR-selected height {crop_height}"
        )


def _validate_shot(
    shot: ShotPlan,
    *,
    index: int,
    expected_start: int,
    source_geom: SourceGeometry,
    crop_height: int,
    policy: PlanningPolicy,
    composition_enabled: bool,
    headroom_enabled: bool,
    refinement_enabled: bool,
) -> int:
    prefix = f"shots[{index}]"
    start = require_non_negative_int(shot.start_frame, field=f"{prefix}.start_frame")
    end = require_positive_int(shot.end_frame_exclusive, field=f"{prefix}.end_frame_exclusive")
    if start >= end:
        raise PlanValidationError(
            f"{prefix} range [{start}, {end}) must be nonempty (start_frame < end_frame_exclusive)"
        )
    if start != expected_start:
        raise PlanValidationError(
            f"{prefix}.start_frame expected {expected_start}, got {start} (gap or overlap)"
        )
    if end > source_geom.frame_count:
        raise PlanValidationError(
            f"{prefix}.end_frame_exclusive ({end}) exceeds frame_count ({source_geom.frame_count})"
        )
    if not isinstance(cast(object, shot.strategy), ShotStrategy):
        raise PlanValidationError(f"{prefix}.strategy must be a ShotStrategy")
    raw_reason = cast(object, shot.reason)
    if not isinstance(raw_reason, CropReason):
        raise PlanValidationError(f"{prefix}.reason must be a CropReason, got {raw_reason!r}")

    _validate_applied_rect(
        shot.crop,
        source_geom=source_geom,
        crop_height=crop_height,
        prefix=f"{prefix}.crop",
    )
    dynamic = shot.strategy == ShotStrategy.DYNAMIC
    if dynamic != (shot.reason == CropReason.MOTION_SELECTED):
        raise PlanValidationError(f"{prefix}.strategy and reason disagree")
    if policy == PlanningPolicy.STATIC_ONLY and shot.reason not in (
        CropReason.CENTERED_NO_FACES,
        CropReason.ALL_FACES_RETAINED,
        CropReason.INFEASIBLE_BEST_RETENTION,
        *_CENTER_OVERRIDES,
    ):
        raise PlanValidationError(f"{prefix}.reason requires automatic planning policy")
    if dynamic:
        if len(shot.applied_tops) != end - start:
            raise PlanValidationError(f"{prefix}.applied_tops must cover every shot frame")
        legal_tops = legal_crop_tops(source_geom, crop_height)
        for offset, raw_top in enumerate(shot.applied_tops):
            field = f"{prefix}.applied_tops[{offset}]"
            if require_strict_int(raw_top, field=field) not in legal_tops:
                raise PlanValidationError(f"{field} is out of bounds or off-grid")
        if all(top == shot.applied_tops[0] for top in shot.applied_tops):
            raise PlanValidationError(f"{prefix}.applied_tops must move for a dynamic shot")
    elif shot.applied_tops:
        raise PlanValidationError(f"{prefix}.applied_tops must be omitted for a static shot")

    reason = cast(object, shot.composition_reason)
    if composition_enabled:
        if not isinstance(reason, CompositionReason):
            raise PlanValidationError(f"{prefix}.composition_reason required for composition")
        if dynamic != (reason == CompositionReason.MOVING_UNCHANGED):
            raise PlanValidationError(f"{prefix}.composition_reason and strategy disagree")
    elif reason is not None:
        raise PlanValidationError(f"{prefix}.composition_reason requires composition profile")
    if reason == CompositionReason.ADJUSTED:
        field = f"{prefix}.composed_top"
        top = require_strict_int(shot.composed_top, field=field)
        if top not in legal_crop_tops(source_geom, crop_height) or top == shot.crop.top:
            raise PlanValidationError(f"{field} must be a different legal aligned row")
    elif shot.composed_top is not None:
        raise PlanValidationError(f"{prefix}.composed_top requires an adjusted composition")

    overridden = shot.reason in _CENTER_OVERRIDES
    if overridden:
        if shot.crop.top != centered_crop_top(source_geom, crop_height):
            raise PlanValidationError(f"{prefix} center override must use the aligned center row")
        if composition_enabled and reason != CompositionReason.CENTER_OVERRIDE:
            raise PlanValidationError(f"{prefix} center override cannot have applied composition")
    elif reason == CompositionReason.CENTER_OVERRIDE:
        raise PlanValidationError(f"{prefix}.composition_reason requires center override")

    refinement = cast(object, shot.refinement_reason)
    if refinement_enabled and dynamic:
        if not isinstance(refinement, RefinementReason):
            raise PlanValidationError(f"{prefix}.refinement_reason required for moving refinement")
    elif refinement is not None:
        raise PlanValidationError(f"{prefix}.refinement_reason requires enabled moving refinement")
    if refinement == RefinementReason.ADJUSTED:
        field = f"{prefix}.original_motion_tops"
        original = shot.original_motion_tops
        if len(original) != end - start:
            raise PlanValidationError(f"{field} must cover every shot frame")
        legal = legal_crop_tops(source_geom, crop_height)
        for offset, raw_top in enumerate(original):
            if require_strict_int(raw_top, field=f"{field}[{offset}]") not in legal:
                raise PlanValidationError(f"{field}[{offset}] is out of bounds or off-grid")
        if original == shot.applied_tops or all(top == original[0] for top in original):
            raise PlanValidationError(f"{field} must be a different moving path")
    elif shot.original_motion_tops:
        raise PlanValidationError(f"{prefix}.original_motion_tops requires adjusted refinement")

    has_eyes = False
    for reg_idx, reg in enumerate(shot.protected_regions):
        reg_prefix = f"{prefix}.protected_regions[{reg_idx}]"
        f_idx = require_non_negative_int(reg.frame_index, field=f"{reg_prefix}.frame_index")
        if not (start <= f_idx < end):
            raise PlanValidationError(
                f"{reg_prefix}.frame_index ({f_idx}) outside shot range [{start}, {end})"
            )
        require_non_negative_int(reg.track_id, field=f"{reg_prefix}.track_id")
        r_left = require_non_negative_rational(reg.left, field=f"{reg_prefix}.left")
        r_top = require_non_negative_rational(reg.top, field=f"{reg_prefix}.top")
        r_right = require_positive_rational(reg.right, field=f"{reg_prefix}.right")
        r_bottom = require_positive_rational(reg.bottom, field=f"{reg_prefix}.bottom")
        if not source_geom.active_left <= r_left < r_right <= source_geom.active_right:
            raise PlanValidationError(f"{reg_prefix} horizontal bounds out of display width")
        if r_top >= r_bottom or r_bottom > source_geom.display_height:
            raise PlanValidationError(f"{reg_prefix} vertical bounds out of display height")
        if reg.eye_midpoint_y is not None:
            field = f"{reg_prefix}.eye_midpoint_y"
            eye_y = require_non_negative_rational(reg.eye_midpoint_y, field=field)
            if not (
                composition_enabled or (refinement_enabled and (dynamic or overridden))
            ) or not (r_top <= eye_y < r_bottom):
                raise PlanValidationError(
                    f"{field} requires composition evidence and must lie in the box"
                )
            has_eyes = True
        require_positive_rational(reg.weight, field=f"{reg_prefix}.weight")
        conf = require_positive_rational(reg.confidence, field=f"{reg_prefix}.confidence")
        if conf > 1:
            raise PlanValidationError(
                f"{reg_prefix}.confidence must be <= 1, got {encode_rational(conf)}"
            )

    if headroom_enabled and reason == CompositionReason.NO_USABLE_EYES:
        raise PlanValidationError(f"{prefix}.composition_reason does not apply to static headroom")
    if composition_enabled and not headroom_enabled and not dynamic and not overridden:
        if has_eyes == (reason == CompositionReason.NO_USABLE_EYES):
            raise PlanValidationError(f"{prefix}.composition_reason and eye evidence disagree")

    if (
        refinement_enabled
        and dynamic
        and has_eyes == (refinement == RefinementReason.NO_USABLE_EYES)
    ):
        raise PlanValidationError(f"{prefix}.refinement_reason and eye evidence disagree")

    for clip_idx, clip in enumerate(shot.clipped_observations):
        clip_prefix = f"{prefix}.clipped_observations[{clip_idx}]"
        c_idx = require_non_negative_int(clip.frame_index, field=f"{clip_prefix}.frame_index")
        if not (start <= c_idx < end):
            raise PlanValidationError(
                f"{clip_prefix}.frame_index ({c_idx}) outside shot range [{start}, {end})"
            )
        require_non_negative_int(clip.track_id, field=f"{clip_prefix}.track_id")
        retained = require_non_negative_rational(
            clip.retained_fraction,
            field=f"{clip_prefix}.retained_fraction",
        )
        if retained >= 1:
            raise PlanValidationError(
                f"{clip_prefix}.retained_fraction must be < 1 for clipped observations"
            )
        require_positive_rational(clip.weight, field=f"{clip_prefix}.weight")

    if (
        shot.reason in (CropReason.CENTERED_NO_FACES, CropReason.CENTER_OVERRIDE_NO_FACES)
        and shot.protected_regions
    ):
        raise PlanValidationError(
            f"{prefix} with reason {shot.reason.value!r} cannot carry protected_regions"
        )
    if (
        shot.reason
        in (
            CropReason.CENTERED_NO_FACES,
            CropReason.CENTER_OVERRIDE_NO_FACES,
            CropReason.ALL_FACES_RETAINED,
        )
        and shot.clipped_observations
    ):
        raise PlanValidationError(
            f"{prefix} with reason {shot.reason.value!r} cannot carry clipped_observations"
        )

    return end


def validate_crop_plan(plan: CropPlan) -> None:
    """Validate version, identities, geometry, complete frame coverage, and rectangles."""
    raw_version = cast(object, plan.schema_version)
    if isinstance(raw_version, bool) or not isinstance(raw_version, int):
        raise PlanVersionError(
            f"schema_version must be integer {PLAN_SCHEMA_VERSION}, "
            f"got {type(raw_version).__name__}"
        )
    if raw_version not in (PLAN_SCHEMA_VERSION, ACTIVE_BOUNDS_SCHEMA_VERSION):
        raise PlanVersionError(
            f"Unsupported crop plan schema_version {raw_version}; expected 4 or 5"
        )
    if (raw_version == ACTIVE_BOUNDS_SCHEMA_VERSION) != (
        plan.source_geometry.active_width is not None
    ):
        raise PlanVersionError("Schema 5 requires active bounds; schema 4 forbids them")

    _validate_source_identity(plan.source)
    _validate_stream_identity(plan.stream)
    _validate_source_geometry(plan.source_geometry)
    _validate_target(plan.target, plan.source_geometry)

    if not plan.shots:
        raise PlanValidationError("shots must contain at least one shot covering [0, frame_count)")

    if not isinstance(cast(object, plan.policy), PlanningPolicy):
        raise PlanValidationError("policy must be a PlanningPolicy")
    if plan.policy == PlanningPolicy.AUTO:
        _validate_non_empty_token(plan.profile_id, field="profile_id")
    elif plan.profile_id is not None:
        raise PlanValidationError("profile_id must be omitted for static-only planning")

    if plan.composition_profile_id is not None:
        _validate_non_empty_token(plan.composition_profile_id, field="composition_profile_id")

    headroom_enabled = plan.composition_profile_id in (
        STATIC_HEADROOM_V1_PROFILE_ID,
        STATIC_HEADROOM_PROFILE_ID,
    )
    if headroom_enabled and plan.policy != PlanningPolicy.STATIC_ONLY:
        raise PlanValidationError("static headroom profile requires static-only planning")

    if plan.refinement_profile_id is not None:
        _validate_non_empty_token(plan.refinement_profile_id, field="refinement_profile_id")
        if plan.policy != PlanningPolicy.AUTO:
            raise PlanValidationError("refinement profile requires AUTO policy")

    crop_height = select_crop_height(plan.source_geometry, plan.target.dar)
    expected_start = 0
    for idx, shot in enumerate(plan.shots):
        expected_start = _validate_shot(
            shot,
            index=idx,
            expected_start=expected_start,
            source_geom=plan.source_geometry,
            crop_height=crop_height,
            policy=plan.policy,
            composition_enabled=plan.composition_profile_id is not None,
            headroom_enabled=headroom_enabled,
            refinement_enabled=plan.refinement_profile_id is not None,
        )

    if expected_start != plan.source_geometry.frame_count:
        raise PlanValidationError(
            f"shots cover [0, {expected_start}), incomplete for "
            f"frame_count={plan.source_geometry.frame_count}"
        )


def validate_plan_for_source(
    plan: CropPlan,
    source_path: str | os.PathLike[str],
    *,
    stream: StreamIdentity | None = None,
    check: Callable[[], None] | None = None,
) -> None:
    """Validate a crop plan and confirm it matches the source file bytes and optional stream."""
    validate_crop_plan(plan)
    try:
        actual_source = compute_source_identity(source_path, check=check)
    except OSError as exc:
        raise SourceMismatchError(f"Unable to read source file {source_path!s}: {exc}") from exc
    if actual_source != plan.source:
        raise SourceMismatchError(
            f"Source content mismatch: plan expects {plan.source.content_sha256} "
            f"({plan.source.byte_size} bytes), got {actual_source.content_sha256} "
            f"({actual_source.byte_size} bytes)"
        )
    if stream is not None and stream != plan.stream:
        raise SourceMismatchError(
            f"Selected stream mismatch: plan expects {plan.stream}, got {stream}"
        )


def _grid_to_dict(grid: GridSpec) -> dict[str, int]:
    return {"x_step": grid.x_step, "y_step": grid.y_step}


def plan_to_dict(plan: CropPlan) -> dict[str, object]:
    """Validate and serialize a CropPlan into canonical JSON-compatible primitives."""
    validate_crop_plan(plan)
    stream_dict: dict[str, object] = {
        "stream_index": plan.stream.stream_index,
        "codec_name": plan.stream.codec_name,
    }
    if plan.stream.track_uid is not None:
        stream_dict["track_uid"] = plan.stream.track_uid

    shots_list: list[dict[str, object]] = []
    for shot in plan.shots:
        shot_dict: dict[str, object] = {
            "start_frame": shot.start_frame,
            "end_frame_exclusive": shot.end_frame_exclusive,
            "strategy": shot.strategy.value,
            "crop": {
                "left": encode_rational(shot.crop.left),
                "top": encode_rational(shot.crop.top),
                "right": encode_rational(shot.crop.right),
                "bottom": encode_rational(shot.crop.bottom),
            },
            "reason": shot.reason.value,
        }
        if shot.applied_tops:
            shot_dict["applied_tops"] = list(shot.applied_tops)
        if shot.composition_reason is not None:
            shot_dict["composition_reason"] = shot.composition_reason.value
        if shot.composed_top is not None:
            shot_dict["composed_top"] = shot.composed_top
        if shot.refinement_reason is not None:
            shot_dict["refinement_reason"] = shot.refinement_reason.value
        if shot.original_motion_tops:
            shot_dict["original_motion_tops"] = list(shot.original_motion_tops)
        if shot.protected_regions:
            shot_dict["protected_regions"] = [
                {
                    "frame_index": reg.frame_index,
                    "track_id": reg.track_id,
                    "left": encode_rational(reg.left),
                    "top": encode_rational(reg.top),
                    "right": encode_rational(reg.right),
                    "bottom": encode_rational(reg.bottom),
                    "weight": encode_rational(reg.weight),
                    "confidence": encode_rational(reg.confidence),
                    **(
                        {"eye_midpoint_y": encode_rational(reg.eye_midpoint_y)}
                        if reg.eye_midpoint_y is not None
                        else {}
                    ),
                }
                for reg in shot.protected_regions
            ]
        if shot.clipped_observations:
            shot_dict["clipped_observations"] = [
                {
                    "frame_index": clip.frame_index,
                    "track_id": clip.track_id,
                    "retained_fraction": encode_rational(clip.retained_fraction),
                    "weight": encode_rational(clip.weight),
                }
                for clip in shot.clipped_observations
            ]
        shots_list.append(shot_dict)

    geom = plan.source_geometry
    geometry: dict[str, object] = {
        "stored_width": geom.stored_width,
        "stored_height": geom.stored_height,
        "sar": encode_rational(geom.sar),
        "frame_count": geom.frame_count,
        "grid": _grid_to_dict(geom.grid),
    }
    if geom.active_width is not None:
        geometry.update(active_x=geom.active_x, active_width=geom.active_width)

    payload: dict[str, object] = {
        "schema_version": plan.schema_version,
        "policy": plan.policy.value,
        "source": {
            "content_sha256": plan.source.content_sha256,
            "byte_size": plan.source.byte_size,
        },
        "stream": stream_dict,
        "source_geometry": geometry,
        "target": {
            "dar": encode_rational(plan.target.dar),
            "output_width": plan.target.output_width,
            "output_height": plan.target.output_height,
            "grid": _grid_to_dict(plan.target.grid),
        },
        "shots": shots_list,
    }
    if plan.profile_id is not None:
        payload["profile_id"] = plan.profile_id
    if plan.composition_profile_id is not None:
        payload["composition_profile_id"] = plan.composition_profile_id
    if plan.refinement_profile_id is not None:
        payload["refinement_profile_id"] = plan.refinement_profile_id
    return payload


def _require_mapping(
    raw: object,
    *,
    field: str,
    allowed_keys: frozenset[str],
    required_keys: frozenset[str],
) -> Mapping[str, object]:
    if not isinstance(raw, Mapping):
        raise PlanValidationError(f"{field} must be a JSON object, got {type(raw).__name__}")
    raw_map = cast(Mapping[object, object], raw)
    keys: set[str] = set()
    for key in raw_map:
        if not isinstance(key, str):
            raise PlanValidationError(f"{field} contains non-string key {key!r}")
        keys.add(key)
    missing = sorted(required_keys - keys)
    if missing:
        raise PlanValidationError(f"{field} missing required keys: {', '.join(missing)}")
    extra = sorted(keys - allowed_keys)
    if extra:
        raise PlanValidationError(f"{field} contains unexpected keys: {', '.join(extra)}")
    return cast(Mapping[str, object], raw_map)


def _require_list(raw: object, *, field: str) -> list[object]:
    if not isinstance(raw, list):
        raise PlanValidationError(f"{field} must be a JSON array, got {type(raw).__name__}")
    return cast(list[object], raw)


def _parse_grid(raw: object, *, field: str) -> GridSpec:
    obj = _require_mapping(
        raw,
        field=field,
        allowed_keys=frozenset({"x_step", "y_step"}),
        required_keys=frozenset({"x_step", "y_step"}),
    )
    return GridSpec(
        x_step=require_positive_int(obj["x_step"], field=f"{field}.x_step"),
        y_step=require_positive_int(obj["y_step"], field=f"{field}.y_step"),
    )


def _parse_protected_region(raw: object, *, field: str) -> ProtectedRegionEvidence:
    keys = frozenset(
        {"frame_index", "track_id", "left", "top", "right", "bottom", "weight", "confidence"}
    )
    obj = _require_mapping(
        raw, field=field, allowed_keys=keys | {"eye_midpoint_y"}, required_keys=keys
    )
    return ProtectedRegionEvidence(
        frame_index=require_non_negative_int(obj["frame_index"], field=f"{field}.frame_index"),
        track_id=require_non_negative_int(obj["track_id"], field=f"{field}.track_id"),
        left=require_non_negative_rational(obj["left"], field=f"{field}.left"),
        top=require_non_negative_rational(obj["top"], field=f"{field}.top"),
        right=require_positive_rational(obj["right"], field=f"{field}.right"),
        bottom=require_positive_rational(obj["bottom"], field=f"{field}.bottom"),
        weight=require_positive_rational(obj["weight"], field=f"{field}.weight"),
        confidence=require_positive_rational(obj["confidence"], field=f"{field}.confidence"),
        eye_midpoint_y=(
            require_non_negative_rational(obj["eye_midpoint_y"], field=f"{field}.eye_midpoint_y")
            if "eye_midpoint_y" in obj
            else None
        ),
    )


def _parse_clipped_observation(raw: object, *, field: str) -> ClippedObservation:
    keys = frozenset({"frame_index", "track_id", "retained_fraction", "weight"})
    obj = _require_mapping(raw, field=field, allowed_keys=keys, required_keys=keys)
    return ClippedObservation(
        frame_index=require_non_negative_int(obj["frame_index"], field=f"{field}.frame_index"),
        track_id=require_non_negative_int(obj["track_id"], field=f"{field}.track_id"),
        retained_fraction=require_non_negative_rational(
            obj["retained_fraction"], field=f"{field}.retained_fraction"
        ),
        weight=require_positive_rational(obj["weight"], field=f"{field}.weight"),
    )


def plan_from_dict(raw: object) -> CropPlan:
    """Deserialize and validate a CropPlan from decoded JSON objects."""
    if not isinstance(raw, Mapping):
        raise PlanValidationError(f"CropPlan root must be a JSON object, got {type(raw).__name__}")
    raw_root = cast(Mapping[object, object], raw)
    if "schema_version" not in raw_root:
        raise PlanVersionError("Missing required 'schema_version'")
    raw_version = raw_root["schema_version"]
    if isinstance(raw_version, bool) or not isinstance(raw_version, int):
        raise PlanVersionError(
            f"schema_version must be integer {PLAN_SCHEMA_VERSION}, "
            f"got {type(raw_version).__name__}"
        )
    if raw_version not in (PLAN_SCHEMA_VERSION, ACTIVE_BOUNDS_SCHEMA_VERSION):
        raise PlanVersionError(
            f"Unsupported crop plan schema_version {raw_version}; expected 4 or 5"
        )

    root_keys = frozenset(
        {"schema_version", "policy", "source", "stream", "source_geometry", "target", "shots"}
    )
    root = _require_mapping(
        raw_root,
        field="plan",
        allowed_keys=root_keys | {"profile_id", "composition_profile_id", "refinement_profile_id"},
        required_keys=root_keys,
    )
    raw_policy = root["policy"]
    if not isinstance(raw_policy, str):
        raise PlanValidationError("policy must be a string")
    try:
        policy = PlanningPolicy(raw_policy)
    except ValueError as exc:
        raise PlanValidationError(f"Unknown policy: {raw_policy!r}") from exc
    profile_id = (
        _validate_non_empty_token(root["profile_id"], field="profile_id")
        if "profile_id" in root
        else None
    )

    src_keys = frozenset({"content_sha256", "byte_size"})
    src_obj = _require_mapping(
        root["source"], field="source", allowed_keys=src_keys, required_keys=src_keys
    )
    raw_sha = src_obj["content_sha256"]
    if not isinstance(raw_sha, str):
        raise PlanValidationError("source.content_sha256 must be a string")
    source = SourceIdentity(
        content_sha256=raw_sha,
        byte_size=require_positive_int(src_obj["byte_size"], field="source.byte_size"),
    )

    stream_obj = _require_mapping(
        root["stream"],
        field="stream",
        allowed_keys=frozenset({"stream_index", "codec_name", "track_uid"}),
        required_keys=frozenset({"stream_index", "codec_name"}),
    )
    raw_codec = stream_obj["codec_name"]
    if not isinstance(raw_codec, str):
        raise PlanValidationError("stream.codec_name must be a string")
    raw_uid = stream_obj.get("track_uid")
    if raw_uid is not None and not isinstance(raw_uid, str):
        raise PlanValidationError("stream.track_uid must be a string or null")
    stream = StreamIdentity(
        stream_index=require_non_negative_int(
            stream_obj["stream_index"], field="stream.stream_index"
        ),
        codec_name=raw_codec,
        track_uid=raw_uid,
    )

    geom_keys = frozenset({"stored_width", "stored_height", "sar", "frame_count", "grid"})
    has_active = raw_version == ACTIVE_BOUNDS_SCHEMA_VERSION
    if has_active:
        geom_keys |= {"active_x", "active_width"}
    geom_obj = _require_mapping(
        root["source_geometry"],
        field="source_geometry",
        allowed_keys=geom_keys,
        required_keys=geom_keys,
    )
    source_geometry = SourceGeometry(
        stored_width=require_positive_int(
            geom_obj["stored_width"], field="source_geometry.stored_width"
        ),
        stored_height=require_positive_int(
            geom_obj["stored_height"], field="source_geometry.stored_height"
        ),
        sar=require_positive_rational(geom_obj["sar"], field="source_geometry.sar"),
        frame_count=require_positive_int(
            geom_obj["frame_count"], field="source_geometry.frame_count"
        ),
        grid=_parse_grid(geom_obj["grid"], field="source_geometry.grid"),
        active_x=require_non_negative_int(geom_obj["active_x"], field="active_x")
        if has_active
        else 0,
        active_width=require_positive_int(geom_obj["active_width"], field="active_width")
        if has_active
        else None,
    )

    tgt_keys = frozenset({"dar", "output_width", "output_height", "grid"})
    tgt_obj = _require_mapping(
        root["target"], field="target", allowed_keys=tgt_keys, required_keys=tgt_keys
    )
    target = TargetSpec(
        dar=require_positive_rational(tgt_obj["dar"], field="target.dar"),
        output_width=require_positive_int(tgt_obj["output_width"], field="target.output_width"),
        output_height=require_positive_int(tgt_obj["output_height"], field="target.output_height"),
        grid=_parse_grid(tgt_obj["grid"], field="target.grid"),
    )

    raw_shots = _require_list(root["shots"], field="shots")
    shots: list[ShotPlan] = []
    shot_req = frozenset({"start_frame", "end_frame_exclusive", "strategy", "crop", "reason"})
    shot_allowed = shot_req | frozenset(
        {
            "protected_regions",
            "clipped_observations",
            "applied_tops",
            "composition_reason",
            "composed_top",
            "refinement_reason",
            "original_motion_tops",
        }
    )
    rect_keys = frozenset({"left", "top", "right", "bottom"})
    for idx, raw_shot in enumerate(raw_shots):
        s_field = f"shots[{idx}]"
        s_obj = _require_mapping(
            raw_shot, field=s_field, allowed_keys=shot_allowed, required_keys=shot_req
        )
        raw_strategy = s_obj["strategy"]
        if not isinstance(raw_strategy, str):
            raise PlanValidationError(f"{s_field}.strategy must be a string")
        try:
            strategy = ShotStrategy(raw_strategy)
        except ValueError as exc:
            raise PlanValidationError(f"{s_field}.strategy unsupported: {raw_strategy!r}") from exc

        raw_reason = s_obj["reason"]
        if not isinstance(raw_reason, str):
            raise PlanValidationError(f"{s_field}.reason must be a string")
        try:
            reason = CropReason(raw_reason)
        except ValueError as exc:
            raise PlanValidationError(f"{s_field}.reason unknown: {raw_reason!r}") from exc

        c_obj = _require_mapping(
            s_obj["crop"],
            field=f"{s_field}.crop",
            allowed_keys=rect_keys,
            required_keys=rect_keys,
        )
        crop = AppliedRect(
            left=parse_rational(c_obj["left"], field=f"{s_field}.crop.left"),
            top=parse_rational(c_obj["top"], field=f"{s_field}.crop.top"),
            right=parse_rational(c_obj["right"], field=f"{s_field}.crop.right"),
            bottom=parse_rational(c_obj["bottom"], field=f"{s_field}.crop.bottom"),
        )

        regions: list[ProtectedRegionEvidence] = []
        if "protected_regions" in s_obj:
            for reg_idx, raw_reg in enumerate(
                _require_list(s_obj["protected_regions"], field=f"{s_field}.protected_regions")
            ):
                regions.append(
                    _parse_protected_region(
                        raw_reg, field=f"{s_field}.protected_regions[{reg_idx}]"
                    )
                )

        clipped: list[ClippedObservation] = []
        if "clipped_observations" in s_obj:
            for clip_idx, raw_clip in enumerate(
                _require_list(
                    s_obj["clipped_observations"], field=f"{s_field}.clipped_observations"
                )
            ):
                clipped.append(
                    _parse_clipped_observation(
                        raw_clip, field=f"{s_field}.clipped_observations[{clip_idx}]"
                    )
                )

        applied_tops: tuple[int, ...] = ()
        if "applied_tops" in s_obj:
            if strategy == ShotStrategy.STATIC:
                raise PlanValidationError(
                    f"{s_field}.applied_tops must be omitted for a static shot"
                )
            field = f"{s_field}.applied_tops"
            applied_tops = tuple(
                require_strict_int(top, field=f"{field}[{offset}]")
                for offset, top in enumerate(_require_list(s_obj["applied_tops"], field=field))
            )

        composition_reason = None
        if "composition_reason" in s_obj:
            value = s_obj["composition_reason"]
            if not isinstance(value, str):
                raise PlanValidationError(f"{s_field}.composition_reason must be a string")
            try:
                composition_reason = CompositionReason(value)
            except ValueError as exc:
                raise PlanValidationError(
                    f"{s_field}.composition_reason unknown: {value!r}"
                ) from exc
        composed_top = (
            require_strict_int(s_obj["composed_top"], field=f"{s_field}.composed_top")
            if "composed_top" in s_obj
            else None
        )
        refinement_reason = None
        if "refinement_reason" in s_obj:
            value = s_obj["refinement_reason"]
            if not isinstance(value, str):
                raise PlanValidationError(f"{s_field}.refinement_reason must be a string")
            try:
                refinement_reason = RefinementReason(value)
            except ValueError as exc:
                raise PlanValidationError(
                    f"{s_field}.refinement_reason unknown: {value!r}"
                ) from exc
        original_motion_tops: tuple[int, ...] = ()
        if "original_motion_tops" in s_obj:
            field = f"{s_field}.original_motion_tops"
            if refinement_reason != RefinementReason.ADJUSTED:
                raise PlanValidationError(f"{field} requires adjusted refinement")
            original_motion_tops = tuple(
                require_strict_int(top, field=f"{field}[{offset}]")
                for offset, top in enumerate(
                    _require_list(s_obj["original_motion_tops"], field=field)
                )
            )
        shots.append(
            ShotPlan(
                start_frame=require_non_negative_int(
                    s_obj["start_frame"], field=f"{s_field}.start_frame"
                ),
                end_frame_exclusive=require_positive_int(
                    s_obj["end_frame_exclusive"], field=f"{s_field}.end_frame_exclusive"
                ),
                strategy=strategy,
                crop=crop,
                reason=reason,
                protected_regions=tuple(regions),
                clipped_observations=tuple(clipped),
                applied_tops=applied_tops,
                composition_reason=composition_reason,
                composed_top=composed_top,
                refinement_reason=refinement_reason,
                original_motion_tops=original_motion_tops,
            )
        )

    plan = CropPlan(
        schema_version=require_strict_int(raw_version, field="schema_version"),
        source=source,
        stream=stream,
        source_geometry=source_geometry,
        target=target,
        shots=tuple(shots),
        policy=policy,
        profile_id=profile_id,
        composition_profile_id=(
            _validate_non_empty_token(
                root["composition_profile_id"], field="composition_profile_id"
            )
            if "composition_profile_id" in root
            else None
        ),
        refinement_profile_id=(
            _validate_non_empty_token(root["refinement_profile_id"], field="refinement_profile_id")
            if "refinement_profile_id" in root
            else None
        ),
    )
    validate_crop_plan(plan)
    return plan


def dump_plan_json(plan: CropPlan, *, indent: int | None = 2) -> str:
    """Serialize a validated CropPlan to canonical JSON text."""
    payload = plan_to_dict(plan)
    return json.dumps(payload, indent=indent)


def _reject_json_constant(token: str) -> NoReturn:
    raise PlanValidationError(f"Invalid non-standard JSON constant: {token}")


def load_plan_json(raw_json: str | bytes) -> CropPlan:
    """Parse and validate a CropPlan from JSON text or UTF-8 bytes."""
    try:
        decoded: object = json.loads(raw_json, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise PlanValidationError(f"Malformed crop plan JSON: {exc}") from exc
    return plan_from_dict(decoded)
