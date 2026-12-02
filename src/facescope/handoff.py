"""Dependency-neutral planning-clip binding and the version 1 static crop handoff."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from typing import Final, cast

from facescope._limits import check_media_raster
from facescope.errors import PlanValidationError, PlanVersionError, SourceMismatchError
from facescope.geometry import select_crop_height, select_output_raster
from facescope.plan import (
    PLAN_SCHEMA_VERSION,
    CropPlan,
    GridSpec,
    ShotPlan,
    SourceGeometry,
    SourceIdentity,
    StreamIdentity,
    TargetSpec,
    _reject_json_constant,  # pyright: ignore[reportPrivateUsage]
    _require_list,  # pyright: ignore[reportPrivateUsage]
    _require_mapping,  # pyright: ignore[reportPrivateUsage]
    _validate_sha256_digest,  # pyright: ignore[reportPrivateUsage]
    _validate_source_geometry,  # pyright: ignore[reportPrivateUsage]
    _validate_source_identity,  # pyright: ignore[reportPrivateUsage]
    _validate_stream_identity,  # pyright: ignore[reportPrivateUsage]
    validate_crop_plan,
)
from facescope.rationals import (
    encode_rational,
    require_non_negative_int,
    require_positive_int,
    require_positive_rational,
    require_strict_int,
)

CROP_EXPORT_VERSION: Final[int] = 1


@dataclass(frozen=True, slots=True)
class PlanningClip:
    """Identity and adapter-verified facts of the exact post-cleanup progressive CFR clip."""

    source: SourceIdentity
    stream: StreamIdentity
    graph_sha256: str
    width: int
    height: int
    pixel_format: str
    sar: Fraction
    frame_rate: Fraction
    frame_count: int

    @property
    def geometry(self) -> SourceGeometry:
        """Return the cleaned clip's own stored raster and chroma alignment."""
        match self.pixel_format:
            case "yuv420p":
                grid = GridSpec(2, 2)
            case "yuv422p":
                grid = GridSpec(2, 1)
            case "yuv444p":
                grid = GridSpec(1, 1)
            case _:
                raise PlanValidationError(f"Unsupported planning clip format {self.pixel_format!r}")
        return SourceGeometry(self.width, self.height, self.sar, self.frame_count, grid)

    def validate(self) -> None:
        """Validate clip facts; the adapter certifies fidelity to the actual cleanup graph."""
        _validate_source_identity(self.source)
        _validate_stream_identity(self.stream)
        _validate_sha256_digest(self.graph_sha256, field="clip.graph_sha256")
        for field, value in (("clip.sar", self.sar), ("clip.frame_rate", self.frame_rate)):
            if not isinstance(cast(object, value), Fraction) or value <= 0:
                raise PlanValidationError(f"{field} must be a positive Fraction")
        geometry = self.geometry
        _validate_source_geometry(geometry)
        check_media_raster(
            self.width, self.height, label="Planning clip", error=PlanValidationError
        )


@dataclass(frozen=True, slots=True)
class FrameCropPlan:
    """Crop decisions on a bound planning clip, not on the original on-disk frames."""

    clip: PlanningClip
    target: TargetSpec
    shots: tuple[ShotPlan, ...]

    def _checked_plan(self) -> CropPlan:
        self.clip.validate()
        for index, shot in enumerate(self.shots):
            if shot.applied_tops and any(top != shot.applied_tops[0] for top in shot.applied_tops):
                raise PlanValidationError(
                    f"Crop export does not support in-shot motion (shot {index})"
                )
            if shot.composed_top is not None or shot.composition_reason is not None:
                raise PlanValidationError(
                    f"Crop export does not support composition (shot {index})"
                )
        plan = CropPlan(
            PLAN_SCHEMA_VERSION,
            self.clip.source,
            self.clip.stream,
            self.clip.geometry,
            self.target,
            self.shots,
        )
        validate_crop_plan(plan)
        return plan

    def with_center_crop_override(self, shot_indices: list[int] | None = None) -> FrameCropPlan:
        """Center selected or all shots while keeping the cleaned-clip binding."""
        centered = self._checked_plan().with_center_crop_override(shot_indices)
        return replace(self, shots=centered.shots)

    def export_static(self) -> StaticCropExport:
        """Export aligned stored-pixel rectangles for this exact clip."""
        plan = self._checked_plan()
        spans = tuple(
            StoredCropSpan(
                shot.start_frame,
                shot.end_frame_exclusive,
                0,
                int(shot.crop.top),
                plan.source_geometry.stored_width,
                int(shot.crop.height),
            )
            for shot in plan.shots
        )
        exported = StaticCropExport(
            CROP_EXPORT_VERSION,
            self.clip,
            self.target.output_width,
            self.target.output_height,
            spans,
        )
        validate_crop_export(exported, expected_clip=self.clip)
        return exported


@dataclass(frozen=True, slots=True)
class StoredCropSpan:
    """Apply one stored-pixel rectangle over a zero-based, half-open frame range."""

    start_frame: int
    end_frame_exclusive: int
    left: int
    top: int
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class StaticCropExport:
    """Versioned rectangle handoff with one square-pixel output raster."""

    version: int
    clip: PlanningClip
    output_width: int
    output_height: int
    spans: tuple[StoredCropSpan, ...]


def _check_version(raw: object) -> int:
    if type(raw) is not int or raw != CROP_EXPORT_VERSION:
        raise PlanVersionError(f"Unsupported crop export version {raw!r}; expected 1")
    return raw


def validate_crop_export(exported: StaticCropExport, *, expected_clip: PlanningClip) -> None:
    """Validate the contract and reject stale identities or cleaned-clip facts."""
    _check_version(exported.version)
    expected_clip.validate()
    clip = exported.clip
    clip.validate()
    if clip.source != expected_clip.source:
        raise SourceMismatchError("Crop export original source identity changed")
    if clip.stream != expected_clip.stream:
        raise SourceMismatchError("Crop export selected stream identity changed")
    if clip.graph_sha256 != expected_clip.graph_sha256:
        raise SourceMismatchError("Crop export resolved graph identity changed")
    if clip != expected_clip:
        raise SourceMismatchError("Crop export cleaned clip facts changed")

    geometry = clip.geometry
    width = require_positive_int(exported.output_width, field="output.width")
    height = require_positive_int(exported.output_height, field="output.height")
    check_media_raster(width, height, label="Export output", error=PlanValidationError)
    dar = Fraction(width, height)
    selected = select_output_raster(geometry, dar, geometry.grid)
    if (width, height) != (selected.output_width, selected.output_height):
        raise PlanValidationError("Export output must use the aligned FaceScope target raster")
    crop_height = select_crop_height(geometry, dar)
    end = 0
    for index, span in enumerate(exported.spans):
        for key in ("start_frame", "end_frame_exclusive", "left", "top", "width", "height"):
            require_non_negative_int(getattr(span, key), field=f"spans[{index}].{key}")
        if span.start_frame != end or not end < span.end_frame_exclusive <= clip.frame_count:
            raise PlanValidationError(f"Spans do not partition the clip at span {index}")
        if (
            span.left != 0
            or span.width != clip.width
            or span.height != crop_height
            or span.top + span.height > clip.height
            or span.top % geometry.grid.y_step
        ):
            raise PlanValidationError(f"Span {index} must be a full-width, in-bounds aligned crop")
        end = span.end_frame_exclusive
    if end != clip.frame_count:
        raise PlanValidationError("Spans must cover the entire planning clip")


def _fields(raw: object, field: str, *keys: str) -> Mapping[str, object]:
    fields = frozenset(keys)
    return _require_mapping(raw, field=field, allowed_keys=fields, required_keys=fields)


def _string(raw: object, field: str) -> str:
    if not isinstance(raw, str):
        raise PlanValidationError(f"{field} must be a string")
    return raw


def dump_crop_export_json(exported: StaticCropExport, *, indent: int | None = 2) -> str:
    """Serialize the separate v1 crop handoff as JSON (not a native replay plan)."""
    clip = exported.clip
    validate_crop_export(exported, expected_clip=clip)
    payload = {
        "version": exported.version,
        "clip": {
            "source": asdict(clip.source),
            "stream": asdict(clip.stream),
            "graph_sha256": clip.graph_sha256,
            "width": clip.width,
            "height": clip.height,
            "pixel_format": clip.pixel_format,
            "sar": encode_rational(clip.sar),
            "frame_rate": encode_rational(clip.frame_rate),
            "frame_count": clip.frame_count,
        },
        "output": {"width": exported.output_width, "height": exported.output_height, "sar": "1/1"},
        "spans": [asdict(span) for span in exported.spans],
    }
    return json.dumps(payload, indent=indent, allow_nan=False)


def load_crop_export_json(
    raw_json: str | bytes, *, expected_clip: PlanningClip
) -> StaticCropExport:
    """Parse an exported JSON contract and verify it against a fresh render-graph binding."""
    try:
        raw = cast(object, json.loads(raw_json, parse_constant=_reject_json_constant))
    except (ValueError, UnicodeError) as exc:
        raise PlanValidationError(f"Invalid crop export JSON: {exc}") from exc
    root = _fields(raw, "export", "version", "clip", "output", "spans")
    version = _check_version(root["version"])
    geometry = _fields(
        root["clip"],
        "clip",
        "source",
        "stream",
        "graph_sha256",
        "width",
        "height",
        "pixel_format",
        "sar",
        "frame_rate",
        "frame_count",
    )
    source = _fields(geometry["source"], "clip.source", "content_sha256", "byte_size")
    stream = _fields(geometry["stream"], "clip.stream", "stream_index", "codec_name", "track_uid")
    uid = stream["track_uid"]
    clip = PlanningClip(
        SourceIdentity(
            _string(source["content_sha256"], "clip.source.content_sha256"),
            require_positive_int(source["byte_size"], field="clip.source.byte_size"),
        ),
        StreamIdentity(
            require_non_negative_int(stream["stream_index"], field="clip.stream.stream_index"),
            _string(stream["codec_name"], "clip.stream.codec_name"),
            None if uid is None else _string(uid, "clip.stream.track_uid"),
        ),
        _string(geometry["graph_sha256"], "clip.graph_sha256"),
        require_positive_int(geometry["width"], field="clip.width"),
        require_positive_int(geometry["height"], field="clip.height"),
        _string(geometry["pixel_format"], "clip.pixel_format"),
        require_positive_rational(geometry["sar"], field="clip.sar"),
        require_positive_rational(geometry["frame_rate"], field="clip.frame_rate"),
        require_positive_int(geometry["frame_count"], field="clip.frame_count"),
    )
    output = _fields(root["output"], "output", "width", "height", "sar")
    if output["sar"] != "1/1":
        raise PlanValidationError("Crop export output must have square pixels (SAR 1/1)")
    spans: list[StoredCropSpan] = []
    keys = ("start_frame", "end_frame_exclusive", "left", "top", "width", "height")
    for index, span in enumerate(_require_list(root["spans"], field="spans")):
        field = f"spans[{index}]"
        row = _fields(span, field, *keys)
        start, end, left, top, width, height = (
            require_non_negative_int(row[key], field=f"{field}.{key}") for key in keys
        )
        spans.append(StoredCropSpan(start, end, left, top, width, height))
    exported = StaticCropExport(
        version,
        clip,
        require_strict_int(output["width"], field="output.width"),
        require_strict_int(output["height"], field="output.height"),
        tuple(spans),
    )
    validate_crop_export(exported, expected_clip=expected_clip)
    return exported
