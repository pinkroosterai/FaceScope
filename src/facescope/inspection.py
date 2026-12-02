"""Trustworthy source inspection and D9 profile preflight for MKV media."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from array import array
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import cast, overload

from facescope._limits import (
    MAX_MEDIA_PIXELS,
    MAX_MEDIA_SIDE,
    MAX_PROBE_BYTES,
    check_frame_count,
    check_frame_limit,
    check_media_raster,
)
from facescope._media import media_pipe, run_media
from facescope.errors import FaceScopeError, InspectionError, PlanValidationError
from facescope.plan import (
    GridSpec,
    SourceGeometry,
    SourceIdentity,
    StreamIdentity,
    compute_source_identity,
)
from facescope.progress import ExecutionControl, ProgressEvent, ProgressStage

_HDR_TRANSFERS = frozenset({"smpte2084", "arib-std-b67", "smpte428"})
_HDR_PRIMARIES = frozenset({"bt2020"})
_HDR_SPACES = frozenset({"bt2020nc", "bt2020c"})
_HDR_SIDE_DATA = frozenset(
    {
        "Mastering display metadata",
        "Content light level metadata",
        "DOVI configuration record",
        "HDR10+ Dynamic Metadata",
    }
)


@dataclass(frozen=True, slots=True)
class ColorInterpretation:
    """Validated SDR color interpretation tags carried by the video stream."""

    color_range: str | None
    color_primaries: str | None
    color_transfer: str | None
    color_space: str | None
    chroma_location: str | None
    bits_per_raw_sample: int | None


@dataclass(frozen=True, slots=True)
class ContainerStreamInfo:
    """Metadata inventory entry for any stream in the container."""

    stream_index: int
    codec_type: str
    codec_name: str
    language: str | None
    title: str | None
    start_time: Fraction | None
    dispositions: tuple[str, ...]
    filename: str | None
    mimetype: str | None


@dataclass(frozen=True, slots=True)
class ChapterInfo:
    """Container chapter entry."""

    chapter_id: int
    start_time: Fraction
    end_time: Fraction
    title: str | None


class _PresentationTimes(Sequence[Fraction]):
    """Read-only view of the exact microsecond clock reported by ffprobe."""

    def __init__(self, ticks: array[int]) -> None:
        self._ticks = ticks

    def __len__(self) -> int:
        return len(self._ticks)

    @overload
    def __getitem__(self, index: int) -> Fraction: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[Fraction, ...]: ...

    def __getitem__(self, index: int | slice) -> Fraction | tuple[Fraction, ...]:
        if isinstance(index, slice):
            return tuple(Fraction(tick, 1_000_000) for tick in self._ticks[index])
        return Fraction(self._ticks[index], 1_000_000)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _PresentationTimes):
            return self._ticks == other._ticks
        if isinstance(other, tuple):
            values = cast(tuple[object, ...], other)
            return len(self) == len(values) and all(
                a == b for a, b in zip(self, values, strict=True)
            )
        return NotImplemented


@dataclass(frozen=True, slots=True)
class InspectedSource:
    """Verified D9-compliant MKV source facts for planning and replay."""

    path: Path
    source_identity: SourceIdentity
    stream_identity: StreamIdentity
    source_geometry: SourceGeometry
    pix_fmt: str
    frame_rate: Fraction
    time_base: Fraction
    video_start_time: Fraction
    format_start_time: Fraction
    frame_pts_times: Sequence[Fraction]
    color: ColorInterpretation
    streams: tuple[ContainerStreamInfo, ...]
    chapters: tuple[ChapterInfo, ...]
    container: str = "matroska"


def preflight_inspection_capabilities() -> str:
    """Verify that ffprobe is installed and executable; return its path."""
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin is None:
        raise InspectionError("Missing required tool 'ffprobe' on PATH; install FFmpeg first.")
    return ffprobe_bin


def _run_ffprobe(
    ffprobe_bin: str,
    args: list[str],
    *,
    error: type[FaceScopeError] = InspectionError,
    check: Callable[[], None] | None = None,
    max_bytes: int | None = None,
) -> dict[str, object]:
    if max_bytes is None:
        max_bytes = MAX_PROBE_BYTES
    cmd = [ffprobe_bin, "-v", "error", *args, "-of", "json=compact=1"]
    payload = bytearray()
    with media_pipe(cmd, mode="read", error=error, stage="ffprobe", check=check) as pipe:
        while chunk := pipe.read(min(65536, max_bytes + 1 - len(payload))):
            payload.extend(chunk)
            if len(payload) > max_bytes:
                raise error(f"ffprobe inventory exceeds {max_bytes} bytes")
    try:
        parsed: object = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise error(f"ffprobe returned invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise error("ffprobe output root is not a JSON object")
    return cast(dict[str, object], parsed)


_MAX_PROBE_RECORD_BYTES = 1024 * 1024


def _probe_records(
    ffprobe_bin: str,
    args: list[str],
    *,
    section: str,
    error: type[FaceScopeError] = InspectionError,
    check: Callable[[], None] | None = None,
) -> Generator[Mapping[str, object]]:
    """Read one record at a time from the ffprobe pretty JSON writer's array."""
    cmd = [ffprobe_bin, "-v", "error", *args, "-of", "json"]
    with media_pipe(cmd, mode="read", error=error, stage="ffprobe", check=check) as pipe:
        lines = (line for line in pipe.lines(_MAX_PROBE_RECORD_BYTES) if line.strip())
        outer = f'    "{section}": ['.encode()
        record = bytearray()
        needs_record = False
        has_record = False
        try:
            if next(lines, None) != b"{" or next(lines, None) != outer:
                raise error(f"Missing ffprobe {section} array")
            for line in lines:
                if not record:
                    if line == b"    ]" and not needs_record:
                        break
                    if line != b"        {" or (has_record and not needs_record):
                        raise error(f"Malformed ffprobe {section} entry")
                record.extend(line)
                if len(record) > _MAX_PROBE_RECORD_BYTES:
                    raise error(f"ffprobe {section} entry exceeds {_MAX_PROBE_RECORD_BYTES} bytes")
                if line in (b"        }", b"        },"):
                    needs_record = line.endswith(b",")
                    if needs_record:
                        record.pop()
                    value: object = json.loads(record)
                    if not isinstance(value, dict):
                        raise error(f"Malformed ffprobe {section} entry")
                    record.clear()
                    has_record = True
                    yield cast(dict[str, object], value)
            else:
                raise error(f"Truncated ffprobe {section} array")
            if next(lines, None) != b"}" or next(lines, None) is not None:
                raise error(f"Malformed ffprobe {section} trailer")
        except (ValueError, RecursionError) as exc:
            raise error(f"Invalid ffprobe {section} JSON: {exc}") from exc


def _parse_ratio(raw: object, *, separator: str = "/") -> Fraction | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text in {"N/A", "unknown", "0/0", "0:0"}:
        return None
    normalized = text.replace(separator, "/")
    try:
        val = Fraction(normalized)
    except (ValueError, ZeroDivisionError):
        return None
    return val if val > 0 else None


def _parse_optional_time(raw: object) -> Fraction | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text == "N/A":
        return None
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError) as exc:
        raise InspectionError(f"Invalid timestamp value {raw!r}") from exc


def _normalize_tag(raw: object) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.lower() in {"unknown", "unspecified", "reserved"}:
        return None
    return text


def _is_picture_stream(stream: Mapping[str, object]) -> bool:
    if stream.get("codec_type") != "video":
        return False
    disp = stream.get("disposition")
    if isinstance(disp, Mapping):
        attached = cast(Mapping[object, object], disp).get("attached_pic", 0)
        if attached:
            return False
    return True


def _check_no_rotation(obj: Mapping[str, object], *, context: str) -> None:
    side_data = obj.get("side_data_list")
    if isinstance(side_data, list):
        for entry in cast(list[object], side_data):
            if not isinstance(entry, Mapping):
                continue
            item = cast(Mapping[str, object], entry)
            if "rotation" in item and item["rotation"] is not None:
                try:
                    rot = float(str(item["rotation"]))
                except ValueError as exc:
                    raise InspectionError(
                        f"Malformed rotation metadata in {context}: {item['rotation']!r}"
                    ) from exc
                if round(rot) % 360 != 0 or abs(rot - round(rot)) > 1e-6:
                    raise InspectionError(
                        f"Rotated video ({rot} deg in {context}) is outside upright D9 envelope"
                    )
    tags = obj.get("tags")
    if isinstance(tags, Mapping):
        raw_rot = cast(Mapping[object, object], tags).get("rotate")
        if raw_rot is not None:
            try:
                rot_tag = float(str(raw_rot))
            except ValueError as exc:
                raise InspectionError(f"Malformed rotate tag in {context}: {raw_rot!r}") from exc
            if round(rot_tag) % 360 != 0 or abs(rot_tag - round(rot_tag)) > 1e-6:
                raise InspectionError(
                    f"Rotated video tag ({rot_tag} deg in {context}) is unsupported"
                )


def _check_sdr(obj: Mapping[str, object], *, context: str) -> None:
    transfer = _normalize_tag(obj.get("color_transfer"))
    if transfer is not None and transfer in _HDR_TRANSFERS:
        raise InspectionError(f"HDR transfer '{transfer}' in {context} is outside SDR envelope")
    primaries = _normalize_tag(obj.get("color_primaries"))
    if primaries is not None and primaries in _HDR_PRIMARIES:
        raise InspectionError(f"HDR primaries '{primaries}' in {context} is outside SDR envelope")
    space = _normalize_tag(obj.get("color_space") or obj.get("colorspace"))
    if space is not None and space in _HDR_SPACES:
        raise InspectionError(f"HDR color space '{space}' in {context} is outside SDR envelope")

    side_data = obj.get("side_data_list")
    if isinstance(side_data, list):
        for entry in cast(list[object], side_data):
            if not isinstance(entry, Mapping):
                continue
            sd_type = str(cast(Mapping[str, object], entry).get("side_data_type", ""))
            if sd_type in _HDR_SIDE_DATA or "HDR" in sd_type or "DOVI" in sd_type:
                raise InspectionError(f"HDR side data '{sd_type}' in {context} is unsupported")


def _lookup_pixel_format_grid(
    ffprobe_bin: str, pix_fmt: str, *, check: Callable[[], None] | None = None
) -> tuple[GridSpec, int]:
    info = _run_ffprobe(ffprobe_bin, ["-show_pixel_formats"], check=check)
    formats = info.get("pixel_formats")
    if not isinstance(formats, list):
        raise InspectionError("ffprobe did not return pixel_formats table")
    for raw_fmt in cast(list[object], formats):
        if not isinstance(raw_fmt, Mapping):
            continue
        fmt = cast(Mapping[str, object], raw_fmt)
        if fmt.get("name") != pix_fmt:
            continue
        flags = fmt.get("flags")
        if isinstance(flags, Mapping):
            flag_map = cast(Mapping[str, object], flags)
            if flag_map.get("hwaccel") or flag_map.get("palette") or flag_map.get("bitstream"):
                raise InspectionError(f"Unsupported pixel format flags for {pix_fmt!r}")
        log2_w = fmt.get("log2_chroma_w")
        log2_h = fmt.get("log2_chroma_h")
        if not isinstance(log2_w, int) or not isinstance(log2_h, int):
            raise InspectionError(
                f"Missing chroma subsampling metadata for pixel format {pix_fmt!r}"
            )
        components = fmt.get("components")
        max_depth = 8
        if isinstance(components, list):
            depths: list[int] = []
            for comp in cast(list[object], components):
                if isinstance(comp, Mapping):
                    depth = cast(Mapping[str, object], comp).get("bit_depth")
                    if isinstance(depth, int) and not isinstance(depth, bool):
                        depths.append(depth)
            if depths:
                max_depth = max(depths)
        return GridSpec(x_step=1 << log2_w, y_step=1 << log2_h), max_depth
    raise InspectionError(f"Unknown or unsupported pixel format {pix_fmt!r}")


def _extract_color(obj: Mapping[str, object], *, bits_raw: int | None) -> ColorInterpretation:
    return ColorInterpretation(
        color_range=_normalize_tag(obj.get("color_range")),
        color_primaries=_normalize_tag(obj.get("color_primaries")),
        color_transfer=_normalize_tag(obj.get("color_transfer")),
        color_space=_normalize_tag(obj.get("color_space") or obj.get("colorspace")),
        chroma_location=_normalize_tag(obj.get("chroma_location")),
        bits_per_raw_sample=bits_raw,
    )


def _merge_strict_tag(stream_val: str | None, frame_val: str | None, *, name: str) -> str | None:
    if stream_val is not None and frame_val is not None and stream_val != frame_val:
        raise InspectionError(
            f"Conflicting {name} metadata: stream reports {stream_val!r}, "
            f"decoded frame reports {frame_val!r}"
        )
    return stream_val if stream_val is not None else frame_val


def _parse_stream_inventory(raw_stream: Mapping[str, object]) -> ContainerStreamInfo:
    raw_tags = raw_stream.get("tags")
    tags: Mapping[str, object] = (
        cast(Mapping[str, object], raw_tags) if isinstance(raw_tags, Mapping) else {}
    )
    raw_disp = raw_stream.get("disposition")
    disp: Mapping[str, object] = (
        cast(Mapping[str, object], raw_disp) if isinstance(raw_disp, Mapping) else {}
    )

    lang_obj = tags.get("language") or tags.get("LANGUAGE")
    lang_str = str(lang_obj) if lang_obj is not None else None
    if lang_str == "und":
        lang_str = None
    title_obj = tags.get("title") or tags.get("TITLE")
    filename_obj = tags.get("filename") or tags.get("FILENAME")
    mimetype_obj = tags.get("mimetype") or tags.get("MIMETYPE")

    idx_obj = raw_stream.get("index")
    if isinstance(idx_obj, bool) or not isinstance(idx_obj, int):
        raise InspectionError(f"Container stream missing integer index: {idx_obj!r}")

    return ContainerStreamInfo(
        stream_index=idx_obj,
        codec_type=str(raw_stream.get("codec_type", "unknown")),
        codec_name=str(raw_stream.get("codec_name", "unknown")),
        language=lang_str,
        title=str(title_obj) if title_obj is not None else None,
        start_time=_parse_optional_time(raw_stream.get("start_time")),
        dispositions=tuple(str(k) for k, v in disp.items() if v),
        filename=str(filename_obj) if filename_obj is not None else None,
        mimetype=str(mimetype_obj) if mimetype_obj is not None else None,
    )


def _parse_chapters(raw_chapters: object) -> tuple[ChapterInfo, ...]:
    if not isinstance(raw_chapters, list):
        return ()
    chapters: list[ChapterInfo] = []
    for raw_ch in cast(list[object], raw_chapters):
        if not isinstance(raw_ch, Mapping):
            continue
        ch = cast(Mapping[str, object], raw_ch)
        ch_id = ch.get("id")
        if isinstance(ch_id, bool) or not isinstance(ch_id, int):
            raise InspectionError(f"Chapter missing integer id: {ch_id!r}")
        start = _parse_optional_time(ch.get("start_time"))
        end = _parse_optional_time(ch.get("end_time"))
        if start is None or end is None or end < start:
            raise InspectionError(f"Chapter {ch_id} has invalid time range [{start}, {end}]")
        tags = ch.get("tags")
        title: str | None = None
        if isinstance(tags, Mapping):
            raw_title = cast(Mapping[object, object], tags).get("title")
            if raw_title is not None:
                title = str(raw_title)
        chapters.append(ChapterInfo(chapter_id=ch_id, start_time=start, end_time=end, title=title))
    return tuple(chapters)


def inspect_mkv_source(
    source_path: str | os.PathLike[str],
    *,
    max_frames: int | None = None,
    check: Callable[[], None] | None = None,
) -> InspectedSource:
    """Inspect and validate a progressive CFR SDR MKV file against the D9 profile."""
    return inspect_standalone_source(source_path, max_frames=max_frames, check=check, mkv_only=True)


def inspect_standalone_source(
    source_path: str | os.PathLike[str],
    *,
    max_frames: int | None,
    check: Callable[[], None] | None,
    mkv_only: bool = False,
) -> InspectedSource:
    """Strictly inspect a standalone source before any normalization."""
    check_frame_limit(max_frames, error=InspectionError)
    ffprobe_bin = preflight_inspection_capabilities()
    path = Path(source_path)
    if not path.is_file():
        raise InspectionError(f"Source path is not a readable file: {path}")

    container_info = _run_ffprobe(
        ffprobe_bin,
        ["-show_format", "-show_streams", "-show_chapters", str(path)],
        check=check,
    )
    fmt_obj = container_info.get("format")
    if not isinstance(fmt_obj, Mapping):
        raise InspectionError("Missing format metadata in ffprobe output")
    fmt = cast(Mapping[str, object], fmt_obj)
    format_names = {part.strip() for part in str(fmt.get("format_name", "")).split(",")}
    if "matroska" in format_names:
        container = "matroska"
    elif not mkv_only and "avi" in format_names:
        container = "avi"
    elif not mkv_only and "mp4" in format_names and path.suffix.casefold() == ".mp4":
        container = "mp4"
    else:
        supported = "Matroska (MKV)" if mkv_only else "Matroska (MKV), MP4 or AVI"
        raise InspectionError(
            f"Unsupported container format {fmt.get('format_name')!r}; expected {supported}"
        )
    format_start = _parse_optional_time(fmt.get("start_time"))
    if format_start is None:
        format_start = Fraction(0, 1)

    raw_streams = container_info.get("streams")
    if not isinstance(raw_streams, list):
        raise InspectionError("Missing streams metadata in ffprobe output")
    stream_dicts = [
        cast(Mapping[str, object], s)
        for s in cast(list[object], raw_streams)
        if isinstance(s, Mapping)
    ]
    inventory = tuple(_parse_stream_inventory(s) for s in stream_dicts)
    picture_streams = [s for s in stream_dicts if _is_picture_stream(s)]
    if len(picture_streams) == 0:
        raise InspectionError(f"Source has no moving-picture video stream: {path}")
    if len(picture_streams) > 1:
        raise InspectionError(
            f"Source has {len(picture_streams)} moving-picture video streams; D9 requires exactly 1"
        )
    video = picture_streams[0]
    stream_index = int(cast(int, video["index"]))
    first_video = next(s for s in inventory if s.codec_type == "video")
    if first_video.stream_index != stream_index:
        raise InspectionError(
            "Unsupported video stream order: the first video stream must be the moving picture"
        )
    codec_name = str(video.get("codec_name", "")).strip()
    if not codec_name:
        raise InspectionError("Selected video stream has missing codec_name")

    raw_tags = video.get("tags")
    track_uid: str | None = None
    if isinstance(raw_tags, Mapping):
        uid_val = cast(Mapping[object, object], raw_tags).get("UID")
        if uid_val is not None and str(uid_val).strip():
            track_uid = str(uid_val).strip()
    stream_id = StreamIdentity(
        stream_index=stream_index, codec_name=codec_name, track_uid=track_uid
    )

    _check_no_rotation(video, context="video stream")
    _check_sdr(video, context="video stream")

    field_order = _normalize_tag(video.get("field_order"))
    if field_order is not None and field_order != "progressive":
        raise InspectionError(f"Interlaced field_order {field_order!r} is outside D9 envelope")

    width = video.get("width")
    height = video.get("height")
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width <= 0
        or height <= 0
    ):
        raise InspectionError(f"Invalid video stream dimensions: {width!r}x{height!r}")
    check_media_raster(width, height, label="Source raster", error=InspectionError)

    pix_fmt_obj = video.get("pix_fmt")
    if not isinstance(pix_fmt_obj, str) or not pix_fmt_obj.strip():
        raise InspectionError("Missing video stream pix_fmt")
    pix_fmt = pix_fmt_obj.strip()
    grid, pix_bit_depth = _lookup_pixel_format_grid(ffprobe_bin, pix_fmt, check=check)
    if pix_bit_depth > 8:
        raise InspectionError(
            f"Pixel format {pix_fmt!r} bit depth {pix_bit_depth} exceeds 8-bit SDR envelope"
        )
    if width % grid.x_step != 0 or height % grid.y_step != 0:
        raise InspectionError(
            f"Source dimensions {width}x{height} are not aligned to chroma grid "
            f"{grid.x_step}x{grid.y_step} for {pix_fmt!r}"
        )

    raw_bprs = video.get("bits_per_raw_sample")
    bits_raw: int | None = None
    if raw_bprs is not None and str(raw_bprs).strip() not in {"", "N/A"}:
        try:
            bits_raw = int(str(raw_bprs))
        except ValueError as exc:
            raise InspectionError(f"Invalid bits_per_raw_sample: {raw_bprs!r}") from exc
        if bits_raw > 8:
            raise InspectionError(
                f"Video bit depth bits_per_raw_sample={bits_raw} exceeds 8-bit SDR envelope"
            )

    stream_sar = _parse_ratio(video.get("sample_aspect_ratio"), separator=":")
    if stream_sar is None:
        raise InspectionError(
            f"Missing or non-positive stream sample_aspect_ratio: "
            f"{video.get('sample_aspect_ratio')!r}"
        )
    stream_dar = _parse_ratio(video.get("display_aspect_ratio"), separator=":")
    computed_dar = Fraction(width, height) * stream_sar
    if stream_dar is not None:
        # Container DAR labels may be rounded slightly when non-standard, reject clear contradiction
        rel_diff = abs(stream_dar - computed_dar) / computed_dar
        if rel_diff > Fraction(1, 200):
            raise InspectionError(
                f"Conflicting stream display_aspect_ratio {stream_dar} vs "
                f"width*SAR/height {computed_dar}"
            )

    frame_rate = _parse_ratio(video.get("r_frame_rate"), separator="/")
    if frame_rate is None:
        raise InspectionError(f"Missing or invalid r_frame_rate: {video.get('r_frame_rate')!r}")
    time_base = _parse_ratio(video.get("time_base"), separator="/")
    if time_base is None:
        raise InspectionError(f"Missing or invalid stream time_base: {video.get('time_base')!r}")

    stream_color = _extract_color(video, bits_raw=bits_raw)

    # Decode in presentation order to prove progressive, SDR, geometry, and CFR.
    records = _probe_records(
        ffprobe_bin,
        [
            "-select_streams",
            str(stream_index),
            "-show_entries",
            "frame=width,height,pix_fmt,sample_aspect_ratio,interlaced_frame,repeat_pict,"
            "pts_time,best_effort_timestamp_time,color_range,color_space,color_transfer,"
            "color_primaries,chroma_location:frame_tags=rotate:frame_side_data=side_data_type,rotation",
            str(path),
        ],
        section="frames",
        check=check,
    )
    tolerance = 2 * max(time_base, Fraction(1, 1000))
    ticks = array("q")
    t0: Fraction | None = None
    previous: Fraction | None = None
    frame_color_baseline: ColorInterpretation | None = None
    with closing(records):
        for idx, frame in enumerate(records):
            if check is not None and idx % 128 == 0:
                check()
            check_frame_count(idx + 1, max_frames, error=InspectionError)
            _check_no_rotation(frame, context=f"frame {idx}")
            _check_sdr(frame, context=f"frame {idx}")

            if int(str(frame.get("interlaced_frame", 0))) != 0:
                raise InspectionError(f"Decoded frame {idx} is interlaced")
            if int(str(frame.get("repeat_pict", 0))) != 0:
                raise InspectionError(f"Decoded frame {idx} has repeat_pict != 0 (telecine/VFR)")

            f_w = frame.get("width")
            f_h = frame.get("height")
            if f_w != width or f_h != height:
                raise InspectionError(
                    f"Frame {idx} dimensions {f_w!r}x{f_h!r} conflict with stream {width}x{height}"
                )
            f_pix = str(frame.get("pix_fmt", "")).strip()
            if f_pix and f_pix != pix_fmt:
                raise InspectionError(
                    f"Frame {idx} pix_fmt {f_pix!r} conflicts with stream {pix_fmt!r}"
                )
            f_sar = _parse_ratio(frame.get("sample_aspect_ratio"), separator=":")
            if f_sar is not None and f_sar != stream_sar:
                raise InspectionError(
                    f"Frame {idx} SAR {f_sar} conflicts with stream SAR {stream_sar}"
                )

            f_color = _extract_color(frame, bits_raw=bits_raw)
            if frame_color_baseline is None:
                frame_color_baseline = f_color
            elif (
                f_color.color_range != frame_color_baseline.color_range
                or f_color.color_primaries != frame_color_baseline.color_primaries
                or f_color.color_transfer != frame_color_baseline.color_transfer
                or f_color.color_space != frame_color_baseline.color_space
                or f_color.chroma_location != frame_color_baseline.chroma_location
            ):
                raise InspectionError(f"Color metadata changed mid-stream at frame {idx}")

            pts_time = _parse_optional_time(
                frame.get("pts_time")
                if frame.get("pts_time") is not None
                else frame.get("best_effort_timestamp_time")
            )
            if pts_time is None:
                raise InspectionError(f"Decoded frame {idx} lacks presentation timestamp")
            if previous is not None and pts_time <= previous:
                raise InspectionError(
                    f"Non-increasing presentation timestamp at frame {idx}: "
                    f"{pts_time} <= {previous}"
                )
            if t0 is None:
                t0 = pts_time
            expected = t0 + Fraction(idx, 1) / frame_rate
            if abs(pts_time - expected) > tolerance:
                raise InspectionError(
                    f"Variable frame rate detected at presentation frame {idx}: "
                    f"pts={float(pts_time):.6f}s, expected {float(expected):.6f}s "
                    f"(rate={frame_rate}, tol={float(tolerance):.6f}s)"
                )
            micros = pts_time * 1_000_000
            if micros.denominator != 1 or not -(2**63) <= micros < 2**63:
                raise InspectionError(
                    f"Frame {idx} presentation timestamp is outside microsecond range"
                )
            ticks.append(micros.numerator)
            previous = pts_time

    if t0 is None:
        raise InspectionError(f"Video stream {stream_index} decoded 0 frames")
    assert frame_color_baseline is not None
    merged_color = ColorInterpretation(
        color_range=_merge_strict_tag(
            stream_color.color_range, frame_color_baseline.color_range, name="color_range"
        ),
        color_primaries=_merge_strict_tag(
            stream_color.color_primaries,
            frame_color_baseline.color_primaries,
            name="color_primaries",
        ),
        color_transfer=_merge_strict_tag(
            stream_color.color_transfer,
            frame_color_baseline.color_transfer,
            name="color_transfer",
        ),
        color_space=_merge_strict_tag(
            stream_color.color_space, frame_color_baseline.color_space, name="color_space"
        ),
        chroma_location=_merge_strict_tag(
            stream_color.chroma_location,
            frame_color_baseline.chroma_location,
            name="chroma_location",
        ),
        bits_per_raw_sample=bits_raw,
    )

    try:
        source_id = compute_source_identity(path, check=check)
    except PlanValidationError as exc:
        raise InspectionError(str(exc)) from exc

    return InspectedSource(
        path=path,
        source_identity=source_id,
        stream_identity=stream_id,
        source_geometry=SourceGeometry(
            stored_width=width,
            stored_height=height,
            sar=stream_sar,
            frame_count=len(ticks),
            grid=grid,
        ),
        pix_fmt=pix_fmt,
        frame_rate=frame_rate,
        time_base=time_base,
        video_start_time=t0,
        format_start_time=format_start,
        frame_pts_times=_PresentationTimes(ticks),
        color=merged_color,
        streams=inventory,
        chapters=_parse_chapters(container_info.get("chapters")),
        container=container,
    )


class ProbeStatus(StrEnum):
    """Provisional standalone verdict; separate from observed media facts."""

    ELIGIBLE = "eligible"
    ELIGIBLE_PILLARBOXED = "eligible_pillarboxed"
    REMUX_NEEDED = "remux_needed"
    ALREADY_PROCESSED = "already_processed"
    UNSUPPORTED_WIDE = "unsupported_wide"
    UNSUPPORTED_INTERLACE = "unsupported_interlace"
    UNSUPPORTED_HDR = "unsupported_hdr"
    UNSUPPORTED_VFR = "unsupported_vfr"
    UNSUPPORTED_RESOLUTION = "unsupported_resolution"
    UNSUPPORTED_CONTAINER = "unsupported_container"
    INVALID = "invalid"


@dataclass(frozen=True, slots=True)
class PillarboxCrop:
    """Candidate stored-pixel rectangle, relative to the original raster."""

    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class MediaProbeResult:
    """Batch scan observations. Missing facts and unproven timing are not guarantees."""

    status: ProbeStatus
    path: Path
    formats: tuple[str, ...] = ()
    streams: tuple[ContainerStreamInfo, ...] = ()
    moving_stream_count: int | None = None
    stream_index: int | None = None
    width: int | None = None
    height: int | None = None
    sar: Fraction | None = None
    dar: Fraction | None = None
    frame_rate: Fraction | None = None
    frame_count: int | None = None
    duration: Fraction | None = None
    field_order: str | None = None
    interlaced: bool | None = None
    telecine_hint: bool | None = None
    vfr_hint: bool | None = None
    hdr_hint: bool | None = None
    bitmap_subtitle_codecs: tuple[str, ...] = ()
    processed: bool = False
    fingerprint: str | None = None
    pillarbox: PillarboxCrop | None = None
    detail: str | None = None


def _mapping(raw: object) -> Mapping[str, object]:
    return cast(Mapping[str, object], raw) if isinstance(raw, Mapping) else {}


def _entries(raw: object) -> tuple[Mapping[str, object], ...]:
    return (
        tuple(_mapping(item) for item in cast(list[object], raw)) if isinstance(raw, list) else ()
    )


def _positive_int(raw: object) -> int | None:
    try:
        value = int(str(raw))
    except ValueError:
        return None
    return value if value > 0 else None


def _scan_fingerprint(path: Path, check: Callable[[], None] | None) -> str:
    window = 64 * 1024
    with path.open("rb") as handle:
        length = os.fstat(handle.fileno()).st_size
        if check is not None:
            check()
        digest = hashlib.sha256(f"{length}:".encode())
        digest.update(handle.read(window))
        handle.seek(max(0, length - window))
        digest.update(handle.read(window))
    return f"sample-sha256:{digest.hexdigest()}"


def _scan_timing(
    ffprobe: str,
    path: Path,
    index: int,
    rate: Fraction | None,
    tb: Fraction | None,
    check: Callable[[], None] | None,
) -> tuple[bool | None, bool | None, bool | None]:
    try:
        info = _run_ffprobe(
            ffprobe,
            [
                "-select_streams",
                str(index),
                "-read_intervals",
                "%+#120",
                "-show_entries",
                "frame=best_effort_timestamp_time,interlaced_frame,repeat_pict",
                str(path),
            ],
            check=check,
            max_bytes=1024 * 1024,
        )
    except InspectionError:
        return None, None, None
    frames = _entries(info.get("frames"))
    interlaced = any(f.get("interlaced_frame") == 1 for f in frames)
    telecine = any(_positive_int(f.get("repeat_pict")) for f in frames)
    times = [_parse_optional_time(f.get("best_effort_timestamp_time")) for f in frames]
    pts = [t for t in times if t is not None]
    variable = False
    if len(pts) >= 4 and len(pts) == len(times) and rate is not None and tb is not None:
        # Equal CFR steps may quantize to adjacent representable timestamps (e.g. MKV).
        steps = [b - a for a, b in pairwise(pts)]
        tolerance = max(2 * tb, Fraction(2, 1000))
        variable = max(steps) - min(steps) > tolerance
    # A finite clean sample does not establish that the full clip is clean.
    return True if interlaced else None, True if telecine else None, True if variable else None


_CROP_LINE = re.compile(rb"lavfi\.cropdetect\.(w|h|x|y)=(-?\d+)")


def _sample_crop(
    ffmpeg: str,
    path: Path,
    index: int,
    start: Fraction,
    length: Fraction,
    check: Callable[[], None] | None,
) -> PillarboxCrop | None:
    try:
        proc = run_media(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-ss",
                f"{float(start):.6f}",
                "-i",
                str(path),
                "-map",
                f"0:{index}",
                "-t",
                f"{float(length):.6f}",
                "-frames:v",
                "240",
                "-vf",
                "blackframe=amount=98:threshold=24,cropdetect=limit=24:round=2:reset=0,"
                "metadata=mode=print:file=-",
                "-f",
                "null",
                os.devnull,
            ],
            error=InspectionError,
            stage="pillarbox sample",
            timeout=20,
            check=check,
        )
    except InspectionError:
        return None
    if proc.returncode:
        return None
    for frame in reversed(proc.stdout.split(b"frame:")):
        if b"lavfi.blackframe.pblack=" in frame:
            continue
        values = {key: int(value) for key, value in _CROP_LINE.findall(frame)}
        if len(values) == 4:
            return PillarboxCrop(values[b"x"], values[b"y"], values[b"w"], values[b"h"])
    return None


def _pillarbox_hint(
    ffmpeg: str,
    path: Path,
    index: int,
    duration: Fraction,
    width: int,
    height: int,
    sar: Fraction,
    grid: GridSpec,
    check: Callable[[], None] | None,
) -> PillarboxCrop | None:
    length = min(Fraction(2), duration / 10)
    crops: list[PillarboxCrop] = []
    for percent in (15, 30, 50, 70, 85):
        crop = _sample_crop(
            ffmpeg, path, index, duration * percent / 100 - length / 2, length, check
        )
        if crop is None:
            continue
        x, y, w, h = crop.x, crop.y, crop.width, crop.height
        right = width - x - w
        if (
            y == 0
            and h == height
            and w > 0
            and min(x, right) > 4
            and abs(x - right) <= 4
            and x % grid.x_step == w % grid.x_step == 0
            and height % grid.y_step == 0
            and Fraction(w, h) * sar < Fraction(31, 20)
        ):
            crops.append(crop)
    # Four of all five windows are required, not four of only the usable windows.
    candidates = sorted(crops, key=lambda crop: crop.x)
    for crop in candidates:
        if (
            sum(
                abs(crop.x - other.x) <= 4 and abs(crop.width - other.width) <= 4
                for other in candidates
            )
            >= 4
        ):
            return crop
    return None


def detect_active_columns(
    inspected: InspectedSource,
    *,
    check: Callable[[], None] | None = None,
) -> PillarboxCrop | None:
    """Sample trusted full-height active bounds on a strictly inspected source."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise InspectionError("ffmpeg is required for pillarbox detection")
    geom = inspected.source_geometry
    return _pillarbox_hint(
        ffmpeg,
        inspected.path,
        inspected.stream_identity.stream_index,
        Fraction(geom.frame_count, 1) / inspected.frame_rate,
        geom.stored_width,
        geom.stored_height,
        geom.sar,
        geom.grid,
        check,
    )


def probe_media(
    source_path: str | os.PathLike[str],
    *,
    processed_tag: str = "WIDESCREENARR_PROCESSED",
    sample_pillarbox: bool = True,
    progress: Callable[[ProgressEvent], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> MediaProbeResult:
    """Scan local media without certifying standalone eligibility, remux, or plan identity.

    The processed marker is a format tag: case-insensitive key, exact value 1 (trimmed).
    The fingerprint covers size and the first and last 64 KiB, not the entire source.
    """
    control = ExecutionControl(progress, cancel)
    control.report(ProgressEvent(ProgressStage.PROBING))
    check = None if cancel is None else control.check
    ffprobe = preflight_inspection_capabilities()
    path = Path(source_path).absolute()
    try:
        if not path.is_file():
            raise InspectionError("Source is not a regular file")
        fingerprint = _scan_fingerprint(path, check)
        data = _run_ffprobe(
            ffprobe,
            ["-show_format", "-show_streams", str(path)],
            check=check,
            max_bytes=4 * 1024 * 1024,
        )
        fmt = _mapping(data.get("format"))
        formats = tuple(str(fmt.get("format_name", "")).split(",")) if fmt else ()
        if not formats:
            raise InspectionError("No format detected")
        streams = _entries(data.get("streams"))
        inventory = tuple(_parse_stream_inventory(s) for s in streams)
        duration = _parse_optional_time(fmt.get("duration"))
        processed = any(
            key.casefold() == processed_tag.casefold() and str(value).strip() == "1"
            for key, value in _mapping(fmt.get("tags")).items()
        )
        bitmap = tuple(
            sorted(
                {
                    s.codec_name
                    for s in inventory
                    if s.codec_type == "subtitle"
                    and s.codec_name in {"hdmv_pgs_subtitle", "dvd_subtitle"}
                }
            )
        )
    except (InspectionError, OSError) as exc:
        return MediaProbeResult(ProbeStatus.INVALID, path, detail=str(exc))

    pictures = [s for s in streams if _is_picture_stream(s)]
    if len(pictures) != 1:
        return MediaProbeResult(
            ProbeStatus.INVALID,
            path,
            formats,
            inventory,
            len(pictures),
            duration=duration,
            bitmap_subtitle_codecs=bitmap,
            processed=processed,
            fingerprint=fingerprint,
            detail="Expected exactly one moving video stream",
        )
    video = pictures[0]
    index = cast(int, video["index"])  # Already validated with the inventory.
    width, height = _positive_int(video.get("width")), _positive_int(video.get("height"))
    sar = _parse_ratio(video.get("sample_aspect_ratio"), separator=":")
    dar = (
        Fraction(width, height) * sar
        if width and height and sar
        else _parse_ratio(video.get("display_aspect_ratio"), separator=":")
    )
    rate = _parse_ratio(video.get("r_frame_rate"))
    field = _normalize_tag(video.get("field_order"))
    rs_ok = (
        width is not None
        and height is not None
        and (max(width, height) <= MAX_MEDIA_SIDE and width * height <= MAX_MEDIA_PIXELS)
    )
    sampled_interlace: bool | None = None
    telecine: bool | None = None
    vfr: bool | None = None
    if rs_ok and not processed:
        sampled_interlace, telecine, vfr = _scan_timing(
            ffprobe, path, index, rate, _parse_ratio(video.get("time_base")), check
        )
    interlaced = (
        True
        if sampled_interlace or field in {"tt", "bb", "tb", "bt"}
        else (False if field == "progressive" else None)
    )
    try:
        _check_sdr(video, context="video stream")
        hdr = None
    except InspectionError:
        hdr = True
    ffmpeg = shutil.which("ffmpeg") if sample_pillarbox else None
    crop = None
    if (
        ffmpeg
        and not processed
        and rs_ok
        and width
        and height
        and sar
        and duration
        and duration > 0
    ):
        pix_fmt = _normalize_tag(video.get("pix_fmt"))
        if pix_fmt is not None:
            try:
                grid, _ = _lookup_pixel_format_grid(ffprobe, pix_fmt, check=check)
            except InspectionError:
                pass
            else:
                crop = _pillarbox_hint(
                    ffmpeg, path, index, duration, width, height, sar, grid, check
                )
    suffix = path.suffix.casefold()
    native_container = suffix == ".mkv" and "matroska" in formats
    remux_candidate = (suffix == ".avi" and "avi" in formats) or (
        suffix == ".mp4" and "mp4" in formats
    )
    status = ProbeStatus.ELIGIBLE_PILLARBOXED if crop else ProbeStatus.ELIGIBLE
    if not width or not height:
        status = ProbeStatus.INVALID
    elif processed:
        status = ProbeStatus.ALREADY_PROCESSED
    elif not native_container and not remux_candidate:
        status = ProbeStatus.UNSUPPORTED_CONTAINER
    elif not rs_ok:
        status = ProbeStatus.UNSUPPORTED_RESOLUTION
    elif interlaced or telecine:
        status = ProbeStatus.UNSUPPORTED_INTERLACE
    elif hdr:
        status = ProbeStatus.UNSUPPORTED_HDR
    elif vfr:
        status = ProbeStatus.UNSUPPORTED_VFR
    elif dar is not None and dar >= Fraction(16, 9) and crop is None:
        status = ProbeStatus.UNSUPPORTED_WIDE
    elif remux_candidate:
        status = ProbeStatus.REMUX_NEEDED
    control.check()
    return MediaProbeResult(
        status=status,
        path=path,
        formats=formats,
        streams=inventory,
        moving_stream_count=1,
        stream_index=index,
        width=width,
        height=height,
        sar=sar,
        dar=dar,
        frame_rate=rate,
        frame_count=_positive_int(video.get("nb_frames")),
        duration=duration,
        field_order=field,
        interlaced=interlaced,
        telecine_hint=telecine,
        vfr_hint=vfr,
        hdr_hint=hdr,
        bitmap_subtitle_codecs=bitmap,
        processed=processed,
        fingerprint=fingerprint,
        pillarbox=crop,
    )
