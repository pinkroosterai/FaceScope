"""Independent output verification for replayed FaceScope MKV renders."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
from itertools import zip_longest
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from facescope._media import media_pipe, run_media
from facescope.errors import VerificationError
from facescope.geometry import output_pixel_format
from facescope.inspection import (
    ChapterInfo,
    ContainerStreamInfo,
    InspectedSource,
    _parse_chapters,  # pyright: ignore[reportPrivateUsage]
    _parse_optional_time,  # pyright: ignore[reportPrivateUsage]
    _parse_ratio,  # pyright: ignore[reportPrivateUsage]
    _parse_stream_inventory,  # pyright: ignore[reportPrivateUsage]
    _probe_records,  # pyright: ignore[reportPrivateUsage]
    _run_ffprobe,  # pyright: ignore[reportPrivateUsage]
)
from facescope.plan import CropPlan
from facescope.progress import ExecutionControl, ProgressEvent, ProgressStage


@dataclass(frozen=True, slots=True)
class VerificationCheck:
    """Result of one independent verification assertion."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True, slots=True)
class VerificationReport:
    """Full independent verification report for a candidate MKV render."""

    checks: tuple[VerificationCheck, ...]

    @property
    def passed(self) -> bool:
        """Whether every check in the report succeeded."""
        return all(check.passed for check in self.checks)


def _stream_hashes(
    ffmpeg_bin: str,
    media_path: Path,
    stream_indices: Sequence[int],
    *,
    check: Callable[[], None] | None,
) -> list[str]:
    if not stream_indices:
        return []
    cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(media_path)]
    for idx in stream_indices:
        cmd.extend(["-map", f"0:{idx}"])
    cmd.extend(["-c", "copy", "-f", "streamhash", "-hash", "sha256", "-"])
    proc = run_media(
        cmd, error=VerificationError, stage="FFmpeg copied stream hashing", check=check
    )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        raise VerificationError(
            f"FFmpeg copied stream hashing failed ({proc.returncode}): {detail}"
        )
    hashes = proc.stdout.decode("utf-8", errors="replace").splitlines()
    return [line.rpartition("=")[2].strip() for line in hashes if line.strip()]


def _packet_inventory(
    ffprobe_bin: str,
    media_path: Path,
    stream_index: int,
    *,
    check: Callable[[], None] | None,
    cross_container: bool,
) -> Generator[tuple[Fraction | None, str, Fraction | None, tuple[tuple[str, str], ...]]]:
    entries = "packet=pts_time,size"
    if cross_container:
        entries += ",duration_time:packet_side_data=side_data_type,skip_samples,discard_padding"
    records = _probe_records(
        ffprobe_bin,
        [
            "-select_streams",
            str(stream_index),
            "-show_entries",
            entries,
            str(media_path),
        ],
        section="packets",
        error=VerificationError,
        check=check,
    )
    with closing(records):
        for pkt in records:
            trim: list[tuple[str, str]] = []
            side_data = pkt.get("side_data_list")
            if isinstance(side_data, list):
                for item in cast(list[object], side_data):
                    if not isinstance(item, Mapping):
                        continue
                    side = cast(Mapping[str, object], item)
                    if side.get("side_data_type") == "Skip Samples":
                        skip = str(side.get("skip_samples", "0"))
                        padding = str(side.get("discard_padding", "0"))
                        if (skip, padding) != ("0", "0"):
                            trim.append((skip, padding))
            yield (
                _parse_optional_time(pkt.get("pts_time")),
                str(pkt.get("size", "")),
                _parse_optional_time(pkt.get("duration_time")),
                tuple(trim),
            )


def _packets_match(
    ffprobe_bin: str,
    source: Path,
    source_index: int,
    output: Path,
    output_index: int,
    *,
    tolerance: Fraction,
    check: Callable[[], None] | None,
    cross_container: bool = False,
) -> bool:
    expected = _packet_inventory(
        ffprobe_bin, source, source_index, check=check, cross_container=cross_container
    )
    actual = _packet_inventory(
        ffprobe_bin, output, output_index, check=check, cross_container=cross_container
    )
    matched = True
    with closing(expected), closing(actual):
        for a, b in zip_longest(expected, actual):
            if a is None or b is None:
                matched = False
                continue
            src_pts, src_size, src_duration, src_trim = a
            out_pts, out_size, out_duration, out_trim = b
            if (
                not src_size
                or src_size != out_size
                or src_pts is None
                or out_pts is None
                or abs(src_pts - out_pts) > tolerance
                or src_trim != out_trim
                or (
                    src_duration is not None
                    and out_duration is not None
                    and abs(src_duration - out_duration) > tolerance
                )
            ):
                matched = False
    return matched


def _attachment_hashes(
    ffmpeg_bin: str, media_path: Path, attachment_count: int, *, check: Callable[[], None] | None
) -> list[str] | None:
    if attachment_count == 0:
        return []
    hashes: list[str] = []
    with tempfile.TemporaryDirectory() as td:
        for idx in range(attachment_count):
            target = Path(td) / f"att_{idx}.bin"
            run_media(
                [
                    ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-nostdin",
                    f"-dump_attachment:t:{idx}",
                    str(target),
                    "-i",
                    str(media_path),
                ],
                error=VerificationError,
                stage="FFmpeg attachment extraction",
                check=check,
            )
            if not target.is_file():
                return None
            with target.open("rb") as handle:
                hashes.append(hashlib.file_digest(handle, "sha256").hexdigest())
    return hashes


def _decode_gray_frames(
    ffmpeg_bin: str,
    media_path: Path,
    stream_index: int,
    width: int,
    height: int,
    expected_count: int,
    *,
    check: Callable[[], None] | None,
) -> Generator[np.ndarray[tuple[int, int], np.dtype[np.uint8]]]:
    frame_bytes = width * height
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-i",
        str(media_path),
        "-map",
        f"0:{stream_index}",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-",
    ]
    with media_pipe(
        cmd,
        mode="read",
        error=VerificationError,
        stage=f"FFmpeg picture check ({media_path})",
        check=check,
    ) as pipe:
        for idx in range(expected_count):
            chunk = pipe.read(frame_bytes)
            if len(chunk) != frame_bytes:
                raise VerificationError(
                    f"Short picture decode for {media_path} at frame {idx}/{expected_count}: "
                    f"expected {frame_bytes} bytes, got {len(chunk)}"
                )
            yield np.frombuffer(chunk, dtype=np.uint8).reshape((height, width))
        if pipe.read(1):
            raise VerificationError(
                f"Picture decode for {media_path} exceeds expected {expected_count} frames"
            )


def _compare_streams(
    expected_streams: Sequence[ContainerStreamInfo],
    actual_streams: Sequence[ContainerStreamInfo],
    *,
    video_pos: int,
) -> VerificationCheck:
    problems: list[str] = []
    if len(expected_streams) != len(actual_streams):
        problems.append(f"stream count {len(actual_streams)} != source {len(expected_streams)}")
    for pos, (exp, act) in enumerate(zip(expected_streams, actual_streams, strict=False)):
        fields = ["codec_type", "language", "title", "dispositions", "filename", "mimetype"]
        if pos != video_pos:
            fields.append("codec_name")
        for field in fields:
            if getattr(exp, field) != getattr(act, field):
                problems.append(
                    f"stream {pos} {field}: {getattr(act, field)!r} != {getattr(exp, field)!r}"
                )
    return VerificationCheck(
        name="streams",
        passed=not problems,
        detail="; ".join(problems) if problems else f"{len(actual_streams)} streams match source",
    )


def _compare_chapters(
    expected: Sequence[ChapterInfo],
    actual: Sequence[ChapterInfo],
    *,
    tolerance: Fraction,
) -> VerificationCheck:
    if len(expected) != len(actual):
        return VerificationCheck(
            name="chapters",
            passed=False,
            detail=f"chapter count {len(actual)} != source {len(expected)}",
        )
    for idx, (exp, act) in enumerate(zip(expected, actual, strict=True)):
        if (
            abs(exp.start_time - act.start_time) > tolerance
            or abs(exp.end_time - act.end_time) > tolerance
            or exp.title != act.title
        ):
            return VerificationCheck(
                name="chapters",
                passed=False,
                detail=f"chapter {idx} differs: {act} != {exp}",
            )
    return VerificationCheck(name="chapters", passed=True, detail=f"{len(actual)} chapters match")


def verify_rendered_output(
    inspected: InspectedSource,
    plan: CropPlan,
    output_path: str | os.PathLike[str],
    *,
    luma_tolerance: float = 4.0,
    control: ExecutionControl | None = None,
) -> VerificationReport:
    """Independently verify geometry, timing, streams, color, chapters, and picture markers."""
    check = None if control is None or control.cancel is None else control.check
    ffprobe_bin = shutil.which("ffprobe")
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffprobe_bin is None or ffmpeg_bin is None:
        raise VerificationError("Both 'ffmpeg' and 'ffprobe' are required on PATH for verification")

    out = Path(output_path)
    if not out.is_file():
        raise VerificationError(f"Rendered candidate file does not exist: {out}")

    info = _run_ffprobe(
        ffprobe_bin,
        ["-show_format", "-show_streams", "-show_chapters", str(out)],
        error=VerificationError,
        check=check,
    )
    fmt_obj = info.get("format")
    if not isinstance(fmt_obj, Mapping):
        raise VerificationError("Missing format metadata in rendered candidate")
    fmt_names = {
        part.strip()
        for part in str(cast(Mapping[str, object], fmt_obj).get("format_name", "")).split(",")
    }
    if "matroska" not in fmt_names:
        raise VerificationError(f"Rendered candidate is not Matroska: {fmt_names}")

    raw_streams = info.get("streams")
    if not isinstance(raw_streams, list):
        raise VerificationError("Missing streams metadata in rendered candidate")
    stream_dicts = [
        cast(Mapping[str, object], s)
        for s in cast(list[object], raw_streams)
        if isinstance(s, Mapping)
    ]
    out_streams = tuple(_parse_stream_inventory(s) for s in stream_dicts)

    video_pos = next(
        pos
        for pos, s in enumerate(inspected.streams)
        if s.stream_index == inspected.stream_identity.stream_index
    )
    stream_check = _compare_streams(inspected.streams, out_streams, video_pos=video_pos)
    if not stream_check.passed:
        # Without a matching inventory, positional payload and timing comparisons are invalid.
        return VerificationReport(checks=(stream_check,))
    out_video = stream_dicts[video_pos]
    out_video_index = int(cast(int, out_video["index"]))

    checks: list[VerificationCheck] = []
    tolerance = Fraction(1, 1000)
    if inspected.container == "matroska":
        tolerance = max(inspected.time_base, tolerance)

    # 1. Raster, SAR=1:1, exact target DAR, and pixel format
    out_w = out_video.get("width")
    out_h = out_video.get("height")
    out_sar = _parse_ratio(out_video.get("sample_aspect_ratio"), separator=":")
    out_dar = _parse_ratio(out_video.get("display_aspect_ratio"), separator=":")
    exp_pix = output_pixel_format(plan.target.grid, error=VerificationError)
    out_pix = str(out_video.get("pix_fmt", ""))
    geom_ok = (
        out_w == plan.target.output_width
        and out_h == plan.target.output_height
        and out_sar == Fraction(1, 1)
        and (out_dar is None or out_dar == plan.target.dar)
        and out_pix == exp_pix
    )
    checks.append(
        VerificationCheck(
            name="geometry",
            passed=geom_ok,
            detail=f"{out_w}x{out_h} sar={out_sar} dar={out_dar} pix_fmt={out_pix}",
        )
    )

    # 2. Color tags preserved where present on source
    color_diffs: list[str] = []
    for attr, ff_key in (
        ("color_range", "color_range"),
        ("color_primaries", "color_primaries"),
        ("color_transfer", "color_transfer"),
        ("color_space", "color_space"),
        ("chroma_location", "chroma_location"),
    ):
        expected_val = getattr(inspected.color, attr)
        actual_val = out_video.get(ff_key)
        if expected_val is not None and actual_val != expected_val:
            color_diffs.append(f"{ff_key}: {actual_val!r} != {expected_val!r}")
    checks.append(
        VerificationCheck(
            name="color",
            passed=not color_diffs,
            detail="; ".join(color_diffs) if color_diffs else "color tags match source",
        )
    )

    # 3. Decoded presentation timestamps match source offsets and cadence
    frame_records = _probe_records(
        ffprobe_bin,
        ["-select_streams", str(out_video_index), "-show_entries", "frame=pts_time", str(out)],
        section="frames",
        error=VerificationError,
        check=check,
    )
    expected_pts = inspected.frame_pts_times
    pts_ok = True
    out_count = 0
    with closing(frame_records):
        for idx, frame in enumerate(frame_records):
            out_count += 1
            pts = _parse_optional_time(frame.get("pts_time"))
            if pts is None or idx >= len(expected_pts) or abs(expected_pts[idx] - pts) > tolerance:
                pts_ok = False
    checks.append(
        VerificationCheck(
            name="frame_timing",
            passed=pts_ok and out_count == len(expected_pts),
            detail=f"{out_count}/{len(expected_pts)} frame PTS within {tolerance}s",
        )
    )

    # 4. Non-video stream inventory, payload hashes, and packet timestamps
    checks.append(stream_check)
    other_pairs = [
        (pos, s.stream_index)
        for pos, s in enumerate(inspected.streams)
        if pos != video_pos and s.codec_type != "attachment"
    ]
    if other_pairs:
        src_hashes = _stream_hashes(
            ffmpeg_bin, inspected.path, [idx for _, idx in other_pairs], check=check
        )
        out_hashes = _stream_hashes(
            ffmpeg_bin, out, [out_streams[pos].stream_index for pos, _ in other_pairs], check=check
        )
        hash_ok = (
            len(src_hashes) == len(out_hashes) == len(other_pairs) and src_hashes == out_hashes
        )
        checks.append(
            VerificationCheck(
                name="copied_streams",
                passed=hash_ok,
                detail=f"{len(other_pairs)} copied stream payloads verified",
            )
        )
        pkt_bad: list[int] = []
        for pos, src_idx in other_pairs:
            if not _packets_match(
                ffprobe_bin,
                inspected.path,
                src_idx,
                out,
                out_streams[pos].stream_index,
                tolerance=tolerance,
                check=check,
                cross_container=inspected.container != "matroska",
            ):
                pkt_bad.append(pos)
        checks.append(
            VerificationCheck(
                name="copied_packet_timing",
                passed=not pkt_bad,
                detail=f"mismatched streams: {pkt_bad}"
                if pkt_bad
                else "all copied packet times match",
            )
        )

    # 5. Attachments
    src_att_count = sum(1 for s in inspected.streams if s.codec_type == "attachment")
    out_att_count = sum(1 for s in out_streams if s.codec_type == "attachment")
    if src_att_count or out_att_count:
        src_att = _attachment_hashes(ffmpeg_bin, inspected.path, src_att_count, check=check)
        out_att = _attachment_hashes(ffmpeg_bin, out, out_att_count, check=check)
        att_ok = (
            src_att_count == out_att_count
            and src_att is not None
            and out_att is not None
            and src_att == out_att
        )
        checks.append(
            VerificationCheck(
                name="attachments",
                passed=att_ok,
                detail=f"{out_att_count}/{src_att_count} attachments SHA-256 verified",
            )
        )

    # 6. Chapters
    out_chapters = _parse_chapters(info.get("chapters"))
    checks.append(_compare_chapters(inspected.chapters, out_chapters, tolerance=tolerance))

    # 7. Independent pixel/marker comparison on every decoded frame
    if geom_ok and out_count == inspected.source_geometry.frame_count:
        src_frames = _decode_gray_frames(
            ffmpeg_bin,
            inspected.path,
            inspected.stream_identity.stream_index,
            inspected.source_geometry.stored_width,
            inspected.source_geometry.stored_height,
            inspected.source_geometry.frame_count,
            check=check,
        )
        out_frames = _decode_gray_frames(
            ffmpeg_bin,
            out,
            out_video_index,
            plan.target.output_width,
            plan.target.output_height,
            inspected.source_geometry.frame_count,
            check=check,
        )
        left, right = plan.source_geometry.active_columns
        worst_err = 0.0
        worst_frame = -1
        with closing(src_frames), closing(out_frames):
            for idx, (src_luma, out_luma) in enumerate(zip(src_frames, out_frames, strict=True)):
                crop = plan.crop_at_frame(idx)
                top = int(crop.top)
                bottom = int(crop.bottom)
                cropped = src_luma[top:bottom, left:right]
                expected = cv2.resize(
                    cropped,
                    (plan.target.output_width, plan.target.output_height),
                    interpolation=cv2.INTER_CUBIC,
                )
                delta = out_luma.astype(np.float32) - expected.astype(np.float32)
                err = float(np.mean(np.abs(delta)))
                if err > worst_err:
                    worst_err = err
                    worst_frame = idx
                if control is not None:
                    control.report(ProgressEvent(ProgressStage.VERIFYING, idx + 1, out_count))
        checks.append(
            VerificationCheck(
                name="picture_markers",
                passed=worst_err <= luma_tolerance,
                detail=(
                    f"max mean luma diff={worst_err:.3f} at frame {worst_frame} "
                    f"(tol={luma_tolerance})"
                ),
            )
        )

    return VerificationReport(checks=tuple(checks))
