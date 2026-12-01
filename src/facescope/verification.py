"""Independent output verification for replayed FaceScope MKV renders."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from facescope.errors import VerificationError
from facescope.inspection import (
    ChapterInfo,
    ContainerStreamInfo,
    InspectedSource,
    _parse_chapters,  # pyright: ignore[reportPrivateUsage]
    _parse_optional_time,  # pyright: ignore[reportPrivateUsage]
    _parse_ratio,  # pyright: ignore[reportPrivateUsage]
    _parse_stream_inventory,  # pyright: ignore[reportPrivateUsage]
    _run_ffprobe,  # pyright: ignore[reportPrivateUsage]
)
from facescope.plan import CropPlan, GridSpec, ShotPlan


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


def expected_output_pix_fmt(grid: GridSpec) -> str:
    """Return the expected SDR 8-bit pixel format for an output chroma grid."""
    if grid == GridSpec(x_step=2, y_step=2):
        return "yuv420p"
    if grid == GridSpec(x_step=2, y_step=1):
        return "yuv422p"
    if grid == GridSpec(x_step=1, y_step=1):
        return "yuv444p"
    raise VerificationError(f"Unsupported output raster chroma grid {grid}")


def _shot_for_frame(shots: Sequence[ShotPlan], frame_index: int) -> ShotPlan:
    for shot in shots:
        if shot.start_frame <= frame_index < shot.end_frame_exclusive:
            return shot
    raise VerificationError(f"Frame index {frame_index} not covered by any shot in plan")


def _stream_hashes(ffmpeg_bin: str, media_path: Path, stream_indices: Sequence[int]) -> list[str]:
    if not stream_indices:
        return []
    cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(media_path)]
    for idx in stream_indices:
        cmd.extend(["-map", f"0:{idx}"])
    cmd.extend(["-c", "copy", "-f", "streamhash", "-hash", "sha256", "-"])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return []
    return [line.rpartition("=")[2].strip() for line in proc.stdout.splitlines() if line.strip()]


def _packet_inventory(
    ffprobe_bin: str, media_path: Path, stream_index: int
) -> list[tuple[Fraction | None, str]]:
    data = _run_ffprobe(
        ffprobe_bin,
        [
            "-select_streams",
            str(stream_index),
            "-show_entries",
            "packet=pts_time,size",
            str(media_path),
        ],
    )
    packets = data.get("packets")
    if not isinstance(packets, list):
        return []
    result: list[tuple[Fraction | None, str]] = []
    for raw_pkt in cast(list[object], packets):
        if not isinstance(raw_pkt, Mapping):
            continue
        pkt = cast(Mapping[str, object], raw_pkt)
        pts = _parse_optional_time(pkt.get("pts_time"))
        result.append((pts, str(pkt.get("size", ""))))
    return result


def _attachment_hashes(
    ffmpeg_bin: str, media_path: Path, attachment_count: int
) -> list[str] | None:
    if attachment_count == 0:
        return []
    hashes: list[str] = []
    with tempfile.TemporaryDirectory() as td:
        for idx in range(attachment_count):
            target = Path(td) / f"att_{idx}.bin"
            proc = subprocess.run(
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
                capture_output=True,
                text=True,
                check=False,
            )
            if not target.is_file():
                _ = proc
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
) -> list[np.ndarray[tuple[int, int], np.dtype[np.uint8]]]:
    frame_bytes = width * height
    proc = subprocess.run(
        [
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
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise VerificationError(f"Failed decoding frames for picture check ({media_path}): {err}")
    if len(proc.stdout) != frame_bytes * expected_count:
        raise VerificationError(
            f"Decoded byte mismatch for {media_path}: expected {frame_bytes * expected_count}, "
            f"got {len(proc.stdout)}"
        )
    arr = np.frombuffer(proc.stdout, dtype=np.uint8).reshape((expected_count, height, width))
    return [arr[i] for i in range(expected_count)]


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
) -> VerificationReport:
    """Independently verify geometry, timing, streams, color, chapters, and picture markers."""
    ffprobe_bin = shutil.which("ffprobe")
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffprobe_bin is None or ffmpeg_bin is None:
        raise VerificationError("Both 'ffmpeg' and 'ffprobe' are required on PATH for verification")

    out = Path(output_path)
    if not out.is_file():
        raise VerificationError(f"Rendered candidate file does not exist: {out}")

    info = _run_ffprobe(ffprobe_bin, ["-show_format", "-show_streams", "-show_chapters", str(out)])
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
    if video_pos >= len(stream_dicts) or stream_dicts[video_pos].get("codec_type") != "video":
        raise VerificationError("Rendered candidate missing video stream at expected position")
    out_video = stream_dicts[video_pos]
    out_video_index = int(cast(int, out_video["index"]))

    checks: list[VerificationCheck] = []
    tolerance = max(inspected.time_base, Fraction(1, 1000))

    # 1. Raster, SAR=1:1, exact target DAR, and pixel format
    out_w = out_video.get("width")
    out_h = out_video.get("height")
    out_sar = _parse_ratio(out_video.get("sample_aspect_ratio"), separator=":")
    out_dar = _parse_ratio(out_video.get("display_aspect_ratio"), separator=":")
    exp_pix = expected_output_pix_fmt(plan.target.grid)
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
    frame_data = _run_ffprobe(
        ffprobe_bin,
        ["-select_streams", str(out_video_index), "-show_entries", "frame=pts_time", str(out)],
    )
    raw_frames = frame_data.get("frames")
    out_pts: list[Fraction] = []
    if isinstance(raw_frames, list):
        for raw_f in cast(list[object], raw_frames):
            if isinstance(raw_f, Mapping):
                pts = _parse_optional_time(cast(Mapping[str, object], raw_f).get("pts_time"))
                if pts is not None:
                    out_pts.append(pts)
    pts_ok = len(out_pts) == len(inspected.frame_pts_times) and all(
        abs(a - b) <= tolerance for a, b in zip(inspected.frame_pts_times, out_pts, strict=True)
    )
    checks.append(
        VerificationCheck(
            name="frame_timing",
            passed=pts_ok,
            detail=f"{len(out_pts)}/{len(inspected.frame_pts_times)} frame PTS within {tolerance}s",
        )
    )

    # 4. Non-video stream inventory, payload hashes, and packet timestamps
    checks.append(_compare_streams(inspected.streams, out_streams, video_pos=video_pos))
    other_pairs = [
        (pos, s.stream_index)
        for pos, s in enumerate(inspected.streams)
        if pos != video_pos and s.codec_type != "attachment"
    ]
    if other_pairs:
        src_hashes = _stream_hashes(ffmpeg_bin, inspected.path, [idx for _, idx in other_pairs])
        out_hashes = _stream_hashes(
            ffmpeg_bin, out, [out_streams[pos].stream_index for pos, _ in other_pairs]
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
            src_pkts = _packet_inventory(ffprobe_bin, inspected.path, src_idx)
            out_pkts = _packet_inventory(ffprobe_bin, out, out_streams[pos].stream_index)
            if len(src_pkts) != len(out_pkts) or any(
                a[1] != b[1] or a[0] is None or b[0] is None or abs(a[0] - b[0]) > tolerance
                for a, b in zip(src_pkts, out_pkts, strict=True)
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
        src_att = _attachment_hashes(ffmpeg_bin, inspected.path, src_att_count)
        out_att = _attachment_hashes(ffmpeg_bin, out, out_att_count)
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
    if geom_ok and len(out_pts) == inspected.source_geometry.frame_count:
        src_frames = _decode_gray_frames(
            ffmpeg_bin,
            inspected.path,
            inspected.stream_identity.stream_index,
            inspected.source_geometry.stored_width,
            inspected.source_geometry.stored_height,
            inspected.source_geometry.frame_count,
        )
        out_frames = _decode_gray_frames(
            ffmpeg_bin,
            out,
            out_video_index,
            plan.target.output_width,
            plan.target.output_height,
            inspected.source_geometry.frame_count,
        )
        worst_err = 0.0
        worst_frame = -1
        for idx, (src_luma, out_luma) in enumerate(zip(src_frames, out_frames, strict=True)):
            shot = _shot_for_frame(plan.shots, idx)
            top = int(shot.crop.top)
            bottom = int(shot.crop.bottom)
            cropped = src_luma[top:bottom, :]
            expected = cv2.resize(
                cropped,
                (plan.target.output_width, plan.target.output_height),
                interpolation=cv2.INTER_CUBIC,
            )
            err = float(np.mean(np.abs(out_luma.astype(np.float32) - expected.astype(np.float32))))
            if err > worst_err:
                worst_err = err
                worst_frame = idx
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
