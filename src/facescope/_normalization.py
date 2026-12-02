"""Temporary, independently verified Matroska stream copy for standalone media."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable, Generator
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

from facescope._media import run_media
from facescope.errors import InspectionError, RemuxError, VerificationError
from facescope.inspection import (
    InspectedSource,
    inspect_mkv_source,
    preflight_inspection_capabilities,
)
from facescope.progress import ExecutionControl, ProgressEvent, ProgressStage
from facescope.verification import (
    _compare_chapters,  # pyright: ignore[reportPrivateUsage]
    _compare_streams,  # pyright: ignore[reportPrivateUsage]
    _packets_match,  # pyright: ignore[reportPrivateUsage]
    _stream_hashes,  # pyright: ignore[reportPrivateUsage]
)


def _verify_remux(
    source: InspectedSource,
    normalized: InspectedSource,
    ffmpeg: str,
    check: Callable[[], None] | None,
) -> None:
    streams = _compare_streams(source.streams, normalized.streams, video_pos=-1)
    if not streams.passed:
        raise RemuxError(f"Normalized stream inventory differs: {streams.detail}")
    if (
        source.stream_identity.stream_index != normalized.stream_identity.stream_index
        or source.source_geometry != normalized.source_geometry
        or source.pix_fmt != normalized.pix_fmt
        or source.frame_rate != normalized.frame_rate
        or source.color != normalized.color
    ):
        raise RemuxError("Normalized video stream, geometry, cadence or color differs")
    tolerance = Fraction(1, 1000)
    for pts, remuxed_pts in zip(source.frame_pts_times, normalized.frame_pts_times, strict=True):
        if check is not None:
            check()
        if abs(pts - remuxed_pts) > tolerance:
            raise RemuxError("Normalized video presentation timestamps differ by more than 1 ms")
    if any(stream.codec_type == "attachment" for stream in source.streams):
        raise RemuxError("MP4 and AVI with attachments cannot be normalized")
    indices = [stream.stream_index for stream in source.streams]
    normalized_indices = [stream.stream_index for stream in normalized.streams]
    src_hashes = _stream_hashes(ffmpeg, source.path, indices, check=check)
    dst_hashes = _stream_hashes(ffmpeg, normalized.path, normalized_indices, check=check)
    if len(src_hashes) != len(indices) or src_hashes != dst_hashes:
        raise RemuxError("Normalized stream payloads differ")
    ffprobe = preflight_inspection_capabilities()
    for src, dst in zip(indices, normalized_indices, strict=True):
        if src != source.stream_identity.stream_index and not _packets_match(
            ffprobe,
            source.path,
            src,
            normalized.path,
            dst,
            tolerance=tolerance,
            check=check,
            cross_container=True,
        ):
            raise RemuxError(
                f"Normalized packet timing, size or sample trimming differs for stream {src}"
            )
    chapters = _compare_chapters(source.chapters, normalized.chapters, tolerance=tolerance)
    if not chapters.passed:
        raise RemuxError(f"Normalized chapters differ: {chapters.detail}")


@contextmanager
def normalized_media(
    source: InspectedSource, *, max_frames: int | None, control: ExecutionControl
) -> Generator[InspectedSource]:
    """Yield the input MKV or a verified temporary MKV, removed on exit."""
    if source.container == "matroska":
        yield source
        return
    control.report(ProgressEvent(ProgressStage.REMUX))
    check = None if control.cancel is None else control.check
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RemuxError("Missing 'ffmpeg' on PATH; install FFmpeg first")
    with tempfile.TemporaryDirectory(prefix="facescope-remux-") as temp:
        candidate = Path(temp) / "normalized.mkv"
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-copyts",
            "-i",
            str(source.path.absolute()),
            "-map",
            "0",
            "-c",
            "copy",
            "-map_metadata",
            "0",
            "-map_chapters",
            "0",
            "-default_mode",
            "passthrough",
            "-avoid_negative_ts",
            "disabled",
            str(candidate),
        ]
        process = run_media(command, error=RemuxError, stage="FFmpeg remux", check=check)
        if process.returncode != 0:
            raise RemuxError(
                f"FFmpeg stream copy failed: {process.stderr.decode(errors='replace').strip()}"
            )
        try:
            normalized = inspect_mkv_source(candidate, max_frames=max_frames, check=check)
            _verify_remux(source, normalized, ffmpeg, check)
        except RemuxError:
            raise
        except (InspectionError, VerificationError) as exc:
            raise RemuxError(f"Unable to verify normalized MKV: {exc}") from exc
        yield normalized
