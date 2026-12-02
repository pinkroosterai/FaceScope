"""Single-pass replay renderer and atomic output publication."""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

from facescope._limits import check_frame_count, check_frame_limit, check_media_raster
from facescope._media import run_media
from facescope._normalization import normalized_media
from facescope.errors import RenderError, SourceMismatchError, VerificationError
from facescope.geometry import output_pixel_format
from facescope.inspection import (
    InspectedSource,
    _mapping,  # pyright: ignore[reportPrivateUsage]
    _run_ffprobe,  # pyright: ignore[reportPrivateUsage]
    inspect_standalone_source,
)
from facescope.plan import CropPlan, validate_plan_for_source
from facescope.progress import ExecutionControl, ProgressEvent, ProgressStage
from facescope.verification import VerificationReport, verify_rendered_output


@dataclass(frozen=True, slots=True)
class EncodingConfig:
    """Video encoder settings for single-pass square-pixel MKV replay."""

    preset: str = "medium"
    crf: int = 16
    lossless: bool = False


@dataclass(frozen=True, slots=True)
class ReplayResult:
    """Result of replaying a validated CropPlan onto a destination MKV."""

    output_path: Path
    plan: CropPlan
    verification: VerificationReport | None
    render_seconds: float


def preflight_replay_capabilities(*, check: Callable[[], None] | None = None) -> tuple[str, str]:
    """Verify ffmpeg, ffprobe, libx264, and required filters are available."""
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if ffmpeg_bin is None or ffprobe_bin is None:
        raise RenderError("Missing 'ffmpeg' or 'ffprobe' on PATH; install FFmpeg first.")

    enc_proc = run_media(
        [ffmpeg_bin, "-hide_banner", "-encoders"],
        error=RenderError,
        stage="FFmpeg encoder query",
        timeout=30,
        check=check,
    )
    if enc_proc.returncode != 0 or b"libx264" not in enc_proc.stdout:
        raise RenderError("FFmpeg lacks required 'libx264' encoder")

    flt_proc = run_media(
        [ffmpeg_bin, "-hide_banner", "-filters"],
        error=RenderError,
        stage="FFmpeg filter query",
        timeout=30,
        check=check,
    )
    if flt_proc.returncode != 0:
        raise RenderError("Unable to query FFmpeg filters")
    for required in ("sendcmd", "crop", "scale", "setsar", "settb"):
        if required.encode() not in flt_proc.stdout:
            raise RenderError(f"FFmpeg lacks required filter '{required}'")

    return ffmpeg_bin, ffprobe_bin


def _sendcmd_script(
    plan: CropPlan, inspected: InspectedSource, *, check: Callable[[], None] | None = None
) -> Iterator[str]:
    pts_times = inspected.frame_pts_times
    previous: int | None = None
    for shot in plan.shots:
        tops = shot.applied_tops or (int(shot.crop_at_frame(shot.start_frame).top),)
        if check is not None:
            check()
        for frame, top in enumerate(tops, start=shot.start_frame):
            if check is not None and frame % 128 == 0:
                check()
            if previous is not None and top != previous:
                # Place the command strictly between adjacent MKV presentation times.
                midpoint_us = round((pts_times[frame - 1] + pts_times[frame]) * 500_000)
                yield f"{midpoint_us}us crop y {top};\n"
            previous = top


def replay_crop_plan(
    plan: CropPlan,
    source_path: str | os.PathLike[str],
    destination_path: str | os.PathLike[str],
    *,
    encoding: EncodingConfig | None = None,
    verify: bool = True,
    luma_tolerance: float = 4.0,
    processed_tag: str | None = None,
    max_frames: int | None = None,
    progress: Callable[[ProgressEvent], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> ReplayResult:
    """Revalidate a saved plan against source bytes/stream, render once, verify, and publish."""
    control = ExecutionControl(progress, cancel)
    check = None if cancel is None else control.check
    control.report(ProgressEvent(ProgressStage.PROBING))
    src_path = Path(source_path)
    dest_path = Path(destination_path)

    if src_path.resolve() == dest_path.resolve():
        raise RenderError("Destination path must differ from source path")

    out_pix_fmt = output_pixel_format(plan.target.grid, error=RenderError)
    check_media_raster(
        plan.target.output_width,
        plan.target.output_height,
        label="Output raster",
        error=RenderError,
    )
    check_media_raster(
        plan.source_geometry.stored_width,
        plan.source_geometry.stored_height,
        label="Source raster",
        error=RenderError,
    )
    check_frame_limit(max_frames, error=RenderError)
    check_frame_count(plan.source_geometry.frame_count, max_frames, error=RenderError)
    if processed_tag is not None and (
        not isinstance(cast(object, processed_tag), str)
        or re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", processed_tag) is None
    ):
        raise RenderError(
            "processed_tag must start with an ASCII letter and contain up to 64 "
            "ASCII letters, digits or underscores"
        )
    ffmpeg_bin, ffprobe_bin = preflight_replay_capabilities(check=check)
    validate_plan_for_source(plan, src_path, check=check)
    inspected = inspect_standalone_source(src_path, max_frames=max_frames, check=check)
    if inspected.stream_identity != plan.stream:
        raise SourceMismatchError(
            f"Stream mismatch: plan binds {plan.stream}, source has {inspected.stream_identity}"
        )
    if inspected.source_geometry != replace(plan.source_geometry, active_x=0, active_width=None):
        raise SourceMismatchError(
            f"Source geometry mismatch: plan has {plan.source_geometry}, "
            f"source has {inspected.source_geometry}"
        )

    cfg = EncodingConfig() if encoding is None else encoding
    if cfg.crf < 0 or cfg.crf > 51:
        raise RenderError(f"CRF must be in [0, 51], got {cfg.crf}")

    with normalized_media(inspected, max_frames=max_frames, control=control) as normalized:
        return _render_replay(
            plan,
            inspected,
            normalized,
            dest_path,
            cfg,
            ffmpeg_bin=ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            out_pix_fmt=out_pix_fmt,
            verify=verify,
            luma_tolerance=luma_tolerance,
            processed_tag=processed_tag,
            control=control,
        )


def _render_replay(
    plan: CropPlan,
    inspected: InspectedSource,
    normalized: InspectedSource,
    dest_path: Path,
    cfg: EncodingConfig,
    *,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    out_pix_fmt: str,
    verify: bool,
    luma_tolerance: float,
    processed_tag: str | None,
    control: ExecutionControl,
) -> ReplayResult:
    check = None if control.cancel is None else control.check
    dest_resolved = dest_path.resolve()
    dest_resolved.parent.mkdir(parents=True, exist_ok=True)
    src_resolved = normalized.path.resolve()

    fd, raw_candidate = tempfile.mkstemp(
        prefix=f".{dest_resolved.name}.",
        suffix=".tmp.mkv",
        dir=str(dest_resolved.parent),
    )
    os.close(fd)
    candidate_path = Path(raw_candidate)

    try:
        control.report(ProgressEvent(ProgressStage.ENCODING))
        started = time.perf_counter()
        with tempfile.TemporaryDirectory() as cmd_dir:
            with (Path(cmd_dir) / "commands.txt").open("w", encoding="utf-8") as schedule:
                schedule.writelines(_sendcmd_script(plan, normalized, check=check))
                has_commands = schedule.tell() > 0

            tb = normalized.time_base
            vf_parts = [f"settb={tb.numerator}/{tb.denominator}"]
            if has_commands:
                vf_parts.append("sendcmd=f=commands.txt")
            y0 = int(plan.crop_at_frame(0).top)
            crop_h = int(plan.shots[0].crop.height)
            geom = plan.source_geometry
            vf_parts.append(
                f"crop={geom.active_stored_width}:{crop_h}:{geom.active_x}:{y0}:exact=1"
            )
            vf_parts.append(
                f"scale={plan.target.output_width}:{plan.target.output_height}:flags=spline"
            )
            vf_parts.append("setsar=1/1")

            cmd: list[str] = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-copyts",
                "-i",
                str(src_resolved),
                "-map",
                "0",
                "-c",
                "copy",
                "-filter:v:0",
                ",".join(vf_parts),
                "-c:v:0",
                "libx264",
                "-preset",
                cfg.preset,
            ]
            if cfg.lossless:
                cmd.extend(["-qp", "0"])
            else:
                cmd.extend(["-crf", str(cfg.crf)])
            cmd.extend(
                [
                    "-pix_fmt",
                    out_pix_fmt,
                    "-enc_time_base",
                    "-1",
                    "-fps_mode",
                    "passthrough",
                ]
            )
            if inspected.color.color_range is not None:
                cmd.extend(["-color_range", inspected.color.color_range])
            if inspected.color.color_primaries is not None:
                cmd.extend(["-color_primaries", inspected.color.color_primaries])
            if inspected.color.color_transfer is not None:
                cmd.extend(["-color_trc", inspected.color.color_transfer])
            if inspected.color.color_space is not None:
                cmd.extend(["-colorspace", inspected.color.color_space])
            if inspected.color.chroma_location is not None:
                cmd.extend(["-chroma_sample_location", inspected.color.chroma_location])
            cmd.extend(["-map_chapters", "0", "-map_metadata", "0"])
            if normalized.container != inspected.container:
                cmd.extend(["-default_mode", "passthrough", "-avoid_negative_ts", "disabled"])
            if processed_tag is not None:
                cmd.extend(["-metadata", f"{processed_tag}=1"])
            cmd.append(str(candidate_path))

            proc = run_media(
                cmd, cwd=cmd_dir, error=RenderError, stage="FFmpeg replay", check=check
            )
            if proc.returncode != 0:
                detail = proc.stderr.decode("utf-8", errors="replace").strip()
                detail = detail or f"exit code {proc.returncode}"
                raise RenderError(f"FFmpeg single-pass render failed: {detail}")

        render_seconds = time.perf_counter() - started

        report: VerificationReport | None = None
        if verify:
            control.report(ProgressEvent(ProgressStage.VERIFYING))
            report = verify_rendered_output(
                inspected,
                plan,
                candidate_path,
                luma_tolerance=luma_tolerance,
                control=control if control.progress is not None or check is not None else None,
            )
            if not report.passed:
                failures = [f"{c.name}: {c.detail}" for c in report.checks if not c.passed]
                raise VerificationError(
                    "Rendered output failed independent verification: " + "; ".join(failures)
                )

        if processed_tag is not None:
            data = _run_ffprobe(
                ffprobe_bin,
                ["-show_entries", "format_tags", str(candidate_path)],
                error=VerificationError,
                check=check,
            )
            tags = _mapping(_mapping(data.get("format")).get("tags"))
            if not any(
                key.casefold() == processed_tag.casefold() and value == "1"
                for key, value in tags.items()
            ):
                raise VerificationError(f"Rendered output is missing marker {processed_tag}=1")
        control.check()
        os.replace(candidate_path, dest_resolved)
        return ReplayResult(
            output_path=dest_path,
            plan=plan,
            verification=report,
            render_seconds=render_seconds,
        )
    finally:
        if candidate_path.exists():
            candidate_path.unlink(missing_ok=True)
