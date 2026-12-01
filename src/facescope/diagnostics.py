"""Diagnostic overlay and side-by-side comparison video views, separate from clean output."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from facescope.analysis import iter_decoded_bgr_frames
from facescope.errors import RenderError
from facescope.geometry import centered_crop_top, select_crop_height
from facescope.inspection import inspect_mkv_source
from facescope.plan import CropPlan, ShotPlan, validate_plan_for_source


def _shot_index_for_frame(plan: CropPlan, frame_index: int) -> tuple[int, ShotPlan]:
    for idx, shot in enumerate(plan.shots):
        if shot.start_frame <= frame_index < shot.end_frame_exclusive:
            return idx, shot
    raise RenderError(f"Frame {frame_index} is outside plan shots")


def _draw_dashed_hline(
    canvas: NDArray[np.uint8],
    y: int,
    color: tuple[int, int, int],
    *,
    thickness: int = 2,
    dash: int = 12,
    gap: int = 8,
) -> None:
    width = canvas.shape[1]
    y_clamped = max(0, min(canvas.shape[0] - 1, y))
    for x in range(0, width, dash + gap):
        x_end = min(width - 1, x + dash)
        cv2.line(canvas, (x, y_clamped), (x_end, y_clamped), color, thickness=thickness)


def draw_debug_overlay(
    frame_bgr: NDArray[np.uint8],
    *,
    frame_index: int,
    plan: CropPlan,
) -> NDArray[np.uint8]:
    """Render an annotated display-space debug frame showing center, applied, and face boxes."""
    geom = plan.source_geometry
    disp_w = max(2, 2 * round(float(geom.display_width) / 2))
    disp_h = geom.stored_height
    display_frame = cast(
        NDArray[np.uint8],
        cv2.resize(frame_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA),
    )

    shot_idx, shot = _shot_index_for_frame(plan, frame_index)
    crop_h = int(shot.crop.height)
    applied_top = int(shot.crop.top)
    applied_bottom = int(shot.crop.bottom)
    center_top = centered_crop_top(geom, select_crop_height(geom, plan.target.dar))
    center_bottom = center_top + crop_h

    # Center-crop baseline: dashed cyan
    _draw_dashed_hline(display_frame, center_top, (255, 220, 0), thickness=2)
    _draw_dashed_hline(display_frame, center_bottom - 1, (255, 220, 0), thickness=2)
    cv2.putText(
        display_frame,
        f"center y={center_top}..{center_bottom}",
        (10, max(18, center_top + 18)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 220, 0),
        1,
        cv2.LINE_AA,
    )

    # Applied FaceScope crop: solid green
    cv2.rectangle(
        display_frame,
        (1, applied_top),
        (disp_w - 2, applied_bottom - 1),
        (60, 230, 60),
        2,
    )

    # Protected regions and weights observed at frame_index
    clipped_by_track = {
        (c.frame_index, c.track_id): c.retained_fraction for c in shot.clipped_observations
    }
    scale_x = disp_w / float(geom.display_width)
    for reg in shot.protected_regions:
        if reg.frame_index != frame_index:
            continue
        x0 = round(float(reg.left) * scale_x)
        y0 = round(float(reg.top))
        x1 = round(float(reg.right) * scale_x)
        y1 = round(float(reg.bottom))
        clipped_frac = clipped_by_track.get((reg.frame_index, reg.track_id))
        color = (40, 60, 255) if clipped_frac is not None else (255, 80, 220)
        cv2.rectangle(display_frame, (x0, y0), (x1, y1), color, 2)
        label = f"T{reg.track_id} w={float(reg.weight):.2f} c={float(reg.confidence):.2f}"
        if clipped_frac is not None:
            label += f" clip={float(clipped_frac):.2f}"
        cv2.putText(
            display_frame,
            label,
            (x0, max(16, y0 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    banner = (
        f"frame {frame_index} | shot {shot_idx} [{shot.start_frame},{shot.end_frame_exclusive}) | "
        f"{shot.reason.value} | y={applied_top}..{applied_bottom}"
    )
    cv2.rectangle(display_frame, (0, 0), (disp_w, 24), (0, 0, 0), -1)
    cv2.putText(
        display_frame,
        banner,
        (8, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return display_frame


def render_comparison_frame(
    frame_bgr: NDArray[np.uint8],
    *,
    frame_index: int,
    plan: CropPlan,
) -> NDArray[np.uint8]:
    """Build a three-panel comparison image: annotated source, center crop, and applied crop."""
    annotated = draw_debug_overlay(frame_bgr, frame_index=frame_index, plan=plan)
    disp_h, disp_w = annotated.shape[:2]

    geom = plan.source_geometry
    crop_h = select_crop_height(geom, plan.target.dar)
    center_top = centered_crop_top(geom, crop_h)
    _, shot = _shot_index_for_frame(plan, frame_index)
    applied_top = int(shot.crop.top)

    display_clean = cast(
        NDArray[np.uint8],
        cv2.resize(frame_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA),
    )
    panel_w = max(2, 2 * round((disp_h / 2) * float(plan.target.dar) / 2))
    panel_h = disp_h // 2

    center_crop = cv2.resize(
        display_clean[center_top : center_top + crop_h, :],
        (panel_w, panel_h),
        interpolation=cv2.INTER_AREA,
    )
    applied_crop = cv2.resize(
        display_clean[applied_top : applied_top + crop_h, :],
        (panel_w, panel_h),
        interpolation=cv2.INTER_AREA,
    )
    cv2.putText(
        center_crop, "Center crop", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 0), 2
    )
    cv2.putText(
        applied_crop, "FaceScope crop", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 230, 60), 2
    )

    right_stack = np.zeros((disp_h, panel_w, 3), dtype=np.uint8)
    right_stack[0:panel_h, :] = center_crop
    right_stack[panel_h : panel_h * 2, :] = applied_crop
    combined = np.hstack([annotated, right_stack])
    # Ensure even width and height for yuv420p encoding
    even_h = combined.shape[0] - (combined.shape[0] % 2)
    even_w = combined.shape[1] - (combined.shape[1] % 2)
    return combined[:even_h, :even_w]


def render_comparison_video(
    plan: CropPlan,
    source_path: str | os.PathLike[str],
    destination_path: str | os.PathLike[str],
    *,
    preset: str = "ultrafast",
    crf: int = 18,
) -> Path:
    """Render a standalone diagnostic comparison MKV separately from clean viewer output."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RenderError("Missing 'ffmpeg' on PATH")

    src = Path(source_path)
    dest = Path(destination_path)
    if src.resolve() == dest.resolve():
        raise RenderError("Comparison output path must differ from source path")

    validate_plan_for_source(plan, src)
    inspected = inspect_mkv_source(src)
    dest_resolved = dest.resolve()
    dest_resolved.parent.mkdir(parents=True, exist_ok=True)

    fd, raw_candidate = tempfile.mkstemp(
        prefix=f".{dest_resolved.name}.",
        suffix=".cmp.tmp.mkv",
        dir=str(dest_resolved.parent),
    )
    os.close(fd)
    candidate = Path(raw_candidate)

    try:
        frames_iter = iter_decoded_bgr_frames(inspected)
        first_frame = next(frames_iter, None)
        if first_frame is None:
            raise RenderError("Source yielded 0 frames for comparison view")
        first_panel = render_comparison_frame(first_frame, frame_index=0, plan=plan)
        out_h, out_w = first_panel.shape[:2]

        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            f"{inspected.frame_rate.numerator}/{inspected.frame_rate.denominator}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            str(candidate),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        assert proc.stderr is not None
        try:
            proc.stdin.write(first_panel.tobytes())
            for idx, frame in enumerate(frames_iter, start=1):
                panel = render_comparison_frame(frame, frame_index=idx, plan=plan)
                proc.stdin.write(panel.tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass
        stderr_text = proc.stderr.read().decode("utf-8", errors="replace").strip()
        returncode = proc.wait()
        if returncode != 0:
            raise RenderError(f"Comparison video encoding failed ({returncode}): {stderr_text}")

        os.replace(candidate, dest_resolved)
        return dest
    finally:
        if candidate.exists():
            candidate.unlink(missing_ok=True)
