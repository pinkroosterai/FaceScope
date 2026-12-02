"""Diagnostic overlay and side-by-side comparison video views, separate from clean output."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass, replace
from heapq import nsmallest
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from facescope._media import media_pipe
from facescope.analysis import iter_decoded_bgr_frames
from facescope.errors import PlanValidationError, RenderError, SourceMismatchError
from facescope.evaluation import COMPARISON_LABELS, comparison_paths
from facescope.geometry import centered_crop_top, select_crop_height
from facescope.inspection import inspect_mkv_source, inspect_standalone_source
from facescope.plan import (
    CropPlan,
    ShotPlan,
    ShotReview,
    validate_crop_plan,
    validate_plan_for_source,
)


@dataclass(frozen=True, slots=True)
class ReviewStill:
    """One flagged shot's annotated comparison in display-space BGR pixels."""

    shot_index: int
    review: ShotReview
    image: NDArray[np.uint8]


def render_review_stills(
    plan: CropPlan, source_path: str | os.PathLike[str]
) -> tuple[ReviewStill, ...]:
    """Decode up to the last selected frame and return at most 12 stills, longest shot first."""
    validate_crop_plan(plan)

    def candidates() -> Iterator[tuple[int, int, ShotReview]]:
        for index, shot in enumerate(plan.shots):
            review = shot.review()
            if review.frame_index is not None:
                yield (shot.start_frame - shot.end_frame_exclusive, index, review)

    selected = nsmallest(12, candidates(), key=lambda row: (row[0], row[1]))
    if not selected:
        return ()
    inspected = inspect_standalone_source(Path(source_path), max_frames=None, check=None)
    if (
        inspected.source_identity != plan.source
        or inspected.stream_identity != plan.stream
        or inspected.source_geometry != replace(plan.source_geometry, active_x=0, active_width=None)
    ):
        raise SourceMismatchError("Review still source does not match the plan binding")

    pending = {review.frame_index: (index, review) for _, index, review in selected}
    rendered: dict[int, ReviewStill] = {}
    with closing(iter_decoded_bgr_frames(inspected)) as decoded:
        for frame_index, frame in enumerate(decoded):
            match = pending.pop(frame_index, None)
            if match is None:
                continue
            index, review = match
            image = render_comparison_frame(frame, frame_index=frame_index, plan=plan)
            rendered[index] = ReviewStill(index, review, image)
            if not pending:
                break
    if pending:
        raise RenderError("Source ended before all selected review frames were decoded")
    return tuple(rendered[index] for _, index, _ in selected)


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
    crop = shot.crop_at_frame(frame_index)
    crop_h = int(crop.height)
    applied_top = int(crop.top)
    applied_bottom = int(crop.bottom)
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

    if shot.applied_tops:
        _draw_dashed_hline(display_frame, int(shot.crop.top), (0, 170, 255))
        _draw_dashed_hline(display_frame, int(shot.crop.bottom) - 1, (0, 170, 255))

    scale_x = disp_w / float(geom.display_width)
    left = max(1, round(float(crop.left) * scale_x))
    right = min(disp_w - 2, round(float(crop.right) * scale_x) - 1)
    # Applied FaceScope crop: solid green
    cv2.rectangle(
        display_frame,
        (left, applied_top),
        (right, applied_bottom - 1),
        (60, 230, 60),
        2,
    )

    # Protected regions and weights observed at frame_index
    for reg in shot.protected_regions:
        if reg.frame_index != frame_index:
            continue
        x0 = round(float(reg.left) * scale_x)
        y0 = round(float(reg.top))
        x1 = round(float(reg.right) * scale_x)
        y1 = round(float(reg.bottom))
        overlap = max(0, min(reg.bottom, crop.bottom) - max(reg.top, crop.top))
        retained = overlap / (reg.bottom - reg.top)
        color = (40, 60, 255) if retained < 1 else (255, 80, 220)
        cv2.rectangle(display_frame, (x0, y0), (x1, y1), color, 2)
        label = f"T{reg.track_id} w={float(reg.weight):.2f} c={float(reg.confidence):.2f}"
        if retained < 1:
            label += f" retained={float(retained):.2f}"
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
        f"{shot.strategy.value}: {shot.reason.value} | y={applied_top}..{applied_bottom} | "
        f"best static y={int(shot.crop.top)}"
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
    applied_top = int(plan.crop_at_frame(frame_index).top)

    left, right = geom.active_columns
    display_clean = cv2.resize(
        frame_bgr[:, left:right],
        (max(1, round(disp_w * float(geom.active_display_width / geom.display_width))), disp_h),
        interpolation=cv2.INTER_AREA,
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


def _four_path_panel(
    frame_bgr: NDArray[np.uint8],
    frame_index: int,
    plan: CropPlan,
    shot: ShotPlan,
    paths: tuple[tuple[int, ...], ...],
) -> NDArray[np.uint8]:
    height = int(shot.crop.height)
    panel_h = max(2, 2 * (plan.source_geometry.stored_height // 4))
    panel_w = max(2, 2 * round(panel_h * float(plan.target.dar) / 2))
    offset = frame_index - shot.start_frame
    left, right = plan.source_geometry.active_columns
    panels: list[NDArray[np.uint8]] = []
    for label, path in zip(COMPARISON_LABELS, paths, strict=True):
        top = path[offset]
        panel = cv2.resize(
            frame_bgr[top : top + height, left:right],
            (panel_w, panel_h),
            interpolation=cv2.INTER_AREA,
        )
        caption = f"{label} | frame {frame_index} | y={top}"
        if label == "Selected":
            caption += f" | {shot.strategy.value}"
        cv2.rectangle(panel, (0, 0), (panel_w, 23), (0, 0, 0), -1)
        cv2.putText(panel, caption, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        panels.append(cast(NDArray[np.uint8], panel))
    return np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:])))


def render_four_path_frame(
    frame_bgr: NDArray[np.uint8], *, frame_index: int, plan: CropPlan
) -> NDArray[np.uint8]:
    """Build a labeled 2-by-2 diagnostic from four crops of the same source frame."""
    shot = plan.shot_at_frame(frame_index)
    return _four_path_panel(frame_bgr, frame_index, plan, shot, comparison_paths(plan, shot))


def render_composition_frame(
    frame_bgr: NDArray[np.uint8], *, frame_index: int, plan: CropPlan
) -> NDArray[np.uint8]:
    """Show the actual Phase 2 and composition placements on one presentation frame."""
    if plan.composition_profile_id is None:
        raise PlanValidationError("Composition comparison requires a composition plan")
    shot = plan.shot_at_frame(frame_index)
    moving = shot.original_motion_tops or shot.applied_tops
    selected = (
        moving[frame_index - shot.start_frame]
        if moving
        else int(shot.crop_at_frame(frame_index).top)
    )
    baseline = selected if moving else int(shot.crop.top)
    return _placement_pair(
        frame_bgr, frame_index, plan, shot, (("Phase 2", baseline), ("Composition", selected))
    )


def render_motion_refinement_frame(
    frame_bgr: NDArray[np.uint8], *, frame_index: int, plan: CropPlan
) -> NDArray[np.uint8]:
    """Show original AUTO and applied rows from the same source frame."""
    if plan.refinement_profile_id is None:
        raise PlanValidationError("Motion refinement comparison requires a refinement plan")
    shot = plan.shot_at_frame(frame_index)
    selected = int(shot.crop_at_frame(frame_index).top)
    baseline = (
        shot.original_motion_tops[frame_index - shot.start_frame]
        if shot.original_motion_tops
        else selected
    )
    return _placement_pair(
        frame_bgr, frame_index, plan, shot, (("Original AUTO", baseline), ("Refined", selected))
    )


def _placement_pair(
    frame_bgr: NDArray[np.uint8],
    frame_index: int,
    plan: CropPlan,
    shot: ShotPlan,
    placements: tuple[tuple[str, int], tuple[str, int]],
) -> NDArray[np.uint8]:
    height = plan.target.output_height
    width = plan.target.output_width
    left, right = plan.source_geometry.active_columns
    panels: list[NDArray[np.uint8]] = []
    for label, top in placements:
        crop = frame_bgr[top : top + int(shot.crop.height), left:right]
        panel = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
        cv2.putText(
            panel,
            f"{label} | frame {frame_index} | y={top}",
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        panels.append(cast(NDArray[np.uint8], panel))
    return np.hstack(panels)


def render_comparison_video(
    plan: CropPlan,
    source_path: str | os.PathLike[str],
    destination_path: str | os.PathLike[str],
    *,
    preset: str = "ultrafast",
    crf: int = 18,
    four_paths: bool = False,
    composition_pair: bool = False,
    refinement_pair: bool = False,
) -> Path:
    """Render a synchronized comparison at nominal frame rate, separate from clean replay."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RenderError("Missing 'ffmpeg' on PATH")

    if refinement_pair and (four_paths or composition_pair or plan.refinement_profile_id is None):
        raise PlanValidationError(
            "Refinement pair requires a refinement plan and no other panel mode"
        )
    if composition_pair and (four_paths or plan.composition_profile_id is None):
        raise PlanValidationError("Composition pair requires a composition plan and no four_paths")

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

    frames_iter = iter_decoded_bgr_frames(inspected)
    try:
        first_frame = next(frames_iter, None)
        if first_frame is None:
            raise RenderError("Source yielded 0 frames for comparison view")
        all_paths = tuple(comparison_paths(plan, shot) for shot in plan.shots) if four_paths else ()
        shot_index = 0

        def panel_for(frame: NDArray[np.uint8], index: int) -> NDArray[np.uint8]:
            nonlocal shot_index
            if refinement_pair:
                return render_motion_refinement_frame(frame, frame_index=index, plan=plan)
            if composition_pair:
                return render_composition_frame(frame, frame_index=index, plan=plan)
            if not four_paths:
                return render_comparison_frame(frame, frame_index=index, plan=plan)
            if index >= plan.shots[shot_index].end_frame_exclusive:
                shot_index += 1
            return _four_path_panel(
                frame, index, plan, plan.shots[shot_index], all_paths[shot_index]
            )

        first_panel = panel_for(first_frame, 0)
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
        with media_pipe(
            cmd, mode="write", error=RenderError, stage="Comparison video encoding"
        ) as pipe:
            pipe.write(first_panel.tobytes())
            for idx, frame in enumerate(frames_iter, start=1):
                panel = panel_for(frame, idx)
                pipe.write(panel.tobytes())

        os.replace(candidate, dest_resolved)
        return dest
    finally:
        frames_iter.close()
        if candidate.exists():
            candidate.unlink(missing_ok=True)
