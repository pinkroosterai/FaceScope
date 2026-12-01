"""Tests for Phase 6 diagnostic overlays, comparison views, and evaluation metrics."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from facescope import (
    AdaptiveCutDetector,
    CropReason,
    EncodingConfig,
    FaceObservation,
    GridSpec,
    RawDetection,
    SourceGeometry,
    SourceIdentity,
    StreamIdentity,
    draw_debug_overlay,
    evaluate_crop_plan,
    plan_static_shots,
    plan_video,
    render_comparison_frame,
    render_comparison_video,
    replay_crop_plan,
)


def _run_ffmpeg(*args: str) -> None:
    proc = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr}")


class _MarkerDetector:
    def __init__(self, input_size: tuple[int, int]) -> None:
        self._input_size = input_size

    @property
    def input_size(self) -> tuple[int, int]:
        return self._input_size

    def detect(self, canvas_bgr: NDArray[np.uint8]) -> Sequence[RawDetection]:
        mask = canvas_bgr.min(axis=2) > 220
        rows, cols = np.nonzero(mask)
        if rows.size == 0:
            return []
        return [
            RawDetection(
                left=float(cols.min()),
                top=float(rows.min()),
                right=float(cols.max() + 1),
                bottom=float(rows.max() + 1),
                confidence=0.95,
            )
        ]


def test_off_center_evaluation_retains_whole_face_where_center_clips(tmp_path: Path) -> None:
    # 320x240 CFR MKV with a single off-center bright face marker at y=10..58
    # Center crop for 320x240 -> 320x180 is [30, 210), which clips y=10..30!
    source = tmp_path / "offcenter.mkv"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=0x102030:s=320x240:r=24",
        "-frames:v",
        "8",
        "-vf",
        "drawbox=x=120:y=10:w=50:h=48:color=white:t=fill,format=yuv420p",
        "-c:v",
        "ffv1",
        str(source),
    )

    planning = plan_video(
        source,
        face_detector=_MarkerDetector((320, 240)),
        cut_detector=AdaptiveCutDetector(min_scene_len=5),
    )
    clean_out = tmp_path / "clean.mkv"
    replay = replay_crop_plan(
        planning.plan,
        source,
        clean_out,
        encoding=EncodingConfig(preset="ultrafast", crf=16),
    )

    report = evaluate_crop_plan(
        planning.plan,
        frame_rate=planning.inspected.frame_rate,
        analysis_seconds=planning.analysis_seconds,
        render_seconds=replay.render_seconds,
    )
    assert report.weighted_retained_fraction == Fraction(1, 1)
    assert report.center_weighted_retained_fraction < Fraction(1, 1)
    assert report.clipped_observation_count == 0
    assert report.center_clipped_observation_count == 8
    assert report.max_within_shot_travel == Fraction(0, 1)
    assert report.shots[0].within_shot_travel == Fraction(0, 1)
    assert report.shots[0].reason == CropReason.ALL_FACES_RETAINED
    assert report.analysis_realtime_ratio is not None and report.analysis_realtime_ratio >= 0.0
    assert report.render_realtime_ratio is not None and report.render_realtime_ratio >= 0.0

    # Separate comparison video & debug overlay check
    cmp_out = tmp_path / "compare.mkv"
    render_comparison_video(planning.plan, source, cmp_out, preset="ultrafast")
    assert cmp_out.is_file()
    assert cmp_out.read_bytes() != clean_out.read_bytes()

    sample_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    overlay = draw_debug_overlay(sample_frame, frame_index=0, plan=planning.plan)
    panel = render_comparison_frame(sample_frame, frame_index=0, plan=planning.plan)
    assert overlay.shape == (240, 320, 3)
    assert panel.shape[0] == 240
    assert panel.shape[1] > 320


def test_infeasible_shot_evaluation_reports_clipping_and_zero_travel() -> None:
    geom = SourceGeometry(640, 480, Fraction(1, 1), 4, GridSpec(2, 2))
    obs = [
        FaceObservation(
            0, 0, Fraction(100), Fraction(10), Fraction(260), Fraction(170), Fraction(9, 10)
        ),
        FaceObservation(
            1, 0, Fraction(100), Fraction(10), Fraction(260), Fraction(170), Fraction(9, 10)
        ),
        FaceObservation(
            0, 1, Fraction(400), Fraction(400), Fraction(460), Fraction(460), Fraction(7, 10)
        ),
    ]
    plan = plan_static_shots(
        source=SourceIdentity("sha256:" + ("c" * 64), 1024),
        stream=StreamIdentity(0, "h264"),
        source_geometry=geom,
        target_dar=Fraction(16, 9),
        output_grid=GridSpec(2, 2),
        shot_ranges=[(0, 4)],
        observations=obs,
    )
    report = evaluate_crop_plan(plan, frame_rate=Fraction(24, 1))
    assert report.clipped_observation_count == 1
    assert report.weighted_retained_fraction < Fraction(1, 1)
    assert report.max_within_shot_travel == Fraction(0, 1)
    assert report.analysis_seconds is None
    assert report.render_seconds is None
