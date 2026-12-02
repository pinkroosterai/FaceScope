"""Tests for Phase 6 diagnostic overlays, comparison views, and evaluation metrics."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from facescope import (
    AdaptiveCutDetector,
    CompositionReason,
    CropReason,
    EncodingConfig,
    FaceObservation,
    GridSpec,
    ImportanceWeights,
    InspectedSource,
    PlanningPolicy,
    RawDetection,
    RefinementReason,
    ReviewFlag,
    SourceGeometry,
    SourceIdentity,
    SourceMismatchError,
    StreamIdentity,
    compare_composition,
    compare_crop_paths,
    compare_motion_refinement,
    draw_debug_overlay,
    evaluate_crop_plan,
    plan_static_shots,
    plan_video,
    render_comparison_frame,
    render_comparison_video,
    render_composition_frame,
    render_four_path_frame,
    render_motion_refinement_frame,
    render_review_stills,
    replay_crop_plan,
)
from facescope.inspection import ColorInterpretation
from facescope.planner import select_applied_shot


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
    four_out = tmp_path / "four.mkv"
    render_comparison_video(planning.plan, source, four_out, four_paths=True)
    assert four_out.is_file()

    sample_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    overlay = draw_debug_overlay(sample_frame, frame_index=0, plan=planning.plan)
    panel = render_comparison_frame(sample_frame, frame_index=0, plan=planning.plan)
    assert overlay.shape == (240, 320, 3)
    assert panel.shape[0] == 240
    assert panel.shape[1] > 320


def test_review_stills_are_capped_sorted_and_source_bound(tmp_path: Path) -> None:
    source = tmp_path / "reviews.mkv"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=128x128:r=24",
        "-frames:v",
        "18",
        "-c:v",
        "ffv1",
        str(source),
    )
    native = plan_video(source, face_detector=_MarkerDetector((128, 128)))
    single = native.plan.shots[0]
    ranges = [(i, i + 1) for i in range(13)] + [(13, 16), (16, 18)]
    plan = replace(
        native.plan,
        shots=tuple(replace(single, start_frame=a, end_frame_exclusive=b) for a, b in ranges),
    )
    stills = render_review_stills(plan, source)
    assert [still.shot_index for still in stills] == [13, 14, *range(10)]
    assert [still.review.frame_index for still in stills] == [14, 17, *range(10)]
    assert all(still.review.flags == (ReviewFlag.NO_FACES_DETECTED,) for still in stills)
    image = stills[0].image
    assert image.dtype == np.uint8 and image.shape[0] == 128 and image.shape[1] > 128
    # Change the bound bytes without changing the decodable stream.
    stale = replace(plan, source=replace(plan.source, byte_size=plan.source.byte_size + 1))
    with pytest.raises(SourceMismatchError, match="source does not match"):
        render_review_stills(stale, source)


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


def test_four_paths_share_frames_and_ignore_cut_travel_and_missing_faces() -> None:
    geom = SourceGeometry(160, 160, Fraction(1), 7, GridSpec(2, 2))
    times = tuple(Fraction(t) for t in (0, 1, 2, 3, 5, 6, 8))
    plan = plan_static_shots(
        source=SourceIdentity("sha256:" + ("c" * 64), 1024),
        stream=StreamIdentity(0, "h264"),
        source_geometry=geom,
        target_dar=Fraction(16, 9),
        output_grid=GridSpec(2, 2),
        shot_ranges=[(0, 6), (6, 7)],
        observations=[
            FaceObservation(
                i, 0, Fraction(0), Fraction(y), Fraction(30), Fraction(y + 20), Fraction(1)
            )
            for i, y in ((0, 0), (1, 0), (2, 0), (4, 140), (5, 140))
        ],
        weights=ImportanceWeights(Fraction(0), Fraction(0), Fraction(1)),
    )
    dynamic = select_applied_shot(
        plan.shots[0],
        (0, 0, 0, 0, 70, 70),
        source_geometry=geom,
        shot_timestamps=times[:6],
        max_speed=Fraction(1),
        max_acceleration=Fraction(1),
    )
    plan = replace(
        plan, policy=PlanningPolicy.AUTO, profile_id="test", shots=(dynamic, plan.shots[1])
    )
    report = compare_crop_paths(
        plan,
        times,
        source_duration_seconds=9,
        analysis_seconds=3,
        planning_seconds=1,
        render_seconds=2,
    )
    first, after_cut = report.shots
    center, static, tracker, selected = first.paths
    assert first.reason == CropReason.MOTION_SELECTED
    assert (center.retention, static.retention, tracker.retention, selected.retention) == (
        0,
        Fraction(3, 5),
        Fraction(3, 5),
        1,
    )
    assert selected.retention_delta_vs_static == Fraction(2, 5)
    assert selected.clipped_delta_vs_static == -2
    assert [c.frame_index for c in static.clipped] == [4, 5]
    assert tracker.tops == (0, 0, 0, 0, 18, 30)
    assert selected.motion.travel == 70
    assert selected.motion.stationary_ratio == Fraction(4, 5)
    assert selected.motion.peak_speed == Fraction(7, 18)
    assert selected.motion.peak_acceleration == Fraction(7, 27)
    assert after_cut.paths[3].motion.travel == 0
    assert after_cut.paths[3].motion.stationary_ratio is None
    assert after_cut.paths[3].retention is None
    assert report.fallback_counts == {}
    assert report.analysis_realtime_ratio == 1 / 3
    assert report.planning_realtime_ratio == 1 / 9
    assert report.render_realtime_ratio == 2 / 9

    # Row-coded source: selected bottom-right samples rows 70..159, sober best-static stays at 0.
    source = np.broadcast_to(np.arange(160, dtype=np.uint8)[:, None, None], (160, 160, 3)).copy()
    panel = render_four_path_frame(source, frame_index=4, plan=plan)
    assert panel.shape == (160, 284, 3)
    assert int(panel[120, 200, 0]) - int(panel[40, 200, 0]) == 70

    fallback = replace(
        dynamic,
        strategy=plan.shots[1].strategy,
        reason=CropReason.SOLVER_FAILED,
        applied_tops=(),
        clipped_observations=static.clipped,
    )
    fallback_plan = replace(plan, shots=(fallback, plan.shots[1]))
    fallback_report = compare_crop_paths(fallback_plan, times, source_duration_seconds=9)
    assert fallback_report.fallback_counts == {CropReason.SOLVER_FAILED: 1}
    assert fallback_report.fallback_rate == Fraction(1, 2)

    # The moving reference must use the actual automatic path, not its static row.
    composed = replace(
        plan,
        composition_profile_id="fixture",
        shots=(
            replace(dynamic, composition_reason=CompositionReason.MOVING_UNCHANGED),
            replace(plan.shots[1], composition_reason=CompositionReason.NO_USABLE_EYES),
        ),
    )
    moving, empty = compare_composition(composed)
    assert moving.baseline_tops == moving.selected_tops == (0, 0, 0, 0, 70, 70)
    assert moving.baseline == moving.selected and moving.baseline.retention == 1
    assert empty.baseline.retention is None and empty.selected.eye_deviation is None
    pair = render_composition_frame(source, frame_index=4, plan=composed)
    assert np.array_equal(pair[24:, :160], pair[24:, 160:])

    # The refinement pair is a different comparison; fixed-composition panels must not include it.
    moving_shot = composed.shots[0]
    refined = replace(
        composed,
        refinement_profile_id="fixture",
        shots=(
            replace(
                moving_shot,
                refinement_reason=RefinementReason.ADJUSTED,
                original_motion_tops=moving_shot.applied_tops,
                applied_tops=(0, 0, 0, 0, 66, 66),
                protected_regions=tuple(
                    replace(r, bottom=Fraction(156), eye_midpoint_y=Fraction(150))
                    if r.frame_index >= 4
                    else r
                    for r in moving_shot.protected_regions
                ),
            ),
            composed.shots[1],
        ),
    )
    facts = InspectedSource(
        Path("fixture.mkv"),
        plan.source,
        plan.stream,
        geom,
        "yuv420p",
        Fraction(1),
        Fraction(1, 1000),
        Fraction(0),
        Fraction(0),
        times,
        ColorInterpretation(None, None, None, None, None, None),
        (),
        (),
    )
    (report,) = compare_motion_refinement(refined, facts)
    assert report.baseline_tops == (0, 0, 0, 0, 70, 70)
    assert report.selected_tops == (0, 0, 0, 0, 66, 66)
    assert report.observation_count == 5 and report.usable_eye_count == 2
    assert report.baseline.eye_deviation == Fraction(7, 144)
    assert report.selected.eye_deviation == Fraction(1, 240)
    assert report.selected.loss < report.baseline.loss
    assert report.worsened_observation_count == 0
    assert report.baseline.retention == report.selected.retention == 1
    assert report.baseline_motion.travel == 70 and report.selected_motion.travel == 66
    assert report.selected_motion.peak_speed == Fraction(11, 30)
    a, _ = compare_composition(refined)
    assert a.baseline_tops == a.selected_tops == report.baseline_tops
    pair = render_motion_refinement_frame(source, frame_index=4, plan=refined)
    assert (pair[32, 90, 0], pair[32, 250, 0]) == (102, 98)
    pair = render_composition_frame(source, frame_index=4, plan=refined)
    assert np.array_equal(pair[24:, :160], pair[24:, 160:])
    with pytest.raises(SourceMismatchError):
        compare_motion_refinement(
            refined, replace(facts, source_identity=SourceIdentity("other", 1))
        )


def test_composition_comparison_reports_exact_metrics_and_keeps_best_static_label() -> None:
    plan = plan_static_shots(
        source=SourceIdentity("sha256:" + ("c" * 64), 1024),
        stream=StreamIdentity(0, "h264"),
        source_geometry=SourceGeometry(160, 160, Fraction(1), 1, GridSpec(2, 2)),
        target_dar=Fraction(16, 9),
        output_grid=GridSpec(2, 2),
        shot_ranges=[(0, 1)],
        observations=[
            FaceObservation(
                0, 0, Fraction(60), Fraction(42), Fraction(90), Fraction(66), Fraction(1)
            )
        ],
    )
    (shot,) = plan.shots
    composed = replace(
        plan,
        composition_profile_id="fixture",
        shots=(
            replace(
                shot,
                composed_top=22,
                composition_reason=CompositionReason.ADJUSTED,
                protected_regions=(
                    replace(shot.protected_regions[0], eye_midpoint_y=Fraction(50)),
                ),
            ),
        ),
    )
    (report,) = compare_composition(composed)
    assert report.baseline_tops == (34,) and report.selected_tops == (22,)
    assert report.baseline.eye_deviation == Fraction(97, 720)
    assert report.selected.eye_deviation == Fraction(1, 720)
    assert report.baseline.box_top_clearance == Fraction(8, 90)
    assert report.selected.box_top_clearance == Fraction(20, 90)
    assert report.observation_count == report.usable_eye_count == 1
    assert report.worsened_observation_count == 0
    assert report.baseline.retention == report.selected.retention == 1
    assert report.baseline.clipped == report.selected.clipped == ()
    (_, best, _, selected) = (
        compare_crop_paths(composed, (Fraction(0),), source_duration_seconds=1).shots[0].paths
    )
    assert best.tops == (34,) and selected.tops == (22,)
    source = np.broadcast_to(np.arange(160, dtype=np.uint8)[:, None, None], (160, 160, 3)).copy()
    pair = render_composition_frame(source, frame_index=0, plan=composed)
    assert (pair[40, 100, 0], pair[40, 260, 0]) == (74, 62)
