"""Tests for Phase 4 cut detection, coordinate inversion, tracking, and end-to-end planning."""

from __future__ import annotations

import socket
import subprocess
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

import facescope.pipeline as pipeline
from facescope import (
    YUNET_MODEL_FILENAME,
    AdaptiveCutDetector,
    AnalysisError,
    CropReason,
    FaceObservation,
    GridSpec,
    InspectedSource,
    InspectionError,
    InvalidCandidateError,
    MotionProfile,
    PlanningPolicy,
    PlanValidationError,
    RawDetection,
    ShotPlan,
    SolverError,
    SourceGeometry,
    TrackingConfig,
    invert_canvas_box,
    make_analysis_transform,
    plan_video,
    prepare_canvas,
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


class _MarkerFaceDetector:
    """Deterministic test detector that locates a bright white rectangle on the analysis canvas."""

    def __init__(self, input_size: tuple[int, int], *, drop_frames: set[int] | None = None) -> None:
        self._input_size = input_size
        self._drop_frames = drop_frames or set()
        self._frame_idx = 0

    @property
    def input_size(self) -> tuple[int, int]:
        return self._input_size

    def detect(self, canvas_bgr: NDArray[np.uint8]) -> Sequence[RawDetection]:
        idx = self._frame_idx
        self._frame_idx += 1
        if idx in self._drop_frames:
            return []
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


class _EmptyDetector:
    def __init__(self, input_size: tuple[int, int]) -> None:
        self._input_size = input_size

    @property
    def input_size(self) -> tuple[int, int]:
        return self._input_size

    def detect(self, canvas_bgr: NDArray[np.uint8]) -> Sequence[RawDetection]:
        return []


_TRIAL_PROFILE = MotionProfile(
    "stand-up-trial-v1",
    Fraction(1),
    Fraction(5),
    Fraction(1, 100),
    Fraction(1, 1000),
    Fraction(1, 10000),
)


@pytest.fixture
def stand_up(tmp_path: Path) -> tuple[Path, list[FaceObservation]]:
    path = tmp_path / "stand-up.mkv"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=s=160x160:r=10",
        "-frames:v",
        "35",
        "-c:v",
        "ffv1",
        str(path),
    )
    # The first track rises by 100 rows and holds. The second shot consists of a stationary face.
    observations = [
        FaceObservation(
            i, 0, Fraction(60), Fraction(y), Fraction(90), Fraction(y + 24), Fraction(1)
        )
        for i in range(35)
        if i not in (12, 13)
        for y in [112 - 5 * min(max(i - 4, 0), 20) if i < 30 else 80]
    ]
    return path, observations


def test_automatic_solver_stand_up_and_stationary_control(
    stand_up: tuple[Path, list[FaceObservation]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, observations = stand_up
    analysis_calls = 0

    def analyze(
        inspected: InspectedSource,
        **_kwargs: object,
    ) -> tuple[tuple[tuple[int, int], ...], list[FaceObservation]]:
        nonlocal analysis_calls
        analysis_calls += 1
        assert inspected.path == path
        return ((0, 30), (30, 35)), observations

    monkeypatch.setattr(pipeline, "analyze_video", analyze)
    static = plan_video(path).plan
    first = plan_video(path, policy=PlanningPolicy.AUTO, motion_profile=_TRIAL_PROFILE, strict=True)
    second = plan_video(
        path, policy=PlanningPolicy.AUTO, motion_profile=_TRIAL_PROFILE, strict=True
    )
    assert analysis_calls == 3  # One analysis for each invocation, not one per strategy or shot.
    assert first.plan == second.plan
    assert first.analysis_seconds >= 0 and first.planning_seconds > 0
    assert first.plan.profile_id == _TRIAL_PROFILE.profile_id
    moving, stationary = first.plan.shots
    assert moving.crop == static.shots[0].crop
    assert moving.reason == CropReason.MOTION_SELECTED
    assert len(moving.applied_tops) == 30
    assert len(set(moving.applied_tops)) > 1
    assert not moving.clipped_observations
    assert stationary == static.shots[1]
    print(
        f"stand-up: static top={moving.crop.top}, static clips="
        f"{len(static.shots[0].clipped_observations)}, moving tops={moving.applied_tops}"
    )


def test_auto_fallbacks_and_invalid_inputs(
    stand_up: tuple[Path, list[FaceObservation]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, observations = stand_up

    def analyze(
        *_args: object, **_kwargs: object
    ) -> tuple[tuple[tuple[int, int], ...], list[FaceObservation]]:
        return ((0, 30), (30, 35)), observations

    monkeypatch.setattr(pipeline, "analyze_video", analyze)
    candidate: tuple[int, ...] | None = None

    def solve(*_args: object) -> tuple[int, ...]:
        if candidate is None:
            raise SolverError("no optimizer available")
        return candidate

    monkeypatch.setattr(pipeline, "solve_shot_candidate", solve)
    static = plan_video(path).plan.shots[0]

    def automatic(*, strict: bool = False) -> ShotPlan:
        return plan_video(
            path, policy=PlanningPolicy.AUTO, motion_profile=_TRIAL_PROFILE, strict=strict
        ).plan.shots[0]

    fallback = automatic()
    assert fallback.reason == CropReason.SOLVER_FAILED
    assert (
        fallback.crop == static.crop
        and fallback.clipped_observations == static.clipped_observations
    )
    with pytest.raises(SolverError, match="no optimizer"):
        automatic(strict=True)

    candidate = (1,) * 30
    assert automatic().reason == CropReason.INVALID_CANDIDATE
    with pytest.raises(InvalidCandidateError, match="off-grid"):
        automatic(strict=True)

    candidate = (int(static.crop.top),) * 30
    assert automatic(strict=True).reason == CropReason.INSUFFICIENT_GAIN
    default_plan = plan_video(path, policy=PlanningPolicy.AUTO, strict=True).plan
    assert default_plan.profile_id == "grid-7s-v1"
    for strict in (False, True):
        with pytest.raises(PlanValidationError, match="MotionProfile"):
            plan_video(
                path,
                policy=PlanningPolicy.AUTO,
                motion_profile=cast(MotionProfile, "bad"),
                strict=strict,
            )
        with pytest.raises(PlanValidationError, match="policy"):
            plan_video(path, policy=cast(PlanningPolicy, "auto"), strict=strict)
        with pytest.raises(InspectionError):
            plan_video(
                path.with_name("missing.mkv"),
                policy=PlanningPolicy.AUTO,
                motion_profile=_TRIAL_PROFILE,
                strict=strict,
            )

    observations[0] = FaceObservation(
        100, 0, Fraction(0), Fraction(0), Fraction(4), Fraction(4), Fraction(1)
    )
    for strict in (False, True):
        with pytest.raises(PlanValidationError):
            automatic(strict=strict)


def test_analysis_coordinate_inversion_handles_anamorphic_resize_and_letterbox() -> None:
    # Anamorphic 320x480 with SAR 2/1 => exact display 640x480
    geom = SourceGeometry(320, 480, Fraction(2, 1), 4, GridSpec(2, 2))
    # Letterboxed square canvas 320x320 => scale 1/2 => resized 320x240, pad_x=0, pad_y=40
    transform = make_analysis_transform(geom, canvas_size=(320, 320))
    assert (transform.resized_width, transform.resized_height) == (320, 240)
    assert (transform.pad_x, transform.pad_y) == (0, 40)

    # Create a synthetic stored BGR frame with a bright box at stored x=[50,150), y=[60,160)
    # In display space that corresponds to x=[100,300), y=[60,160).
    stored = np.zeros((480, 320, 3), dtype=np.uint8)
    stored[60:160, 50:150] = 255
    canvas = prepare_canvas(stored, transform)
    assert canvas.shape == (320, 320, 3)

    det = _MarkerFaceDetector((320, 320)).detect(canvas)[0]
    inverted = invert_canvas_box(det, transform)
    assert inverted is not None
    d_left, d_top, d_right, d_bottom, conf = inverted
    assert abs(float(d_left) - 100.0) <= 2.0
    assert abs(float(d_top) - 60.0) <= 2.0
    assert abs(float(d_right) - 300.0) <= 2.0
    assert abs(float(d_bottom) - 160.0) <= 2.0
    assert conf == Fraction(19, 20)


def test_repeated_offline_cut_planning_and_missing_observations(tmp_path: Path) -> None:
    # Build a 20-frame 320x240 CFR MKV with a sharp cut at frame 10:
    # Shot 0 [0,10): dark blue background with white square near top [12..52)
    # Shot 1 [10,20): bright orange background with white square near bottom [180..220)
    shot0 = tmp_path / "shot0.mkv"
    shot1 = tmp_path / "shot1.mkv"
    combined = tmp_path / "cut_fixture.mkv"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=0x102050:s=320x240:r=24",
        "-frames:v",
        "10",
        "-vf",
        "drawbox=x=100:y=12:w=60:h=40:color=white:t=fill,format=yuv420p",
        "-c:v",
        "ffv1",
        str(shot0),
    )
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=0xd07010:s=320x240:r=24",
        "-frames:v",
        "10",
        "-vf",
        "drawbox=x=100:y=180:w=60:h=40:color=white:t=fill,format=yuv420p",
        "-c:v",
        "ffv1",
        str(shot1),
    )
    concat_file = tmp_path / "concat.txt"
    concat_file.write_text(f"file '{shot0}'\nfile '{shot1}'\n", encoding="utf-8")
    _run_ffmpeg("-f", "concat", "-safe", "0", "-i", str(concat_file), "-c", "copy", str(combined))

    cut_detector = AdaptiveCutDetector(min_scene_len=5)
    # Drop frames 3 and 4 inside shot 0 to verify missed frames do NOT split the shot
    # and track re-associates across the gap.
    run1 = plan_video(
        combined,
        face_detector=_MarkerFaceDetector((320, 240), drop_frames={3, 4}),
        cut_detector=cut_detector,
        tracking_config=TrackingConfig(max_gap=4),
    )
    run2 = plan_video(
        combined,
        face_detector=_MarkerFaceDetector((320, 240), drop_frames={3, 4}),
        cut_detector=cut_detector,
        tracking_config=TrackingConfig(max_gap=4),
    )

    assert run1.plan == run2.plan
    assert [(s.start_frame, s.end_frame_exclusive) for s in run1.plan.shots] == [(0, 10), (10, 20)]

    s0, s1 = run1.plan.shots
    assert s0.reason == CropReason.ALL_FACES_RETAINED
    assert s1.reason == CropReason.ALL_FACES_RETAINED
    # Shot 0 retains top box [12, 52), shot 1 shifts down to retain bottom box [180, 220)
    assert s0.crop.top <= Fraction(12, 1)
    assert s1.crop.bottom >= Fraction(220, 1)
    assert s0.crop != s1.crop

    # Missed frames 3 and 4 did not create a cut, and all observations in shot 0 share track_id 0
    assert {r.track_id for r in s0.protected_regions} == {0}
    assert {r.frame_index for r in s0.protected_regions} == {0, 1, 2, 5, 6, 7, 8, 9}
    assert {r.track_id for r in s1.protected_regions} == {0}


def test_empty_observations_yield_centered_shot_while_missing_model_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clip = tmp_path / "blank.mkv"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=320x240:r=24:d=0.25",
        "-vf",
        "format=yuv420p",
        "-c:v",
        "ffv1",
        str(clip),
    )

    empty_result = plan_video(clip, face_detector=_EmptyDetector((320, 240)))
    assert len(empty_result.plan.shots) == 1
    assert empty_result.plan.shots[0].reason == CropReason.CENTERED_NO_FACES
    assert empty_result.plan.shots[0].crop.top == Fraction(30, 1)

    with pytest.raises(AnalysisError, match="Missing local face model weights"):
        plan_video(clip, model_path=tmp_path / "does_not_exist.onnx")

    bad_weights = tmp_path / "corrupt.onnx"
    bad_weights.write_bytes(b"corrupt-weights")
    with pytest.raises(AnalysisError, match="SHA-256 mismatch"):
        plan_video(clip, model_path=bad_weights)

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_real_yunet_on_provisioned_face_sample_without_network_or_leakage(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    model_path = repo_root / "models" / YUNET_MODEL_FILENAME
    sample_path = repo_root / "clips" / "0009.mkv"
    if not model_path.is_file() or not sample_path.is_file():
        pytest.skip("Local YuNet model or clips/0009.mkv fixture not provisioned")

    def _forbid_network(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("Network access is forbidden during offline CPU planning")

    monkeypatch.setattr(socket, "create_connection", _forbid_network)
    before_log_level = cv2.utils.logging.getLogLevel()

    result = plan_video(sample_path, model_path=model_path)

    after_log_level = cv2.utils.logging.getLogLevel()
    assert after_log_level == before_log_level
    assert result.analysis_seconds >= 0.0
    assert any(
        shot.reason in {CropReason.ALL_FACES_RETAINED, CropReason.INFEASIBLE_BEST_RETENTION}
        and len(shot.protected_regions) > 0
        for shot in result.plan.shots
    )

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
