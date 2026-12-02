"""Tests for Phase 4 cut detection, coordinate inversion, tracking, and end-to-end planning."""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Callable, Generator, Iterable, Sequence
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import BinaryIO, cast

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

import facescope.analysis as analysis
import facescope.pipeline as pipeline
from facescope import (
    AdaptiveCutDetector,
    AnalysisError,
    CancelledError,
    CompositionReason,
    CropPlan,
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
    RefinementReason,
    ShotPlan,
    SolverError,
    SourceGeometry,
    TrackingConfig,
    YuNetFaceDetector,
    analyze_video,
    dump_plan_json,
    inspect_mkv_source,
    invert_canvas_box,
    load_plan_json,
    make_analysis_transform,
    plan_video,
    prepare_canvas,
)


def _mock_shot_analysis(
    monkeypatch: pytest.MonkeyPatch,
    analyze: Callable[..., tuple[tuple[tuple[int, int], ...], list[FaceObservation]]],
) -> None:
    def shots(*args: object, **kwargs: object) -> Generator[tuple[int, int, list[FaceObservation]]]:
        ranges, observations = analyze(*args, **kwargs)
        if any(not 0 <= obs.frame_index < ranges[-1][1] for obs in observations):
            raise PlanValidationError("Observation is outside the frame inventory")
        for start, end in ranges:
            yield start, end, [obs for obs in observations if start <= obs.frame_index < end]

    monkeypatch.setattr(pipeline, "_iter_analyzed_shots", shots)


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

    _mock_shot_analysis(monkeypatch, analyze)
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


@pytest.mark.parametrize("policy", list(PlanningPolicy))
def test_composition_runs_after_policy_selection(
    stand_up: tuple[Path, list[FaceObservation]],
    monkeypatch: pytest.MonkeyPatch,
    policy: PlanningPolicy,
) -> None:
    path, observations = stand_up
    calls = 0

    def analyze(
        *_args: object, **_kwargs: object
    ) -> tuple[tuple[tuple[int, int], ...], list[FaceObservation]]:
        nonlocal calls
        calls += 1
        return ((0, 30), (30, 35)), [
            replace(obs, eyes=((Fraction(66), Fraction(88)), (Fraction(84), Fraction(88))))
            if obs.frame_index >= 30
            else obs
            for obs in observations
        ]

    _mock_shot_analysis(monkeypatch, analyze)
    profile = _TRIAL_PROFILE if policy == PlanningPolicy.AUTO else None
    baseline = plan_video(path, policy=policy, motion_profile=profile).plan
    assert (
        baseline == plan_video(path, policy=policy, motion_profile=profile, composition=False).plan
    )
    selected = plan_video(path, policy=policy, motion_profile=profile, composition=True).plan
    assert (
        selected == plan_video(path, policy=policy, motion_profile=profile, composition=True).plan
    )
    assert calls == 4
    loaded = load_plan_json(dump_plan_json(selected))
    assert loaded == selected
    assert loaded.shots[0].reason == baseline.shots[0].reason
    assert loaded.shots[0].composition_reason == (
        CompositionReason.MOVING_UNCHANGED
        if policy == PlanningPolicy.AUTO
        else CompositionReason.NO_USABLE_EYES
    )
    assert all(loaded.crop_at_frame(i) == baseline.crop_at_frame(i) for i in range(30))
    assert loaded.shots[1].crop == baseline.shots[1].crop
    assert loaded.shots[1].composition_reason == CompositionReason.ADJUSTED
    assert {loaded.crop_at_frame(i).top for i in range(30, 35)} == {38}


@pytest.mark.parametrize("composition", [False, True])
def test_refinement_changes_only_moving_rows(
    stand_up: tuple[Path, list[FaceObservation]],
    monkeypatch: pytest.MonkeyPatch,
    composition: bool,
) -> None:
    path, observations = stand_up
    calls = 0

    def analyze(
        *_args: object, **_kwargs: object
    ) -> tuple[tuple[tuple[int, int], ...], list[FaceObservation]]:
        nonlocal calls
        calls += 1
        return ((0, 30), (30, 35)), [
            replace(obs, eyes=((Fraction(66), obs.top + 8), (Fraction(84), obs.top + 8)))
            for obs in observations
        ]

    _mock_shot_analysis(monkeypatch, analyze)

    def plan(*, refine: bool = True, strict: bool = True) -> CropPlan:
        return plan_video(
            path,
            policy=PlanningPolicy.AUTO,
            motion_profile=_TRIAL_PROFILE,
            composition=composition,
            refine_motion=refine,
            strict=strict,
        ).plan

    original = plan(refine=False)
    refined = plan()
    assert calls == 2
    assert refined.shots[1] == original.shots[1]
    assert refined.shots[0].refinement_reason == RefinementReason.ADJUSTED
    assert refined.shots[0].original_motion_tops == original.shots[0].applied_tops
    assert refined.shots[0].applied_tops != original.shots[0].applied_tops
    assert refined.shots[0].crop == original.shots[0].crop
    assert load_plan_json(dump_plan_json(refined)) == refined

    def budgeted(*_args: object) -> None:
        return None

    def off_grid(*_args: object) -> tuple[int, ...]:
        return (1,) * 30

    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "solve_refined_candidate", budgeted)
        budget = plan()
        assert budget.shots[0].refinement_reason == RefinementReason.BUDGET_EXHAUSTED
        assert budget.shots[0].applied_tops == original.shots[0].applied_tops
        assert load_plan_json(dump_plan_json(budget)) == budget
    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "solve_refined_candidate", off_grid)
        with pytest.raises(InvalidCandidateError, match="off-grid"):
            plan()
        invalid = plan(strict=False)
        assert invalid.shots[0].refinement_reason == RefinementReason.INVALID_CANDIDATE
        assert invalid.shots[0].applied_tops == original.shots[0].applied_tops

    def broken(*_args: object) -> tuple[int, ...]:
        raise SolverError("refinement test error")

    monkeypatch.setattr(pipeline, "solve_refined_candidate", broken)
    with pytest.raises(SolverError, match="refinement test error"):
        plan()
    fallback = plan(strict=False)
    assert fallback.shots[0].refinement_reason == RefinementReason.SOLVER_FAILED
    assert fallback.shots[0].applied_tops == original.shots[0].applied_tops
    with pytest.raises(PlanValidationError, match="requires AUTO"):
        plan_video(path, refine_motion=True)
    with pytest.raises(InspectionError):
        plan_video(path.with_name("missing.mkv"), policy=PlanningPolicy.AUTO, refine_motion=True)

    def analyze_without_eyes(
        *_args: object, **_kwargs: object
    ) -> tuple[tuple[tuple[int, int], ...], list[FaceObservation]]:
        return ((0, 30), (30, 35)), observations

    _mock_shot_analysis(monkeypatch, analyze_without_eyes)
    assert plan().shots[0].refinement_reason == RefinementReason.NO_USABLE_EYES


def test_auto_fallbacks_and_invalid_inputs(
    stand_up: tuple[Path, list[FaceObservation]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, observations = stand_up

    def analyze(
        *_args: object, **_kwargs: object
    ) -> tuple[tuple[tuple[int, int], ...], list[FaceObservation]]:
        return ((0, 30), (30, 35)), observations

    _mock_shot_analysis(monkeypatch, analyze)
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


def test_long_shot_keeps_late_evidence_and_real_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "long-shot.mkv"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=white:size=64x64:rate=24",
        "-frames:v",
        "12",
        "-vf",
        "setsar=1",
        "-c:v",
        "ffv1",
        str(source),
    )

    class LateCut:
        def detect_cuts(
            self, frames_bgr: Iterable[NDArray[np.uint8]], *, frame_rate: Fraction, frame_count: int
        ) -> tuple[tuple[int, int], ...]:
            assert frame_count == 12
            assert next(iter(frames_bgr)).shape == (64, 64, 3)
            return ((0, 10), (10, 12))

    monkeypatch.setattr(pipeline, "_SHOT_ANALYSIS_WINDOW", 4)
    result = plan_video(
        source,
        face_detector=_MarkerFaceDetector((64, 64), drop_frames=set(range(8))),
        cut_detector=LateCut(),
        policy=PlanningPolicy.AUTO,
        strict=True,
    )
    first, second = result.plan.shots
    assert [(s.start_frame, s.end_frame_exclusive) for s in result.plan.shots] == [
        (0, 10),
        (10, 12),
    ]
    assert first.reason == CropReason.ANALYSIS_WINDOW_EXCEEDED
    assert first.applied_tops == ()
    assert {region.frame_index for region in first.protected_regions} == {8}
    assert [region.frame_index for region in second.protected_regions] == [10, 11]


def test_cancellation_closes_detection_spill(
    stand_up: tuple[Path, list[FaceObservation]], monkeypatch: pytest.MonkeyPatch
) -> None:
    real = tempfile.TemporaryFile
    files: list[BinaryIO] = []

    def temporary_file() -> BinaryIO:
        file = real()
        files.append(file)
        return file

    def cancelled() -> bool:
        return any(not file.closed and file.tell() > 0 for file in files)

    monkeypatch.setattr(analysis.tempfile, "TemporaryFile", temporary_file)
    with pytest.raises(CancelledError):
        plan_video(
            stand_up[0],
            face_detector=_EmptyDetector((64, 64)),
            cancel=cancelled,
        )
    assert files and all(file.closed for file in files)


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


@pytest.mark.parametrize(("sar", "scale", "padding"), [(1, 1, 0), (2, 2, 40)])
def test_eye_evidence_stays_with_its_detection_across_gap_and_cut(
    tmp_path: Path, sar: int, scale: int, padding: int
) -> None:
    clip = tmp_path / "eyes.mkv"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=s=160x160:r=10",
        "-vf",
        f"setsar={sar}",
        "-frames:v",
        "5",
        "-c:v",
        "ffv1",
        str(clip),
    )
    first = RawDetection(
        10, padding + 10, 40, padding + 30, 0.9, ((16, padding + 14), (26, padding + 17))
    )
    second = RawDetection(
        70, padding + 20, 100, padding + 40, 0.8, ((76, padding + 23), (86, padding + 25))
    )
    missing = replace(first, eyes=None)
    malformed = replace(
        second, eyes=cast("tuple[tuple[float, float], tuple[float, float]]", ((1,), (2, 3)))
    )
    sequence = [[first, second], [], [malformed, first], [second, missing], [first, second]]

    class Detector:
        input_size = (160, 160)
        calls = 0

        def __init__(self, *, strip_eyes: bool) -> None:
            self.strip_eyes = strip_eyes

        def detect(self, canvas_bgr: NDArray[np.uint8]) -> Sequence[RawDetection]:
            assert canvas_bgr.shape == (160, 160, 3)
            items = sequence[self.calls]
            self.calls += 1
            return [replace(item, eyes=None) for item in items] if self.strip_eyes else items

    class Cuts:
        def detect_cuts(
            self, frames_bgr: Iterable[NDArray[np.uint8]], *, frame_rate: Fraction, frame_count: int
        ) -> tuple[tuple[int, int], ...]:
            # A caller-supplied cutter may use known boundaries and consume only a prefix.
            assert next(iter(frames_bgr)).shape == (160, 160, 3)
            assert frame_count == 5 and frame_rate == 10
            return ((0, 3), (3, 5))

    with_eyes, without_eyes = Detector(strip_eyes=False), Detector(strip_eyes=True)
    inspected = inspect_mkv_source(clip)
    ranges, observations = analyze_video(inspected, face_detector=with_eyes, cut_detector=Cuts())
    control_ranges, control = analyze_video(
        inspected, face_detector=without_eyes, cut_detector=Cuts()
    )
    assert with_eyes.calls == without_eyes.calls == 5
    assert ranges == control_ranges == ((0, 3), (3, 5))
    assert [replace(observation, eyes=None) for observation in observations] == control
    a = ((16 * scale, 14 * scale), (26 * scale, 17 * scale))
    b = ((76 * scale, 23 * scale), (86 * scale, 25 * scale))
    assert [(o.frame_index, o.track_id, o.eyes) for o in observations] == [
        (0, 0, a),
        (0, 1, b),
        (2, 0, a),
        (2, 1, None),
        (3, 0, b),
        (3, 1, None),
        (4, 0, b),
        (4, 1, a),
    ]


@pytest.mark.parametrize(
    "eyes",
    [
        ((0, 4), (30, 30)),  # Padding.
        ((-1, 30), (30, 30)),  # Out of frame.
        ((10, float("nan")), (30, 30)),
        ((float("inf"), 30), (30, 30)),
        ((10, 30), (10, 30)),  # Coincident.
        ((10, 57), (30, 30)),  # Implausibly low.
        ((55, 30), (30, 30)),  # Outside box.
    ],
)
def test_unusable_eye_pair_keeps_box(
    tmp_path: Path, eyes: tuple[tuple[float, float], tuple[float, float]]
) -> None:
    clip = tmp_path / "one-frame.mkv"
    _run_ffmpeg(
        "-f", "lavfi", "-i", "color=s=80x40:r=10", "-frames:v", "1", "-c:v", "ffv1", str(clip)
    )

    class Detector:
        input_size = (80, 80)

        def detect(self, canvas_bgr: NDArray[np.uint8]) -> list[RawDetection]:
            assert canvas_bgr.shape == (80, 80, 3)
            return [RawDetection(4, 20, 50, 60, 0.9, eyes)]

    _, observations = analyze_video(inspect_mkv_source(clip), face_detector=Detector())
    assert observations == [
        FaceObservation(0, 0, Fraction(4), Fraction(0), Fraction(50), Fraction(40), Fraction(9, 10))
    ]

    transform = make_analysis_transform(inspect_mkv_source(clip).source_geometry)
    with pytest.raises(ValueError, match="NaN"):
        invert_canvas_box(RawDetection(float("nan"), 20, 50, 60, 0.9, eyes), transform)


def test_yunet_reads_eyes_and_box_from_same_inference_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "stub.onnx"
    model.touch()

    class Backend:
        calls = 0

        def detect(self, canvas_bgr: NDArray[np.uint8]) -> tuple[int, NDArray[np.float64]]:
            assert canvas_bgr.shape == (32, 32, 3)
            self.calls += 1
            return 1, np.array([[1, 2, 30, 27, 8, 9, 19, 11, 12, 14, 8, 21, 18, 22, 0.9]])

    backend = Backend()

    def create(*_args: object) -> Backend:
        return backend

    monkeypatch.setattr(cv2.FaceDetectorYN, "create", create)
    detector = YuNetFaceDetector(model, (32, 32), expected_sha256=None)
    assert detector.detect(np.zeros((32, 32, 3), dtype=np.uint8)) == [
        RawDetection(1, 2, 31, 29, 0.9, ((8, 9), (19, 11)))
    ]
    assert backend.calls == 1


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
