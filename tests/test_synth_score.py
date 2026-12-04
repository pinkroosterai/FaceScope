"""Truth scoring of crop paths and the six benchmark contenders, on tiny in-test fixtures."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from facescope import RawDetection
from tools.synth.contenders import CONFIG_CONTENDERS, Contender, PlanConfig, plan_config
from tools.synth.score import TRUTH_SCHEMA, TruthError, load_truth, score_tops

_FPS = 25


def _times(count: int) -> list[Fraction]:
    return [Fraction(i, _FPS) for i in range(count)]


def _subject(
    top: float, bottom: float, *, visible: float = 1.0, eyes: list[list[float]] | None = None
) -> dict[str, Any]:
    box = {"display": [0.0, top, 10.0, bottom], "stored": [0.0, top, 5.0, bottom]}
    subject: dict[str, Any] = {"face_visible": visible, "face_box": box, "head_box": box}
    if eyes is not None:
        subject["eyes_display"] = eyes
    return subject


def _truth(
    frames: list[dict[str, Any]],
    shot_starts: Sequence[int] = (0,),
    transitions: Sequence[tuple[int, int]] = (),
) -> dict[str, Any]:
    return {
        "schema": TRUTH_SCHEMA,
        "target": {"crop_height": 50},
        "raster": {"height": 100},
        "shots": [{"start_frame": s} for s in shot_starts],
        "transitions": [
            {"type": "dissolve", "start_frame": a, "end_frame_exclusive": b} for a, b in transitions
        ],
        "frames": frames,
    }


def _frame(rng: list[float] | None, *subjects: dict[str, Any]) -> dict[str, Any]:
    return {"acceptable_crop_top": rng, "subjects": list(subjects)}


def test_placement_and_retention_counts() -> None:
    truth = _truth(
        [
            _frame([10.0, 20.0], _subject(20, 30)),
            _frame([10.0, 20.0], _subject(20, 30)),
            _frame(None),
        ],
        shot_starts=(0, 2),
    )
    m = score_tops(truth, [15, 25, 25], [], _times(3))
    assert (m.in_range, m.frames_with_range) == (1, 2)  # the null-range frame is not counted
    assert m.face_clipped == 1 and m.head_cut == 1
    assert m.head_retention_mean == pytest.approx(0.75)
    assert m.head_retention_worst == pytest.approx(0.5)
    assert m.frame_count == 3 and m.plan_shots == 1


def test_eye_out_counts_frames_with_an_eye_outside_the_crop() -> None:
    eyes_in, eyes_split = [[2.0, 30.0], [8.0, 30.0]], [[2.0, 30.0], [8.0, 70.0]]
    off_raster = [[2.0, -5.0], [8.0, 30.0]]  # an eye above the picture is not counted
    truth = _truth(
        [
            _frame(None, _subject(20, 40, eyes=eyes_in)),
            _frame(None, _subject(20, 40, eyes=eyes_split)),
            _frame(None, _subject(20, 40, eyes=off_raster)),
        ]
    )
    assert score_tops(truth, [10, 10, 10], [], _times(3)).eye_out == 1


def test_barely_visible_subjects_are_ignored() -> None:
    truth = _truth([_frame(None, _subject(0, 10, visible=0.4))])
    m = score_tops(truth, [50], [], _times(1))
    assert m.face_clipped == 0 and m.head_retention_mean == 1.0


def test_motion_is_measured_within_true_shots_only() -> None:
    frames = [_frame(None) for _ in range(8)]
    # shot 0: still, then one move of 10 rows; shot 1 starts 40 rows lower: not travel.
    tops = [0, 0, 10, 10, 50, 50, 50, 50]
    m = score_tops(_truth(frames, shot_starts=(0, 4)), tops, [4], _times(8))
    assert m.travel == 10 and m.movements == 1
    assert m.stationary_ratio == pytest.approx(5 / 6)
    assert m.peak_speed == pytest.approx(10 / 50 * _FPS)  # crop heights per second
    assert m.peak_acceleration is not None and m.peak_jerk is not None


def test_two_separate_moves_count_as_two_movements() -> None:
    frames = [_frame(None) for _ in range(6)]
    m = score_tops(_truth(frames), [0, 2, 2, 2, 4, 6], [], _times(6))
    assert m.movements == 2 and m.travel == 6


def test_single_frame_shots_have_no_motion_metrics() -> None:
    frames = [_frame(None) for _ in range(2)]
    m = score_tops(_truth(frames, shot_starts=(0, 1)), [0, 30], [1], _times(2))
    assert m.travel == 0 and m.movements == 0
    assert m.stationary_ratio is None and m.peak_speed is None and m.peak_jerk is None


def test_missed_and_spurious_cuts_with_tolerance() -> None:
    frames = [_frame(None) for _ in range(20)]
    truth = _truth(frames, shot_starts=(0, 10))
    assert score_tops(truth, [0] * 20, [12], _times(20)).missed_cuts == 0
    late = score_tops(truth, [0] * 20, [13], _times(20))
    assert (late.missed_cuts, late.spurious_cuts) == (1, 1)
    extra = score_tops(truth, [0] * 20, [10, 5], _times(20))
    assert (extra.missed_cuts, extra.spurious_cuts, extra.plan_shots) == (0, 1, 3)


def test_a_boundary_anywhere_in_a_dissolve_finds_it() -> None:
    frames = [_frame(None) for _ in range(30)]
    truth = _truth(frames, shot_starts=(0, 10), transitions=[(10, 16)])
    mid = score_tops(truth, [0] * 30, [14], _times(30))
    assert (mid.missed_cuts, mid.spurious_cuts) == (0, 0)
    after = score_tops(truth, [0] * 30, [18], _times(30))
    assert (after.missed_cuts, after.spurious_cuts) == (1, 1)


def test_crop_height_override_changes_retention() -> None:
    truth = _truth([_frame(None, _subject(20, 60))])
    assert score_tops(truth, [10], [], _times(1)).face_clipped == 0
    assert score_tops(truth, [10], [], _times(1), crop_height=40).face_clipped == 1


def test_frame_count_mismatch_is_refused() -> None:
    truth = _truth([_frame(None), _frame(None)])
    with pytest.raises(TruthError, match="2 truth frames"):
        score_tops(truth, [0], [], _times(1))
    with pytest.raises(TruthError):
        score_tops(truth, [0, 0], [], _times(3))


def test_unknown_truth_schema_is_refused(tmp_path: Path) -> None:
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps(_truth([])), encoding="utf-8")
    bad.write_text(json.dumps({**_truth([]), "schema": "facescope-synth-truth/2"}), "utf-8")
    assert load_truth(good)["schema"] == TRUTH_SCHEMA
    with pytest.raises(TruthError, match="truth schema"):
        load_truth(bad)


class _MarkerDetector:
    """Detects the single white box drawn into the test clip."""

    @property
    def input_size(self) -> tuple[int, int]:
        return (320, 240)

    def detect(self, canvas_bgr: NDArray[np.uint8]) -> Sequence[RawDetection]:
        rows, cols = np.nonzero(canvas_bgr.min(axis=2) > 220)
        if rows.size == 0:
            return []
        box = (float(cols.min()), float(rows.min()), float(cols.max() + 1), float(rows.max() + 1))
        return [RawDetection(left=box[0], top=box[1], right=box[2], bottom=box[3], confidence=0.95)]


@pytest.fixture(scope="module")
def marker_clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    source = tmp_path_factory.mktemp("clip") / "marker.mkv"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=0x102030:s=320x240:r=24",
            "-frames:v", "8",
            "-vf", "drawbox=x=120:y=10:w=50:h=48:color=white:t=fill,format=yuv420p",
            "-c:v", "ffv1", str(source),
        ],
        check=True,
        capture_output=True,
    )  # fmt: skip
    return source


@pytest.mark.parametrize("config", list(PlanConfig))
def test_each_planning_config_yields_its_contenders(marker_clip: Path, config: PlanConfig) -> None:
    planned = plan_config(marker_clip, config, face_detector=_MarkerDetector())
    assert tuple(p.contender for p in planned.paths) == CONFIG_CONTENDERS[config]
    assert len(planned.timestamps) == 8
    assert planned.source_seconds == pytest.approx(8 / 24, abs=0.002)  # ms timestamps
    assert planned.analysis_seconds >= 0 and planned.planning_seconds >= 0
    for path in planned.paths:
        assert len(path.tops) == 8 and path.crop_height == 180


def test_static_plan_gives_center_and_references(marker_clip: Path) -> None:
    planned = plan_config(marker_clip, PlanConfig.STATIC, face_detector=_MarkerDetector())
    by_name = {p.contender: p for p in planned.paths}
    assert set(by_name[Contender.CENTER].tops) == {30}  # (240 - 180) / 2
    assert by_name[Contender.STATIC].tops[0] <= 10  # keeps the marker at y 10..58
    assert len(set(by_name[Contender.STATIC].tops)) == 1
