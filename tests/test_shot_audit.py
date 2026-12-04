from __future__ import annotations

import csv
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from facescope import CropPlan, FaceObservation, GridSpec, PlanningPolicy, plan_static_shots
from facescope.inspection import inspect_mkv_source
from facescope.pipeline import PlanningResult
from facescope.plan import CropReason, ShotStrategy
from tools.evaluate import audit
from tools.evaluate.__main__ import main
from tools.evaluate.report import sum_counts
from tools.evaluate.scoring import ranked, score_shots


def _face(frame: int, y: int) -> FaceObservation:
    return FaceObservation(
        frame, 0, Fraction(135), Fraction(y), Fraction(155), Fraction(y + 20), Fraction(1)
    )


@pytest.fixture
def audit_fixture(tmp_path: Path) -> tuple[Path, PlanningResult]:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and FFprobe are required")
    source = tmp_path / "sample.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=128x160:r=25",
            "-vf",
            "setsar=5/4,setpts=PTS+1/TB",
            "-frames:v",
            "12",
            "-c:v",
            "ffv1",
            str(source),
        ],
        check=True,
    )
    inspected = inspect_mkv_source(source)
    static = plan_static_shots(
        source=inspected.source_identity,
        stream=inspected.stream_identity,
        source_geometry=inspected.source_geometry,
        target_dar=Fraction(16, 9),
        output_grid=GridSpec(2, 2),
        shot_ranges=[(0, 6), (6, 9), (9, 10), (10, 12)],
        observations=[_face(0, 32), _face(1, 96), _face(2, 76), _face(6, 140), _face(9, 140)],
    ).with_center_crop_override([1, 2])
    first = replace(
        static.shots[0],
        strategy=ShotStrategy.DYNAMIC,
        reason=CropReason.MOTION_SELECTED,
        applied_tops=(0, 0, 70, 70, 70, 70),
    )
    plan: CropPlan = replace(
        static, policy=PlanningPolicy.AUTO, profile_id="fixture", shots=(first, *static.shots[1:])
    )
    return source, PlanningResult(plan, inspected, 0, 0)


def test_known_paired_counts(audit_fixture: tuple[Path, PlanningResult]) -> None:
    _, result = audit_fixture
    scores = score_shots(result.plan, result.inspected.frame_pts_times, analysis_window=4)
    mixed, residual, tied, empty = scores
    # Display width is 160 (128 * 5/4), so crop height is 90 and aligned center starts at y=34.
    # y=[32,52) loses 2/20 at center and none at top 0. y=[96,116) does the opposite.
    # y=[76,96) is inside both center and the moving crop at top 70.
    c = mixed.counts
    assert (c.observations, c.center_clipped, c.selected_clipped, c.rescued, c.worsened) == (
        3,
        1,
        1,
        1,
        1,
    )
    assert (c.center_loss, c.selected_loss) == (Fraction(1, 10), 1)
    assert c.percent(c.center_clipped) == Fraction(100, 3)
    assert mixed.sampling == "summarized" and mixed.evidence_frames == 3
    assert residual.support == "low support" and residual.sampling == "not summarized"
    assert residual.counts.selected_material == 1 and residual.counts.worsened == 0
    assert empty.counts.percent(0) is None and empty.next_pts is None
    assert mixed.start_pts == 1 and mixed.next_pts == Fraction(31, 25)
    assert [s.number for s in ranked(scores, "center_material")] == [2, 3, 1]
    assert [s.number for s in ranked(scores, "rescued")] == [1]
    assert [s.number for s in ranked(scores, "worsened")] == [1]
    assert [s.number for s in ranked(scores, "selected_material")] == [2, 3, 1]
    assert tied.counts == residual.counts
    total = sum_counts(scores)
    assert total.percent(total.selected_clipped) == 60


def _rows(path: Path) -> Sequence[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_audit_and_saved_plan_reuse(
    audit_fixture: tuple[Path, PlanningResult],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, result = audit_fixture
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    calls: list[object] = []

    def plan_once(*args: object, **kwargs: object) -> PlanningResult:
        calls.append((args, kwargs))
        return result

    monkeypatch.setattr(audit, "plan_video", plan_once)
    fresh, saved = (tmp_path / "work" / run for run in ("fresh", "saved"))
    base = ["audit", str(source), "--out"]
    assert (
        main(
            [
                *base,
                str(fresh),
                "--model",
                "pinned.onnx",
                "--policy",
                "auto",
                "--target-dar",
                "16/9",
            ]
        )
        == 0
    )
    assert main([*base, str(saved), "--plan", str(fresh / "plan.json")]) == 0
    assert len(calls) == 1
    assert (fresh / "plan.json").read_bytes() == (saved / "plan.json").read_bytes()
    first_rows, second_rows = _rows(fresh / "shots.csv"), _rows(saved / "shots.csv")
    assert len(first_rows) == len(second_rows) == 4
    for a, b in zip(first_rows, second_rows, strict=True):
        assert a.pop("sampling") == "not summarized"
        assert b.pop("sampling") == "unknown"
        assert a == b
    assert first_rows[0]["selected_minus_center_pp"] == "0.000000"
    assert first_rows[-1]["selected_clipped_pct"] == ""
    assert "3/5 (60.00%)" in (saved / "report.md").read_text()
    foreign = tmp_path / "foreign.mkv"
    foreign.write_bytes(source.read_bytes() + b"\x00")
    mismatch = tmp_path / "work" / "mismatch"
    assert (
        main(["audit", str(foreign), "--out", str(mismatch), "--plan", str(fresh / "plan.json")])
        == 1
    )
    assert not mismatch.exists()
