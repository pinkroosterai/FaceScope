from __future__ import annotations

import csv
import json
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest
from numpy import array_equal, frombuffer, uint8
from numpy.typing import NDArray

from facescope import CropPlan, FaceObservation, GridSpec, PlanningPolicy, plan_static_shots
from facescope.inspection import inspect_mkv_source
from facescope.pipeline import PlanningResult
from facescope.plan import CropReason, ShotStrategy, dump_plan_json
from tools.evaluate import audit, export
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
            "testsrc2=s=128x160:r=24000/1001",
            "-vf",
            "setsar=5/4,settb=1/1000,setpts=PTS+1000",
            "-enc_time_base",
            "1:1000",
            "-fps_mode",
            "passthrough",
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
    assert mixed.start_pts == 1 and mixed.next_pts == Fraction(5, 4)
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


def _rgb_frames(path: Path, width: int, height: int) -> NDArray[uint8]:
    result = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-threads",
            "1",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "bgr24",
            "-f",
            "rawvideo",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    return frombuffer(result.stdout, dtype=uint8).reshape(-1, height, width, 3)


def _probe_pts(path: Path) -> list[Fraction]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=pts_time",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return [Fraction(line) for line in result.stdout.splitlines()]


def test_exact_exports(
    audit_fixture: tuple[Path, PlanningResult], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, result = audit_fixture
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    path = tmp_path / "saved-plan.json"
    path.write_text(dump_plan_json(result.plan), encoding="utf-8")
    args = ["audit", str(source), "--plan", str(path)]
    out = tmp_path / "work" / "all"
    assert main([*args, "--out", str(out), "--extract-shots", "--preview-limit", "2"]) == 0
    rows = _rows(out / "shots.csv")
    assert len(list((out / "source-shots").glob("*.nut"))) == 4
    assert {row["shot"] for row in rows if row["review_clip"]} == {"1", "2"}
    original = _rgb_frames(source, 128, 160)
    pts = _probe_pts(source)
    assert pts[:4] == [Fraction(t, 1000) for t in (1000, 1042, 1083, 1125)]
    for i, (start, end) in enumerate(((0, 6), (6, 9), (9, 10), (10, 12))):
        clip = out / rows[i]["source_clip"]
        assert array_equal(_rgb_frames(clip, 128, 160), original[start:end])
        assert _probe_pts(clip) == [t - pts[start] for t in pts[start:end]]
    review = out / rows[0]["review_clip"]
    panel = _rgb_frames(review, 256, 90)
    assert array_equal(panel[:, :, :128], original[:6, 34:124])
    assert array_equal(panel[:2, :, 128:], original[:2, :90])
    assert array_equal(panel[2:, :, 128:], original[2:6, 70:160])
    assert _probe_pts(review) == [t - pts[0] for t in pts[:6]]

    review_only = tmp_path / "work" / "one"
    assert main([*args, "--out", str(review_only), "--preview-limit", "1"]) == 0
    assert not (review_only / "source-shots").exists()
    assert [p.name for p in (review_only / "review").glob("*.nut")] == ["shot-000002.nut"]


def test_incomplete_video_export_is_reported(
    audit_fixture: tuple[Path, PlanningResult], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, result = audit_fixture
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    path = tmp_path / "saved-plan.json"
    path.write_text(dump_plan_json(result.plan), encoding="utf-8")
    out = tmp_path / "work" / "failed"

    def freeze(*_args: object) -> str:
        return "0"

    monkeypatch.setattr(export, "_row_expression", freeze)
    assert (
        main(
            [
                "audit",
                str(source),
                "--plan",
                str(path),
                "--out",
                str(out),
                "--extract-shots",
                "--preview-limit",
                "2",
            ]
        )
        == 1
    )
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["status"] == "incomplete"
    assert manifest["export_error"] == (
        "Panel pixels disagree with crop plan: shot-000001.nut, frame 2"
    )
    assert "**Incomplete.**" in (out / "report.md").read_text()
    rows = _rows(out / "shots.csv")
    assert all(row["source_clip"] for row in rows)
    assert [row["shot"] for row in rows if row["review_clip"]] == ["2"]
