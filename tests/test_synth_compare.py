"""Comparing two benchmark runs: flag rules, cost totals and refusals, on hand-made runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tools.evaluate.__main__ import main as evaluate_main
from tools.synth import compare
from tools.synth.__main__ import main
from tools.synth.bench import COMPLETE, INCOMPLETE, RUN_SCHEMA

_CONTENDERS = ["static", "auto"]


def _metrics(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "frame_count": 100,
        "frames_with_range": 100,
        "in_range": 90,
        "face_clipped": 2,
        "head_cut": 3,
        "eye_out": 1,
        "head_retention_mean": 0.98,
        "head_retention_worst": 0.8,
        "travel": 100,
        "stationary_ratio": 0.9,
        "movements": 2,
        "peak_speed": 1.0,
        "peak_acceleration": 10.0,
        "peak_jerk": 100.0,
        "plan_shots": 1,
        "missed_cuts": 0,
        "spurious_cuts": 0,
    }
    return {**base, **overrides}


def _cost(seconds: float = 0.2) -> dict[str, Any]:
    return {
        "analysis_per_source_second": seconds,
        "planning_per_source_second": 0.01,
        "peak_rss_kib": 100000,
    }


def _run(
    root: Path,
    name: str,
    *,
    results: dict[str, dict[str, dict[str, Any]]] | None = None,
    costs: dict[str, dict[str, dict[str, Any]]] | None = None,
    status: str = COMPLETE,
    checksum: str = "aaa",
    schema: str = "facescope-synth-truth/1",
    scenes: tuple[str, ...] = ("s1", "s2"),
) -> Path:
    run = root / name
    manifest = {
        "schema": RUN_SCHEMA,
        "status": status,
        "truth_schema": schema,
        "contenders": _CONTENDERS,
        "scenes": [{"id": s, "source_sha256": checksum, "truth_sha256": "t"} for s in scenes],
    }
    (run / "results").mkdir(parents=True)
    (run / "cost").mkdir()
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for scene in scenes:
        res = (results or {}).get(scene, {c: _metrics() for c in _CONTENDERS})
        cst = (costs or {}).get(scene, {c: _cost() for c in _CONTENDERS})
        (run / "results" / f"{scene}.json").write_text(json.dumps(res), encoding="utf-8")
        (run / "cost" / f"{scene}.json").write_text(json.dumps(cst), encoding="utf-8")
    return run


def _flags(changes: list[compare.Change]) -> set[tuple[str, str, str]]:
    return {(c.scene, c.contender, c.metric) for c in changes if c.regression}


def test_a_run_compared_with_itself_has_no_changes(tmp_path: Path) -> None:
    run = _run(tmp_path, "a")
    assert compare.compare_runs(run, run) == []


def test_a_deliberately_worsened_contender_is_flagged_per_rule(tmp_path: Path) -> None:
    before = _run(tmp_path, "before")
    worse = _metrics(
        in_range=89,  # exact: any worsening
        face_clipped=3,
        head_retention_worst=0.79,
        spurious_cuts=1,
        travel=105,  # +5%: shown, not flagged
        peak_jerk=120.0,  # +20%: flagged
        stationary_ratio=0.85,  # -5.6%: not flagged
        movements=3,  # +50%: flagged
    )
    after = _run(
        tmp_path,
        "after",
        results={"s1": {"static": _metrics(), "auto": worse}},
    )
    changes = compare.compare_runs(before, after)
    assert _flags(changes) == {
        ("s1", "auto", m)
        for m in (
            "in_range",
            "face_clipped",
            "head_retention_worst",
            "spurious_cuts",
            "peak_jerk",
            "movements",
        )
    }
    shown = {c.metric for c in changes if not c.regression}
    assert {"travel", "stationary_ratio"} <= shown


def test_improvements_are_never_flagged(tmp_path: Path) -> None:
    before = _run(tmp_path, "before")
    better = _metrics(in_range=100, face_clipped=0, travel=10, peak_jerk=1.0, eye_out=0)
    after = _run(tmp_path, "after", results={"s1": {"static": better, "auto": better}})
    changes = compare.compare_runs(before, after)
    assert changes and not _flags(changes)


def test_worsening_from_zero_is_flagged_and_absent_values_are_not(tmp_path: Path) -> None:
    still = _metrics(travel=0, movements=0, peak_jerk=None)
    moving = _metrics(travel=2, movements=1, peak_jerk=5.0)
    before = _run(tmp_path, "before", results={"s1": {"static": still, "auto": still}})
    after = _run(tmp_path, "after", results={"s1": {"static": moving, "auto": still}})
    assert _flags(compare.compare_runs(before, after)) == {
        ("s1", "static", "travel"),
        ("s1", "static", "movements"),
    }


def test_cost_is_flagged_on_the_mean_over_scenes_only(tmp_path: Path) -> None:
    before = _run(tmp_path, "before")
    noisy = {
        "s1": {c: _cost(0.3) for c in _CONTENDERS},
        "s2": {c: _cost(0.12) for c in _CONTENDERS},
    }
    after_noise = _run(tmp_path, "noise", costs=noisy)  # +50% and -40%: mean -10%
    assert not _flags(compare.compare_runs(before, after_noise))
    slow = {s: {c: _cost(0.25) for c in _CONTENDERS} for s in ("s1", "s2")}
    after_slow = _run(tmp_path, "slow", costs=slow)  # +25% everywhere
    assert _flags(compare.compare_runs(before, after_slow)) == {
        (compare.ALL_SCENES, c, "analysis_per_source_second") for c in _CONTENDERS
    }


@pytest.mark.parametrize(
    ("after_kwargs", "message"),
    [
        ({"status": INCOMPLETE}, "not complete"),
        ({"checksum": "bbb"}, "differ in checksum"),
        ({"schema": "facescope-synth-truth/2"}, "truth schema differs"),
        ({"scenes": ("s1",)}, "scene sets differ"),
    ],
)
def test_incomparable_runs_are_refused(
    tmp_path: Path, after_kwargs: dict[str, Any], message: str
) -> None:
    before = _run(tmp_path, "before")
    after = _run(tmp_path, "after", **after_kwargs)
    with pytest.raises(compare.CompareError, match=message):
        compare.compare_runs(before, after)


def test_a_folder_without_manifest_is_refused(tmp_path: Path) -> None:
    with pytest.raises(compare.CompareError, match="not a benchmark run"):
        compare.compare_runs(_run(tmp_path, "a"), tmp_path)


@pytest.mark.parametrize("canonical", [False, True])
def test_cli_exit_codes_and_report_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], canonical: bool
) -> None:
    def run(args: list[str]) -> int:
        return evaluate_main(["synth", *args]) if canonical else main(args)

    before = _run(tmp_path, "before")
    after = _run(
        tmp_path, "after", results={"s2": {"static": _metrics(head_cut=9), "auto": _metrics()}}
    )
    assert run(["compare", str(before), str(before)]) == 0
    out = tmp_path / "report.md"
    assert run(["compare", str(before), str(after), "--out", str(out)]) == 1
    assert "| s2 | static | head_cut | 3 | 9 |" in out.read_text("utf-8")
    assert run(["compare", str(before), str(tmp_path)]) == 2
    capsys.readouterr()
