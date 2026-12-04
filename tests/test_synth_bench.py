"""Benchmark run records: preflight refusals, missing scenes, failures and the summary."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from tools.synth import bench
from tools.synth.contenders import CONFIG_CONTENDERS, Contender, PlanConfig
from tools.synth.scene import Scene
from tools.synth.score import TRUTH_SCHEMA, score_tops


def _truth(*, preview: bool = False, schema: str = TRUTH_SCHEMA) -> dict[str, Any]:
    return {
        "schema": schema,
        "preview": preview,
        "target": {"crop_height": 50},
        "raster": {"height": 100},
        "shots": [{"start_frame": 0}],
        "transitions": [],
        "frames": [{"acceptable_crop_top": [0.0, 50.0], "subjects": []} for _ in range(3)],
    }


def _clip(root: Path, scene_id: str, **truth: Any) -> None:
    clip = root / scene_id
    clip.mkdir(parents=True)
    (clip / "source.mkv").write_bytes(b"not a real video")
    (clip / "truth.json").write_text(json.dumps(_truth(**truth)), encoding="utf-8")


def _scene(scene_id: str) -> Scene:
    return Scene(scene_id, scene_id, "test", ())


@pytest.fixture
def model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "model.onnx"
    path.write_bytes(b"pinned model")
    monkeypatch.setattr(bench, "YUNET_MODEL_SHA256", hashlib.sha256(b"pinned model").hexdigest())
    return path


def _fake_task(fail: set[tuple[str, PlanConfig]]) -> Any:
    metrics = asdict(score_tops(_truth(), [10, 10, 10], [], [Fraction(i, 25) for i in range(3)]))
    cost = {
        "analysis_per_source_second": 0.2,
        "planning_per_source_second": 0.01,
        "peak_rss_kib": 1,
    }

    def run(clip: Path, config: PlanConfig, model: Path) -> dict[str, Any]:
        del model
        if (clip.name, config) in fail:
            return {"error": "ValueError: boom"}
        return {
            "metrics": {str(c): metrics for c in CONFIG_CONTENDERS[config]},
            "cost": cost,
        }

    return run


def _quiet(line: str) -> None:
    del line


def _no_tool(name: str) -> None:
    del name


def _set(root: Path) -> bench.SceneSet:
    return bench.SceneSet("test", lambda: (), root)


def test_complete_run_writes_manifest_results_cost_and_summary(
    tmp_path: Path, model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clips = tmp_path / "clips"
    _clip(clips, "a")
    _clip(clips, "b")
    monkeypatch.setattr(bench, "_run_task", _fake_task(set()))
    run = tmp_path / "run"
    status = bench.run_benchmark(_set(clips), [_scene("a"), _scene("b")], run, model, echo=_quiet)
    assert status == bench.COMPLETE
    manifest = json.loads((run / "manifest.json").read_text("utf-8"))
    assert manifest["schema"] == bench.RUN_SCHEMA and manifest["status"] == bench.COMPLETE
    assert [s["id"] for s in manifest["scenes"]] == ["a", "b"]
    assert manifest["model"]["sha256"] == bench.YUNET_MODEL_SHA256
    default = [str(c) for c in Contender if c != Contender.STATIC_HEADROOM]
    assert manifest["contenders"] == default
    results = json.loads((run / "results" / "a.json").read_text("utf-8"))
    assert set(results) == set(default)
    assert "peak_rss_kib" not in json.dumps(results)  # cost stays out of results
    assert (run / "cost" / "a.json").is_file()
    summary = (run / "summary.md").read_text("utf-8")
    assert "| center | 6/6 |" in summary and "Status **complete**" in summary


def test_headroom_pair_does_not_run_motion_or_references(
    tmp_path: Path, model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clips = tmp_path / "clips"
    _clip(clips, "a")
    monkeypatch.setattr(bench, "_run_task", _fake_task(set()))
    run = tmp_path / "pair"
    assert (
        bench.run_benchmark(_set(clips), [_scene("a")], run, model, headroom_pair=True, echo=_quiet)
        == bench.COMPLETE
    )
    manifest = json.loads((run / "manifest.json").read_text("utf-8"))
    assert manifest["contenders"] == ["static+composition", "static+headroom"]
    assert manifest["configs"]["static+headroom"]["static_headroom"] is True


def test_two_runs_give_identical_result_files(
    tmp_path: Path, model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clips = tmp_path / "clips"
    _clip(clips, "a")
    monkeypatch.setattr(bench, "_run_task", _fake_task(set()))
    for name in ("one", "two"):
        bench.run_benchmark(_set(clips), [_scene("a")], tmp_path / name, model, echo=_quiet)
    first = (tmp_path / "one" / "results" / "a.json").read_bytes()
    assert first == (tmp_path / "two" / "results" / "a.json").read_bytes()


def test_missing_scene_and_failed_task_make_the_run_incomplete(
    tmp_path: Path, model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clips = tmp_path / "clips"
    _clip(clips, "a")
    monkeypatch.setattr(bench, "_run_task", _fake_task({("a", PlanConfig.AUTO)}))
    lines: list[str] = []
    run = tmp_path / "run"
    scenes = [_scene("a"), _scene("gone")]
    status = bench.run_benchmark(_set(clips), scenes, run, model, echo=lines.append)
    assert status == bench.INCOMPLETE
    manifest = json.loads((run / "manifest.json").read_text("utf-8"))
    assert manifest["missing_scenes"] == ["gone"]
    assert manifest["failures"] == [
        {"scene": "a", "contender": "auto", "error": "ValueError: boom"}
    ]
    assert any("gone: not rendered" in line and "--scene gone" in line for line in lines)
    assert "FAILED: ValueError: boom" in (run / "summary.md").read_text("utf-8")


@pytest.mark.parametrize(
    ("truth", "message"),
    [
        ({"preview": True}, "preview render"),
        ({"schema": "facescope-synth-truth/2"}, "truth schema"),
    ],
)
def test_preflight_refuses_unusable_truth(
    tmp_path: Path, model: Path, truth: dict[str, Any], message: str
) -> None:
    clips = tmp_path / "clips"
    _clip(clips, "a", **truth)
    with pytest.raises(bench.BenchError, match=message):
        bench.run_benchmark(_set(clips), [_scene("a")], tmp_path / "run", model, echo=_quiet)
    assert not (tmp_path / "run").exists()


def test_preflight_refuses_missing_or_wrong_model(tmp_path: Path, model: Path) -> None:
    clips = tmp_path / "clips"
    _clip(clips, "a")
    with pytest.raises(bench.BenchError, match="model not found"):
        bench.preflight(tmp_path / "absent.onnx", [clips / "a"])
    model.write_bytes(b"another model")
    with pytest.raises(bench.BenchError, match="checksum differs"):
        bench.preflight(model, [clips / "a"])


def test_preflight_refuses_missing_ffmpeg(
    tmp_path: Path, model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bench.shutil, "which", _no_tool)
    with pytest.raises(bench.BenchError, match="'ffmpeg' is not on PATH"):
        bench.preflight(model, [])


def test_an_existing_run_folder_is_never_overwritten(tmp_path: Path, model: Path) -> None:
    clips = tmp_path / "clips"
    _clip(clips, "a")
    (tmp_path / "run").mkdir()
    with pytest.raises(bench.BenchError, match="already exists"):
        bench.run_benchmark(_set(clips), [_scene("a")], tmp_path / "run", model, echo=_quiet)
