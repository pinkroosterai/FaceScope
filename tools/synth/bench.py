"""Benchmark runs: every contender on a scene set, scored against truth, kept as a run folder.

Held-out rule: while a change is being tuned, run only the calibration set. Run the
held-out set after the change's settings are frozen, and report its result as it comes out.

A run folder holds `manifest.json` (commit, model checksum, truth schema, scene checksums,
contender settings, machine, status), `results/<scene>.json` (deterministic metrics: two
runs of the same commit give identical files), `cost/<scene>.json` (time and peak memory,
which vary) and `summary.md`.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

from facescope import YUNET_MODEL_SHA256
from tools.synth.contenders import CONFIG_CONTENDERS, CONFIG_OPTIONS, PlanConfig
from tools.synth.scene import Scene
from tools.synth.score import TRUTH_SCHEMA, TruthError, load_truth

RUN_SCHEMA = "facescope-bench-run/1"
_RENDER_HINT = "uv run python -m tools.synth render --scene"
COMPLETE, INCOMPLETE, RUNNING = "complete", "incomplete", "running"


class BenchError(RuntimeError):
    """A problem found before planning that stops the run."""


@dataclass(frozen=True, slots=True)
class SceneSet:
    """A named catalogue of scenes and the folder its clips are rendered into."""

    name: str
    scenes: Callable[[], tuple[Scene, ...]]
    clips: Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(*args: str) -> str:
    proc = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    return proc.stdout.strip() if proc.returncode == 0 else ""


def preflight(model: Path, clips: Sequence[Path]) -> None:
    """Refuse missing tools, a wrong model and unusable truth before anything is planned."""
    problems: list[str] = []
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            problems.append(f"'{tool}' is not on PATH")
    if not model.is_file():
        problems.append(f"model not found: {model}")
    elif sha256(model) != YUNET_MODEL_SHA256:
        problems.append(f"model checksum differs from the pinned YuNet model: {model}")
    for clip in clips:
        try:
            truth = load_truth(clip / "truth.json")
        except TruthError as exc:
            problems.append(str(exc))
            continue
        if truth.get("preview"):
            problems.append(f"{clip.name}: preview render; re-render at full raster")
    if problems:
        raise BenchError("; ".join(problems))


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def _run_task(clip: Path, config: PlanConfig, model: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="facescope-bench-") as tmp:
        out = Path(tmp) / "task.json"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "tools.synth.bench_worker",
                str(clip),
                config,
                str(model),
                str(out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if out.is_file():
            return cast(dict[str, Any], json.loads(out.read_text(encoding="utf-8")))
        return {"error": f"worker exited {proc.returncode} without a result: {proc.stderr[-400:]}"}


def run_benchmark(
    scene_set: SceneSet,
    scenes: Sequence[Scene],
    run_dir: Path,
    model: Path,
    *,
    jobs: int = 1,
    headroom_pair: bool = False,
    echo: Callable[[str], None] = print,
) -> str:
    """Plan and score every scene in every config; return the run's final status."""
    configs = (
        (PlanConfig.STATIC_COMPOSITION, PlanConfig.STATIC_HEADROOM)
        if headroom_pair
        else tuple(c for c in PlanConfig if c != PlanConfig.STATIC_HEADROOM)
    )
    present = [s for s in scenes if (scene_set.clips / s.id / "truth.json").is_file()]
    missing = [s.id for s in scenes if s not in present]
    preflight(model, [scene_set.clips / s.id for s in present])
    if run_dir.exists():
        raise BenchError(f"run folder already exists: {run_dir}")
    manifest: dict[str, Any] = {
        "schema": RUN_SCHEMA,
        "status": RUNNING,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "scene_set": scene_set.name,
        "commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "facescope_version": version("facescope"),
        "model": {"path": str(model), "sha256": sha256(model)},
        "truth_schema": TRUTH_SCHEMA,
        "contenders": [str(c) for config in configs for c in CONFIG_CONTENDERS[config]],
        "configs": {str(c): CONFIG_OPTIONS[c] for c in configs},
        "scenes": [
            {
                "id": s.id,
                "source_sha256": sha256(scene_set.clips / s.id / "source.mkv"),
                "truth_sha256": sha256(scene_set.clips / s.id / "truth.json"),
            }
            for s in present
        ],
        "missing_scenes": missing,
        "failures": [],
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "jobs": jobs,
        },
    }
    _write_json(run_dir / "manifest.json", manifest)
    for scene_id in missing:
        echo(f"{scene_id}: not rendered; run: {_RENDER_HINT} {scene_id} --set {scene_set.name}")

    tasks: list[tuple[Scene, PlanConfig]] = [(s, c) for s in present for c in configs]

    def task_outcome(task: tuple[Scene, PlanConfig]) -> dict[str, Any]:
        return _run_task(scene_set.clips / task[0].id, task[1], model)

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        outcomes = list(pool.map(task_outcome, tasks))

    by_scene: dict[str, dict[PlanConfig, dict[str, Any]]] = {}
    for (scene, config), outcome in zip(tasks, outcomes, strict=True):
        by_scene.setdefault(scene.id, {})[config] = outcome
    failures: list[dict[str, str]] = []
    for scene in present:
        results: dict[str, Any] = {}
        costs: dict[str, Any] = {}
        for config, outcome in by_scene[scene.id].items():
            for contender in CONFIG_CONTENDERS[config]:
                if "error" in outcome:
                    results[str(contender)] = {"error": outcome["error"]}
                    failures.append(
                        {"scene": scene.id, "contender": str(contender), "error": outcome["error"]}
                    )
                else:
                    results[str(contender)] = outcome["metrics"][str(contender)]
                    costs[str(contender)] = outcome["cost"]
        _write_json(run_dir / "results" / f"{scene.id}.json", results)
        _write_json(run_dir / "cost" / f"{scene.id}.json", costs)
        ok = all("error" not in r for r in results.values())
        echo(f"{scene.id}: scored{'' if ok else ' with failures'}")
    manifest["failures"] = failures
    manifest["status"] = COMPLETE if not failures and not missing else INCOMPLETE
    _write_json(run_dir / "manifest.json", manifest)
    summary = summarize(run_dir)
    (run_dir / "summary.md").write_text(summary, encoding="utf-8")
    echo(summary)
    return str(manifest["status"])


_SUMMARY_COLUMNS = (
    ("in range", "in_range"),
    ("face clip", "face_clipped"),
    ("head cut", "head_cut"),
    ("eye out", "eye_out"),
    ("head worst", "head_retention_worst"),
    ("travel", "travel"),
    ("moves", "movements"),
    ("peak jerk", "peak_jerk"),
    ("missed", "missed_cuts"),
    ("spurious", "spurious_cuts"),
)


def _cell(metrics: dict[str, Any], key: str) -> str:
    if key == "in_range":
        return f"{metrics['in_range']}/{metrics['frames_with_range']}"
    value = metrics[key]
    if value is None:
        return "-"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _read(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def summarize(run_dir: Path) -> str:
    """Markdown summary: totals per contender, then every scene x contender."""
    manifest = cast(dict[str, Any], json.loads((run_dir / "manifest.json").read_text("utf-8")))
    scene_ids = [cast(str, s["id"]) for s in manifest["scenes"]]
    results = {sid: _read(run_dir / "results" / f"{sid}.json") for sid in scene_ids}
    costs = {sid: _read(run_dir / "cost" / f"{sid}.json") for sid in scene_ids}
    header = ["contender", *(name for name, _ in _SUMMARY_COLUMNS), "s per source s"]
    totals: list[list[str]] = []
    for contender in manifest["contenders"]:
        rows = [results[s][contender] for s in scene_ids if "error" not in results[s][contender]]
        if not rows:
            totals.append([contender, *("-" for _ in _SUMMARY_COLUMNS), "-"])
            continue
        jerks = [r["peak_jerk"] for r in rows if r["peak_jerk"] is not None]
        cells = {
            "in_range": f"{sum(r['in_range'] for r in rows)}/"
            f"{sum(r['frames_with_range'] for r in rows)}",
            "head_retention_worst": f"{min(r['head_retention_worst'] for r in rows):.3f}",
            "peak_jerk": f"{max(jerks):.3f}" if jerks else "-",
        }
        for _, key in _SUMMARY_COLUMNS:
            if key not in cells:
                cells[key] = str(sum(r[key] for r in rows))
        seconds = [
            c[contender]["analysis_per_source_second"] + c[contender]["planning_per_source_second"]
            for c in costs.values()
            if contender in c
        ]
        totals.append(
            [
                contender,
                *(cells[key] for _, key in _SUMMARY_COLUMNS),
                f"{sum(seconds) / len(seconds):.3f}",
            ]
        )
    detail: list[list[str]] = []
    for sid in scene_ids:
        for contender in manifest["contenders"]:
            m = results[sid][contender]
            if "error" in m:
                detail.append(
                    [sid, contender, f"FAILED: {m['error']}", *("" for _ in _SUMMARY_COLUMNS[1:])]
                )
            else:
                detail.append([sid, contender, *(_cell(m, key) for _, key in _SUMMARY_COLUMNS)])
    parts = [
        f"# Benchmark run: {run_dir.name}",
        "",
        f"Status **{manifest['status']}** · set `{manifest['scene_set']}` · "
        f"{len(scene_ids)} scenes · commit `{manifest['commit'][:12]}`"
        f"{' (uncommitted changes)' if manifest['uncommitted_changes'] else ''}",
    ]
    if manifest["missing_scenes"]:
        parts.append(f"Missing scenes: {', '.join(manifest['missing_scenes'])}")
    if manifest["failures"]:
        parts.append(f"Failures: {len(manifest['failures'])} scene x contender")
    parts += [
        "",
        "## Totals per contender",
        "",
        "Counts are frames summed over scenes; head worst is the minimum, peak jerk the maximum "
        "(crop heights/s³); time is analysis + planning per source second, mean over scenes.",
        "",
        _table(header, totals),
        "",
        "## Per scene",
        "",
        _table(["scene", "contender", *(name for name, _ in _SUMMARY_COLUMNS)], detail),
        "",
    ]
    return "\n".join(parts)
