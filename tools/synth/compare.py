"""Compare two complete benchmark runs, metric by metric, and flag regressions.

Exact metrics (frame counts, head retention, cut errors) are flagged on any change in the
worse direction. Motion metrics are flagged only when they get worse by more than 10%
relative to the earlier run, or by any amount when the earlier value was zero. Cost (time
and memory) varies between runs of the same code by up to about a quarter per scene, so it
is flagged by the same 10% rule only on each contender's mean over all scenes; per-scene
cost changes are shown but not flagged. An absent value on either side is never flagged.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, cast

from tools.synth.bench import COMPLETE

RELATIVE_THRESHOLD = 0.10
ALL_SCENES = "(mean over scenes)"


class Kind(Enum):
    EXACT = "exact"
    RELATIVE = "relative"


@dataclass(frozen=True, slots=True)
class Rule:
    higher_is_better: bool
    kind: Kind


# Metrics not listed (frame_count, frames_with_range, plan_shots) are context, not compared.
RESULT_RULES: dict[str, Rule] = {
    "in_range": Rule(True, Kind.EXACT),
    "face_clipped": Rule(False, Kind.EXACT),
    "head_cut": Rule(False, Kind.EXACT),
    "eye_out": Rule(False, Kind.EXACT),
    "head_retention_mean": Rule(True, Kind.EXACT),
    "head_retention_worst": Rule(True, Kind.EXACT),
    "missed_cuts": Rule(False, Kind.EXACT),
    "spurious_cuts": Rule(False, Kind.EXACT),
    "travel": Rule(False, Kind.RELATIVE),
    "stationary_ratio": Rule(True, Kind.RELATIVE),
    "movements": Rule(False, Kind.RELATIVE),
    "peak_speed": Rule(False, Kind.RELATIVE),
    "peak_acceleration": Rule(False, Kind.RELATIVE),
    "peak_jerk": Rule(False, Kind.RELATIVE),
}
COST_RULES: dict[str, Rule] = {
    "analysis_per_source_second": Rule(False, Kind.RELATIVE),
    "planning_per_source_second": Rule(False, Kind.RELATIVE),
    "peak_rss_kib": Rule(False, Kind.RELATIVE),
}


class CompareError(ValueError):
    """Two runs that cannot be compared."""


@dataclass(frozen=True, slots=True)
class Change:
    scene: str
    contender: str
    metric: str
    before: float | None
    after: float | None
    regression: bool


def is_regression(rule: Rule, before: float | None, after: float | None) -> bool:
    """Whether `after` is worse than `before` by this rule's standard."""
    if before is None or after is None or before == after:
        return False
    worse = after < before if rule.higher_is_better else after > before
    if not worse:
        return False
    if rule.kind is Kind.EXACT or before == 0:
        return True
    return abs(after - before) / abs(before) > RELATIVE_THRESHOLD


def _read(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _manifest(run: Path) -> dict[str, Any]:
    path = run / "manifest.json"
    if not path.is_file():
        raise CompareError(f"{run}: no manifest.json; not a benchmark run")
    manifest = _read(path)
    if manifest.get("status") != COMPLETE:
        raise CompareError(f"{run}: run is {manifest.get('status')!r}, not complete")
    return manifest


def compare_runs(before_run: Path, after_run: Path) -> list[Change]:
    """Every changed metric of every scene x contender, in scene and contender order."""
    before, after = _manifest(before_run), _manifest(after_run)
    if before["truth_schema"] != after["truth_schema"]:
        raise CompareError(
            f"truth schema differs: {before['truth_schema']} vs {after['truth_schema']}"
        )
    if before["scenes"] != after["scenes"]:
        a = {s["id"]: s for s in before["scenes"]}
        b = {s["id"]: s for s in after["scenes"]}
        if a.keys() != b.keys():
            raise CompareError(f"scene sets differ: {sorted(a.keys() ^ b.keys())}")
        changed = sorted(i for i in a if a[i] != b[i])
        raise CompareError(f"clips differ in checksum (re-rendered?): {changed}")
    if before["contenders"] != after["contenders"]:
        raise CompareError("contender lists differ")
    changes: list[Change] = []
    for scene in (cast(str, s["id"]) for s in before["scenes"]):
        for folder, rules in (("results", RESULT_RULES), ("cost", COST_RULES)):
            old = _read(before_run / folder / f"{scene}.json")
            new = _read(after_run / folder / f"{scene}.json")
            for contender in cast(list[str], before["contenders"]):
                for metric, rule in rules.items():
                    a_val = old.get(contender, {}).get(metric)
                    b_val = new.get(contender, {}).get(metric)
                    if a_val == b_val:
                        continue
                    flag = folder == "results" and is_regression(rule, a_val, b_val)
                    changes.append(Change(scene, contender, metric, a_val, b_val, flag))
    changes.extend(_cost_totals(before_run, after_run, before))
    return changes


def _cost_means(run: Path, scenes: list[str], contender: str, metric: str) -> float | None:
    values = [_read(run / "cost" / f"{s}.json").get(contender, {}).get(metric) for s in scenes]
    present = [cast(float, v) for v in values if v is not None]
    return round(sum(present) / len(present), 4) if len(present) == len(values) else None


def _cost_totals(before_run: Path, after_run: Path, manifest: dict[str, Any]) -> list[Change]:
    scenes = [cast(str, s["id"]) for s in manifest["scenes"]]
    totals: list[Change] = []
    for contender in cast(list[str], manifest["contenders"]):
        for metric, rule in COST_RULES.items():
            a_val = _cost_means(before_run, scenes, contender, metric)
            b_val = _cost_means(after_run, scenes, contender, metric)
            if a_val != b_val:
                flag = is_regression(rule, a_val, b_val)
                totals.append(Change(ALL_SCENES, contender, metric, a_val, b_val, flag))
    return totals


def _fmt(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def report(before_run: Path, after_run: Path, changes: list[Change]) -> str:
    """Markdown: flagged regressions first, then every other change."""
    flagged = [c for c in changes if c.regression]
    header = "| scene | contender | metric | before | after |\n|---|---|---|---|---|"

    def rows(items: list[Change]) -> str:
        lines = [
            f"| {c.scene} | {c.contender} | {c.metric} | {_fmt(c.before)} | {_fmt(c.after)} |"
            for c in items
        ]
        return "\n".join([header, *lines])

    parts = [
        f"# Comparison: {before_run.name} → {after_run.name}",
        "",
        f"{len(flagged)} regressions flagged · {len(changes)} metrics changed",
        "",
        "## Regressions",
        "",
        rows(flagged) if flagged else "None.",
        "",
        "## Other changes",
        "",
        rows([c for c in changes if not c.regression]) if len(flagged) < len(changes) else "None.",
        "",
    ]
    return "\n".join(parts)
