"""The six benchmark contenders and the FaceScope planning runs that produce them."""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from pathlib import Path

from facescope import CropPlan, FaceDetector, PlanningPolicy, plan_video
from facescope.evaluation import comparison_paths


class Contender(StrEnum):
    """One way of choosing crops; the order is the report order."""

    CENTER = "center"
    SMOOTHED = "smoothed-tracking"
    STATIC = "static"
    STATIC_COMPOSITION = "static+composition"
    AUTO = "auto"
    AUTO_FULL = "auto+composition+refine"
    STATIC_HEADROOM = "static+headroom"


class PlanConfig(StrEnum):
    """One `plan_video` call; the static plan also yields the two reference paths."""

    STATIC = "static"
    STATIC_COMPOSITION = "static+composition"
    AUTO = "auto"
    AUTO_FULL = "auto+composition+refine"
    STATIC_HEADROOM = "static+headroom"


CONFIG_CONTENDERS: dict[PlanConfig, tuple[Contender, ...]] = {
    PlanConfig.STATIC: (Contender.CENTER, Contender.SMOOTHED, Contender.STATIC),
    PlanConfig.STATIC_COMPOSITION: (Contender.STATIC_COMPOSITION,),
    PlanConfig.AUTO: (Contender.AUTO,),
    PlanConfig.AUTO_FULL: (Contender.AUTO_FULL,),
    PlanConfig.STATIC_HEADROOM: (Contender.STATIC_HEADROOM,),
}

# plan_video keyword arguments per configuration, recorded in run manifests.
CONFIG_OPTIONS: dict[PlanConfig, dict[str, object]] = {
    PlanConfig.STATIC: {"policy": "STATIC_ONLY", "composition": False, "refine_motion": False},
    PlanConfig.STATIC_COMPOSITION: {
        "policy": "STATIC_ONLY",
        "composition": True,
        "refine_motion": False,
    },
    PlanConfig.AUTO: {"policy": "AUTO", "composition": False, "refine_motion": False},
    PlanConfig.AUTO_FULL: {"policy": "AUTO", "composition": True, "refine_motion": True},
    PlanConfig.STATIC_HEADROOM: {
        "policy": "STATIC_ONLY",
        "composition": False,
        "refine_motion": False,
        "static_headroom": True,
    },
}


@dataclass(frozen=True, slots=True)
class ContenderPath:
    """Per-frame crop tops (rows) of one contender, with the plan's shot starts."""

    contender: Contender
    tops: tuple[int, ...]
    boundaries: tuple[int, ...]
    crop_height: int


@dataclass(frozen=True, slots=True)
class PlannedConfig:
    """The paths one planning run yields, its frame times and its wall-clock cost."""

    config: PlanConfig
    paths: tuple[ContenderPath, ...]
    timestamps: tuple[Fraction, ...]
    source_seconds: float
    analysis_seconds: float
    planning_seconds: float


def paths_from_plan(plan: CropPlan, config: PlanConfig) -> tuple[ContenderPath, ...]:
    """Expand a plan into its contenders' per-frame tops; references reset at every cut."""
    boundaries = tuple(shot.start_frame for shot in plan.shots[1:])
    heights = {int(shot.crop.height) for shot in plan.shots}
    if len(heights) != 1:
        raise ValueError(f"plan has {len(heights)} crop heights; contenders need one")
    height = heights.pop()
    count = plan.source_geometry.frame_count
    selected = tuple(int(plan.shot_at_frame(i).crop_at_frame(i).top) for i in range(count))
    if config != PlanConfig.STATIC:
        (contender,) = CONFIG_CONTENDERS[config]
        return (ContenderPath(contender, selected, boundaries, height),)
    center: list[int] = []
    smoothed: list[int] = []
    for shot in plan.shots:
        paths = comparison_paths(plan, shot)
        center.extend(paths[0])
        smoothed.extend(paths[2])
    return (
        ContenderPath(Contender.CENTER, tuple(center), boundaries, height),
        ContenderPath(Contender.SMOOTHED, tuple(smoothed), boundaries, height),
        ContenderPath(Contender.STATIC, selected, boundaries, height),
    )


def plan_config(
    source: Path,
    config: PlanConfig,
    *,
    model_path: str | os.PathLike[str] | None = None,
    face_detector: FaceDetector | None = None,
) -> PlannedConfig:
    """Plan `source` once in `config` and expand the plan into contender paths."""
    options = CONFIG_OPTIONS[config]
    result = plan_video(
        source,
        model_path=model_path,
        face_detector=face_detector,
        policy=PlanningPolicy[str(options["policy"])],
        composition=bool(options["composition"]),
        static_headroom=bool(options.get("static_headroom")),
        refine_motion=bool(options["refine_motion"]),
    )
    times = tuple(result.inspected.frame_pts_times)
    count = result.plan.source_geometry.frame_count
    rate = result.inspected.frame_rate
    source_seconds = float(times[-1] - times[0] + 1 / rate) if times else 0.0
    if len(times) != count:
        raise ValueError(f"{len(times)} frame times for {count} planned frames")
    return PlannedConfig(
        config=config,
        paths=paths_from_plan(result.plan, config),
        timestamps=times,
        source_seconds=source_seconds,
        analysis_seconds=result.analysis_seconds,
        planning_seconds=result.planning_seconds,
    )
