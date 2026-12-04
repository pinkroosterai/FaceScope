"""Score FaceScope crop plans against a clip's `truth.json`."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal, cast

from facescope import PlanningPolicy, plan_video

Config = Literal["static", "composition", "auto"]
CONFIGS: tuple[Config, ...] = ("static", "composition", "auto")
_MIN_VISIBLE = 0.5


@dataclass(frozen=True, slots=True)
class ClipScore:
    """Applied crop vs. ground truth; frame counts are over the whole clip.

    `in_range` counts frames whose crop top lies in the acceptable range, out of
    `frames_with_range`. `subject_clipped` counts frames where some visible subject's
    face box is not fully inside the crop; `head_cut` the same for the head box.
    `head_retention` is the mean vertical fraction of visible subjects' heads kept.
    `travel` sums row changes of the crop top; `missed_cuts` counts truth shot starts
    (dissolves included) with no plan shot boundary within two frames.
    """

    scene: str
    config: str
    frame_count: int
    frames_with_range: int
    in_range: int
    subject_clipped: int
    head_cut: int
    head_retention: float
    travel: int
    plan_shots: int
    missed_cuts: int


def _kept(top: float, bottom: float, crop_top: int, crop_h: int) -> float:
    if bottom <= top:
        return 1.0
    overlap = min(bottom, crop_top + crop_h) - max(top, crop_top)
    return max(0.0, overlap) / (bottom - top)


def score_tops(truth: dict[str, Any], tops: list[int], boundaries: list[int]) -> dict[str, Any]:
    """Compare per-frame crop tops (display rows) and plan shot starts with the truth."""
    crop_h = cast(int, truth["target"]["crop_height"])
    frames = cast(list[dict[str, Any]], truth["frames"])
    if len(tops) != len(frames):
        raise ValueError(f"{len(tops)} crop tops for {len(frames)} truth frames")
    with_range = in_range = clipped = head_cut = 0
    kept: list[float] = []
    for frame, top in zip(frames, tops, strict=True):
        rng = cast(list[float] | None, frame["acceptable_crop_top"])
        if rng is not None:
            with_range += 1
            in_range += rng[0] <= top <= rng[1]
        face_cut = head_was_cut = False
        for s in cast(list[dict[str, Any]], frame["subjects"]):
            if s["face_visible"] < _MIN_VISIBLE:
                continue
            fb = cast(list[float], s["face_box"]["display"])
            hb = cast(list[float], s["head_box"]["display"])
            height = float(truth["raster"]["height"])
            f = _kept(max(fb[1], 0.0), min(fb[3], height), top, crop_h)
            h = _kept(max(hb[1], 0.0), min(hb[3], height), top, crop_h)
            face_cut |= f < 1.0
            head_was_cut |= h < 1.0
            kept.append(h)
        clipped += face_cut
        head_cut += head_was_cut
    starts = [int(s["start_frame"]) for s in truth["shots"][1:]]
    starts += [int(t["start_frame"]) for t in truth.get("transitions", [])]
    missed = sum(not any(abs(b - s) <= 2 for b in boundaries) for s in sorted(set(starts)))
    return {
        "frame_count": len(frames),
        "frames_with_range": with_range,
        "in_range": in_range,
        "subject_clipped": clipped,
        "head_cut": head_cut,
        "head_retention": round(sum(kept) / len(kept), 4) if kept else 1.0,
        "travel": sum(abs(b - a) for a, b in pairwise(tops)),
        "missed_cuts": missed,
    }


def score_clip(clip_dir: Path, model: Path, config: Config) -> ClipScore:
    """Plan `clip_dir/source.mkv` with FaceScope in `config` and score it."""
    truth = cast(dict[str, Any], json.loads((clip_dir / "truth.json").read_text("utf-8")))
    result = plan_video(
        clip_dir / "source.mkv",
        model_path=model,
        policy=PlanningPolicy.AUTO if config == "auto" else PlanningPolicy.STATIC_ONLY,
        composition=config == "composition",
    )
    plan = result.plan
    count = plan.source_geometry.frame_count
    tops = [int(plan.shot_at_frame(i).crop_at_frame(i).top) for i in range(count)]
    boundaries = [shot.start_frame for shot in plan.shots[1:]]
    scored = score_tops(truth, tops, boundaries)
    return ClipScore(
        scene=str(truth["scene"]["id"]), config=config, plan_shots=len(plan.shots), **scored
    )


def write_scores(scores: list[ClipScore], path: Path) -> None:
    path.write_text(json.dumps([asdict(s) for s in scores], indent=1) + "\n", encoding="utf-8")
