"""Command line: `uv run python -m tools.synth render|list`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tools.synth.assets import load_assets
from tools.synth.catalog import catalog
from tools.synth.render import render_scene
from tools.synth.scene import Scene
from tools.synth.score import CONFIGS, ClipScore, Config, score_clip, write_scores
from tools.synth.validate import validate_clip

DEFAULT_MODEL = Path("models/face_detection_yunet_2023mar.onnx")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.synth", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list catalogue scenes")
    render = sub.add_parser("render", help="render scenes to <out>/<scene id>/")
    render.add_argument(
        "--scene", action="append", default=[], help="scene id or prefix (repeatable)"
    )
    render.add_argument("--assets", type=Path, default=Path("assets"))
    render.add_argument("--out", type=Path, default=Path("work/synth/v1"))
    render.add_argument("--preview", action="store_true", help="half raster, <= 2 s per shot")
    render.add_argument(
        "--validate", action="store_true", help="check faces with YuNet after render"
    )
    render.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    score = sub.add_parser("score", help="plan rendered clips with FaceScope and score them")
    score.add_argument("--scene", action="append", default=[], help="scene id or prefix")
    score.add_argument("--out", type=Path, default=Path("work/synth/v1"))
    score.add_argument("--config", action="append", choices=CONFIGS, default=[])
    score.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args(argv)

    scenes = catalog()
    if args.command == "list":
        for scene in scenes:
            print(f"{scene.id:32} {scene.title}")
        return 0

    wanted: list[str] = args.scene
    selected = [s for s in scenes if not wanted or any(s.id.startswith(w) for w in wanted)]
    if not selected:
        print(f"no scene matches {wanted}", file=sys.stderr)
        return 2
    if args.command == "score":
        return _score(args.out, selected, args.config or list(CONFIGS), args.model)
    library = load_assets(args.assets)
    failed = 0
    for scene in selected:
        result = render_scene(scene, library, args.out / scene.id, preview=args.preview)
        line = f"{scene.id}: {result.frame_count} frames -> {result.video}"
        if args.validate:
            report = validate_clip(result.video, result.truth, args.model)
            ok = report.passed()
            failed += not ok
            line += (
                f" | faces {report.matched}/{report.checked} ({report.match_rate:.0%}),"
                f" mean IoU {report.mean_iou:.2f}, decoded {report.frames_decoded}"
                f"/{report.frames_expected} {'OK' if ok else 'FAIL'}"
            )
        print(line, flush=True)
    return 1 if failed else 0


def _score(out: Path, scenes: list[Scene], configs: list[Config], model: Path) -> int:
    scores: list[ClipScore] = []
    print(f"{'scene':40} {'config':12} in-range  clipped  head-cut  head-kept  travel  cuts-missed")
    for scene in scenes:
        clip = out / scene.id
        if not (clip / "truth.json").is_file():
            print(f"{scene.id:40} not rendered", file=sys.stderr)
            continue
        for config in configs:
            s = score_clip(clip, model, config)
            scores.append(s)
            rng = f"{s.in_range}/{s.frames_with_range}"
            print(
                f"{s.scene:40} {s.config:12} {rng:>8}  {s.subject_clipped:>7}  {s.head_cut:>8}"
                f"  {s.head_retention:>9.3f}  {s.travel:>6}  {s.missed_cuts:>11}",
                flush=True,
            )
        write_scores([x for x in scores if x.scene == scene.id], clip / "score.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
