"""Command line: `uv run python -m tools.synth list|render|bench|compare`."""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from tools.synth import bench, compare
from tools.synth.assets import load_assets
from tools.synth.catalog import catalog
from tools.synth.heldout import heldout_catalog
from tools.synth.render import render_scene
from tools.synth.validate import validate_clip

DEFAULT_MODEL = Path("models/face_detection_yunet_2023mar.onnx")
SCENE_SETS = {
    "calibration": bench.SceneSet("calibration", catalog, Path("work/synth/v1")),
    "heldout": bench.SceneSet("heldout", heldout_catalog, Path("work/synth/heldout-v1")),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.synth", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list", help="list catalogue scenes")
    listing.add_argument("--set", choices=sorted(SCENE_SETS), default="calibration")
    render = sub.add_parser("render", help="render scenes to <out>/<scene id>/")
    render.add_argument("--set", choices=sorted(SCENE_SETS), default="calibration")
    render.add_argument(
        "--scene", action="append", default=[], help="scene id or prefix (repeatable)"
    )
    render.add_argument("--assets", type=Path, default=Path("assets"))
    render.add_argument("--out", type=Path, help="output folder (default: the set's folder)")
    render.add_argument("--preview", action="store_true", help="half raster, <= 2 s per shot")
    render.add_argument(
        "--validate", action="store_true", help="check faces with YuNet after render"
    )
    render.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    run = sub.add_parser(
        "bench",
        help="benchmark every contender on a scene set against truth",
        description=bench.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    run.add_argument("--set", choices=sorted(SCENE_SETS), default="calibration")
    run.add_argument("--scene", action="append", default=[], help="scene id or prefix")
    run.add_argument("--runs", type=Path, default=Path("work/bench"), help="parent of run folders")
    run.add_argument("--name", help="run folder name (default: UTC time and set)")
    run.add_argument("--jobs", type=int, default=1, help="tasks in parallel (timing gets noisier)")
    run.add_argument(
        "--headroom-pair",
        action="store_true",
        help="benchmark only static headroom and the static composition baseline",
    )
    run.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    diff = sub.add_parser(
        "compare",
        help="compare two complete runs and flag regressions",
        description=compare.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    diff.add_argument("before", type=Path, help="earlier run folder (e.g. the baseline)")
    diff.add_argument("after", type=Path, help="later run folder")
    diff.add_argument("--out", type=Path, help="also write the Markdown report here")
    args = parser.parse_args(argv)

    if args.command == "bench":
        return _bench(args)
    if args.command == "compare":
        return _compare(args.before, args.after, args.out)

    scene_set = SCENE_SETS[args.set]
    scenes = scene_set.scenes()
    if args.command == "list":
        for scene in scenes:
            print(f"{scene.id:32} {scene.title}")
        return 0

    wanted: list[str] = args.scene
    selected = [s for s in scenes if not wanted or any(s.id.startswith(w) for w in wanted)]
    if not selected:
        print(f"no scene matches {wanted}", file=sys.stderr)
        return 2
    library = load_assets(args.assets)
    failed = 0
    for scene in selected:
        result = render_scene(
            scene, library, (args.out or scene_set.clips) / scene.id, preview=args.preview
        )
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


def _bench(args: argparse.Namespace) -> int:
    scene_set = SCENE_SETS[args.set]
    wanted: list[str] = args.scene
    scenes = [
        s for s in scene_set.scenes() if not wanted or any(s.id.startswith(w) for w in wanted)
    ]
    if not scenes:
        print(f"no scene in set {scene_set.name} matches {wanted}", file=sys.stderr)
        return 2
    name = args.name or f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{scene_set.name}"
    try:
        status = bench.run_benchmark(
            scene_set,
            scenes,
            args.runs / name,
            args.model,
            jobs=args.jobs,
            headroom_pair=args.headroom_pair,
        )
    except bench.BenchError as exc:
        print(f"benchmark refused: {exc}", file=sys.stderr)
        return 2
    print(f"run {args.runs / name}: {status}")
    return 0 if status == bench.COMPLETE else 1


def _compare(before: Path, after: Path, out: Path | None) -> int:
    try:
        changes = compare.compare_runs(before, after)
    except compare.CompareError as exc:
        print(f"comparison refused: {exc}", file=sys.stderr)
        return 2
    text = compare.report(before, after, changes)
    print(text)
    if out is not None:
        out.write_text(text, encoding="utf-8")
    return 1 if any(c.regression for c in changes) else 0


if __name__ == "__main__":
    raise SystemExit(main())
