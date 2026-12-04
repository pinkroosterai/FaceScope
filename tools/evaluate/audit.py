"""Plan or reuse one source-bound plan and audit its detected shots."""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import asdict, replace
from fractions import Fraction
from pathlib import Path

from facescope.analysis import YUNET_MODEL_SHA256
from facescope.errors import FaceScopeError
from facescope.inspection import InspectedSource, inspect_standalone_source
from facescope.pipeline import SHOT_ANALYSIS_WINDOW, plan_video
from facescope.plan import (
    CropPlan,
    PlanningPolicy,
    compute_source_identity,
    dump_plan_json,
    load_plan_json,
)
from tools.evaluate.export import MAX_PREVIEWS, Artifact, export_media
from tools.evaluate.report import SCHEMA, write_manifest, write_reports
from tools.evaluate.scoring import MATERIAL, score_shots

ROOT = Path(__file__).resolve().parents[2]


def _dar(value: str) -> Fraction:
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError("expected a ratio such as 16/9") from exc


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("source", type=Path, help="one supported source video")
    parser.add_argument("--out", type=Path, required=True, help="fresh run directory under work/")
    parser.add_argument(
        "--extract-shots", action="store_true", help="export every shot as silent, lossless video"
    )
    parser.add_argument(
        "--preview-limit",
        type=int,
        default=0,
        metavar="N",
        help=f"export up to N silent A/B clips across the queues (0 to {MAX_PREVIEWS})",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", type=Path, help="local pinned YuNet weights for a fresh plan")
    mode.add_argument("--plan", type=Path, help="reuse a saved plan bound to this exact source")
    parser.add_argument(
        "--policy", choices=[p.value for p in PlanningPolicy], help="crop policy (with --model)"
    )
    parser.add_argument("--target-dar", type=_dar, help="target ratio, e.g. 16/9 (with --model)")
    parser.add_argument(
        "--composition", action="store_true", help="enable composition (with --model)"
    )
    parser.add_argument(
        "--refine-motion",
        action="store_true",
        help="refine selected motion (with --model and auto policy)",
    )


def _output_path(path: Path) -> Path:
    work = ROOT / "work"
    out = path.resolve()
    if work.is_symlink() or work not in out.parents:
        raise ValueError("--out must be a fresh directory under the checkout's work/")
    return out


def _load_bound_plan(path: Path, source: Path) -> tuple[CropPlan, InspectedSource]:
    plan = load_plan_json(path.read_bytes())
    inspected = inspect_standalone_source(source, max_frames=None, check=None)
    if plan.source != inspected.source_identity or plan.stream != inspected.stream_identity:
        raise ValueError("Saved plan does not match the source bytes and picture stream")
    geometry = replace(
        inspected.source_geometry,
        active_x=plan.source_geometry.active_x,
        active_width=plan.source_geometry.active_width,
    )
    if plan.source_geometry != geometry:
        raise ValueError("Saved plan geometry does not match the inspected picture")
    return plan, inspected


def run_command(args: argparse.Namespace) -> int:
    try:
        out = _output_path(args.out)
        if out.exists():
            raise ValueError(f"Run directory already exists: {out}")
        if not 0 <= args.preview_limit <= MAX_PREVIEWS:
            raise ValueError(f"--preview-limit must be between 0 and {MAX_PREVIEWS}")
        source = args.source.resolve()
        model: dict[str, object] | None = None
        window: int | None = None
        configuration: dict[str, object] | None = None
        if args.plan is not None:
            if any(
                (args.policy, args.target_dar is not None, args.composition, args.refine_motion)
            ):
                raise ValueError("Planning options require --model, not --plan")
            plan, inspected = _load_bound_plan(args.plan, source)
        else:
            if args.policy is None or args.target_dar is None:
                raise ValueError("Fresh planning requires explicit --policy and --target-dar")
            result = plan_video(
                source,
                model_path=args.model,
                policy=PlanningPolicy(args.policy),
                target_dar=args.target_dar,
                composition=args.composition,
                refine_motion=args.refine_motion,
            )
            plan, inspected = result.plan, result.inspected
            window = SHOT_ANALYSIS_WINDOW
            model = {"name": args.model.name, "sha256": YUNET_MODEL_SHA256}
            configuration = {"composition": args.composition, "refine_motion": args.refine_motion}

        scores = score_shots(plan, inspected.frame_pts_times, analysis_window=window)
        out.mkdir(parents=True, exist_ok=False)
        plan_path = out / "plan.json"
        plan_path.write_text(dump_plan_json(plan) + "\n", encoding="utf-8")
        manifest: dict[str, object] = {
            "schema": SCHEMA,
            "status": "incomplete",
            "source": {
                "path": str(source),
                "digest": plan.source.content_sha256,
                "size_bytes": plan.source.byte_size,
                "stream_index": plan.stream.stream_index,
                "time_base": str(inspected.time_base),
            },
            "plan": {
                "path": "plan.json",
                "digest": compute_source_identity(plan_path).content_sha256,
                "origin": "saved" if window is None else "fresh",
            },
            "model": model,
            "configuration": {
                "policy": plan.policy.value,
                "profile_id": plan.profile_id,
                "target_dar": str(plan.target.dar),
                "fresh_options": configuration,
            },
            "evidence": {"material_loss": str(MATERIAL), "analysis_window_frames": window},
            "shot_count": len(scores),
            "reports": {"csv": "shots.csv", "markdown": "report.md"},
        }
        manifest["exports"] = {"all_shots": args.extract_shots, "preview_limit": args.preview_limit}
        write_manifest(out, manifest)
        artifacts: list[Artifact] = []
        failure: str | None = None
        try:
            if args.extract_shots or args.preview_limit:
                export_media(
                    out,
                    inspected,
                    plan,
                    scores,
                    all_shots=args.extract_shots,
                    preview_limit=args.preview_limit,
                    artifacts=artifacts,
                )
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            failure = str(exc)
        manifest["artifacts"] = [asdict(artifact) for artifact in artifacts]
        manifest["export_error"] = failure
        write_reports(
            out,
            scores,
            source_name=source.name,
            artifacts=artifacts,
            export_requested=bool(args.extract_shots or args.preview_limit),
            failure=failure,
        )
        if failure is None:
            manifest["status"] = "complete"
        write_manifest(out, manifest)
        if failure is not None:
            raise ValueError(f"Export incomplete: {failure}\nReport: {out / 'report.md'}")
    except (FaceScopeError, OSError, ValueError) as exc:
        print(f"Audit failed: {exc}", file=sys.stderr)
        return 1
    print(f"Audited {len(scores)} shots: {out / 'report.md'}")
    return 0
