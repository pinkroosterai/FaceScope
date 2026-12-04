"""One benchmark task in its own process: plan one clip in one config and score it.

`python -m tools.synth.bench_worker <clip dir> <config> <model> <output json>`. Running in a
fresh process isolates a crash to one clip x config and makes `ru_maxrss` the peak of this
task alone (ffmpeg subprocesses are not included).
"""

from __future__ import annotations

import json
import resource
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

from tools.synth.contenders import PlanConfig, plan_config
from tools.synth.score import load_truth, score_tops


def run(clip: Path, config: PlanConfig, model: Path) -> dict[str, object]:
    truth = load_truth(clip / "truth.json")
    planned = plan_config(clip / "source.mkv", config, model_path=model)
    metrics = {
        str(p.contender): asdict(
            score_tops(truth, p.tops, p.boundaries, planned.timestamps, crop_height=p.crop_height)
        )
        for p in planned.paths
    }
    peak_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    cost = {
        "source_seconds": round(planned.source_seconds, 6),
        "analysis_seconds": round(planned.analysis_seconds, 4),
        "planning_seconds": round(planned.planning_seconds, 4),
        "analysis_per_source_second": round(planned.analysis_seconds / planned.source_seconds, 4),
        "planning_per_source_second": round(planned.planning_seconds / planned.source_seconds, 4),
        "peak_rss_kib": peak_kib,
    }
    return {"metrics": metrics, "cost": cost}


def main(argv: list[str]) -> int:
    clip, config, model, out = Path(argv[0]), PlanConfig(argv[1]), Path(argv[2]), Path(argv[3])
    try:
        payload: dict[str, object] = run(clip, config, model)
    except Exception as exc:  # recorded as this task's failure, never fatal to the run
        payload = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
    out.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if "error" not in payload else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
