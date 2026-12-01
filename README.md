# FaceScope

FaceScope is a pure-Python video reframing library for converting narrow progressive CFR SDR Matroska (MKV) footage into square-pixel 16:9 MKV with static, per-shot, explainable crops.

## Requirements & Offline Setup

- Python `>=3.12` and `uv`
- `ffmpeg` and `ffprobe` on `PATH` (with `libx264`)
- Local CPU YuNet face detection weights (not bundled in Git or the wheel):

```bash
mkdir -p models
curl -fsSL -L -o models/face_detection_yunet_2023mar.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
```

Expected SHA-256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`.
See [LICENSES.md](LICENSES.md) for all dependency and model-weight licenses.

Install dependencies into the local environment:

```bash
uv sync
```

## Python Example: Plan, Save, Replay, Evaluate & Compare

```python
from pathlib import Path
from facescope import (
    dump_plan_json,
    evaluate_crop_plan,
    load_plan_json,
    plan_video,
    render_comparison_video,
    replay_crop_plan,
)

source = Path("input/clip.mkv")
model = Path("models/face_detection_yunet_2023mar.onnx")

# 1. Inspect + analyze on CPU and build a validated crop plan
planning = plan_video(source, model_path=model)

# 2. Persist the versioned, content-bound JSON plan
plan_path = Path("work/clip.plan.json")
plan_path.parent.mkdir(parents=True, exist_ok=True)
plan_path.write_text(dump_plan_json(planning.plan), encoding="utf-8")

# 3. Reload model-free and replay in a single verified pass
reloaded = load_plan_json(plan_path.read_text(encoding="utf-8"))
replay = replay_crop_plan(reloaded, source, Path("output/clip_16x9.mkv"))

# 4. Evaluate face retention, clipping, travel, and timing ratios
report = evaluate_crop_plan(
    reloaded,
    frame_rate=planning.inspected.frame_rate,
    analysis_seconds=planning.analysis_seconds,
    render_seconds=replay.render_seconds,
)
print(
    f"retained={float(report.weighted_retained_fraction):.3f} "
    f"center={float(report.center_weighted_retained_fraction):.3f} "
    f"clipped={report.clipped_observation_count} "
    f"max_travel={report.max_within_shot_travel}"
)

# 5. Render a separate diagnostic side-by-side comparison view
render_comparison_video(reloaded, source, Path("output/clip_compare.mkv"))
```

## Short Review Procedure

1. Select short representative MKV excerpts covering:
   - Off-center face / dialogue (where center crop clips an edge face)
   - No-face shot (verifying `centered_no_faces`)
   - Incompatible heights (verifying `infeasible_best_retention` and reported clipped observations)
2. Run `plan_video`, `replay_crop_plan`, `evaluate_crop_plan`, and `render_comparison_video` into `output/`.
3. Inspect the comparison MKV alongside the clean `output/` MKV and confirm:
   - Each shot's framing matches its stated `reason` and applied rectangle.
   - No avoidable face clipping remains.

## Checks

```bash
uv build
uv run ruff check
uv run ruff format --check
uv run pyright
uv run pytest
```
