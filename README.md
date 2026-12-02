# FaceScope

FaceScope is a pure-Python video reframing library for converting narrow progressive CFR SDR Matroska (MKV) footage into square-pixel 16:9 MKV with per-shot crops. It uses a fixed crop by default and can opt into bounded vertical movement when it preserves more of the detected faces.

## Requirements & Offline Setup

- Verified on Linux x86-64 with CPython 3.12–3.14; other platforms are untested
- `uv` for the checkout setup shown here
- `ffmpeg` and `ffprobe` on `PATH` (with `libx264`)
- Local CPU YuNet face detection weights (not bundled in Git or the wheel):

```bash
mkdir -p models
curl -fsSL -L -o models/face_detection_yunet_2023mar.onnx \
  https://media.githubusercontent.com/media/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
```

Expected SHA-256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`.
See [LICENSES.md](LICENSES.md) for all dependency and model-weight licenses.

Install dependencies into the local environment:

```bash
uv sync
```

## Media limits

Planning and replay support source and output rasters up to 1920 pixels per side
and 2,073,600 pixels total, with at most 180,000 decoded video frames. Each FFprobe
metadata response is capped at 96 MiB. Planning and default picture verification
stream decoded frames; metadata and face observations can still grow with the
video length. These limits are not a guarantee of peak memory or runtime.

## Python Example: Plan, Save, Replay, Evaluate & Compare

```python
from pathlib import Path
from facescope import (
    PlanningPolicy,
    compare_crop_paths,
    dump_plan_json,
    load_plan_json,
    plan_video,
    render_comparison_video,
    replay_crop_plan,
)

source = Path("input/clip.mkv")
model = Path("models/face_detection_yunet_2023mar.onnx")

# 1. Inspect and analyze once on CPU. Omit policy to use best static only.
planning = plan_video(source, model_path=model, policy=PlanningPolicy.AUTO)

# 2. Persist the versioned, content-bound JSON plan
plan_path = Path("work/clip.plan.json")
plan_path.parent.mkdir(parents=True, exist_ok=True)
plan_path.write_text(dump_plan_json(planning.plan), encoding="utf-8")

# 3. Reload model-free and replay in a single verified pass
reloaded = load_plan_json(plan_path.read_text(encoding="utf-8"))
replay = replay_crop_plan(reloaded, source, Path("output/clip_16x9.mkv"))

# 4. Compare four paths on the same inspected presentation timeline
pts = planning.inspected.frame_pts_times
rate = planning.inspected.frame_rate
report = compare_crop_paths(
    reloaded,
    pts,
    source_duration_seconds=float(pts[-1] - pts[0] + 1 / rate),
    analysis_seconds=planning.analysis_seconds,
    planning_seconds=planning.planning_seconds,
    render_seconds=replay.render_seconds,
)
for shot in report.shots:
    print(shot.start_frame, shot.end_frame_exclusive, shot.reason)
    for path in shot.paths:
        print(path.label, path.retention, len(path.clipped), path.motion.travel)

# 5. Render a separate diagnostic view: center, best static, smoothed, selected.
render_comparison_video(reloaded, source, Path("output/clip_compare.mkv"), four_paths=True)
```

## Planning policies

- **Static only** is the default (`PlanningPolicy.STATIC_ONLY`). It uses the best aligned fixed crop for each shot, with no motion optimization.
- **Automatic** (`PlanningPolicy.AUTO`) starts with that same fixed crop. It selects a moving path only if it improves weighted face retention, adds no net clipped observations, and fully rescues a previously clipped track on at least two consecutive frames. Crop height stays fixed; motion never crosses a cut.
- **Strict automatic** (`policy=PlanningPolicy.AUTO, strict=True`) raises `SolverError` if the bounded search cannot complete and `InvalidCandidateError` if the returned path is invalid. Non-strict planning keeps the exact fixed crop and records the reason. A valid path that simply does not beat static stays fixed in either mode. Invalid input, plan validation, and replay errors are not recoverable through this fallback.

Automatic planning defaults to `DEFAULT_MOTION_PROFILE` (`grid-7s-v1`). Its speed ceiling is 1/7 crop height per second and its acceleration ceiling is 5 crop heights per second squared. A caller can pass a different named `MotionProfile`. Travel, velocity-change and acceleration-change penalties default to `1/100`, `1/1000` and `1/10000` respectively. Discrete row alignment and presentation times determine which moves actually fit the limits. A saved plan contains the applied rows; replay does not rerun detection or optimization.

## Optional composition for fixed crops

Pass `composition=True` to refine fixed shots after the selected planning policy runs. The refinement favors preserving the eyes' relative height in the source and leaving some clearance above the detected face box. That clearance is only a proxy: the detector does not measure hair, hats, or the top of the head.

The option uses eye points from the same face detection pass. It never crops away more of any observed face, starts motion, or changes the rows of an already moving shot. If the eyes are unusable or no legal placement improves the score, it keeps the original crop. The option is off by default.

```python
from facescope import compare_composition

planning = plan_video(source, model_path=model, policy=PlanningPolicy.AUTO, composition=True)
plan = planning.plan
for shot in compare_composition(plan):
    print(shot.start_frame, shot.end_frame_exclusive, shot.reason)

# Compare the policy baseline (left) with the selected crop (right).
render_comparison_video(plan, source, Path("output/composition_compare.mkv"), composition_pair=True)
```

Play the comparison at normal speed to judge eye placement and visible headroom, including close-ups and multi-person shots. Save and replay the selected plan as above; replay uses the recorded crop and does not need the detector or recompute composition.

## Optional composition for moving crops

Pass `refine_motion=True` with `PlanningPolicy.AUTO` to refine only shots that AUTO already chose to move. The option is off by default and independent of `composition=True`, which applies only to fixed shots. Both use eye points from the same detection pass.

A refined path must improve the composition score without reducing retention for any observed face. It must still pass AUTO's selection checks against the best fixed crop and stay within the configured speed and acceleration limits. Travel and jerk can increase even when these checks pass. If no valid improvement is found, the eyes are unusable, or the refinement reaches its work budget, the original AUTO path is kept. Internal refinement errors raise in strict mode; otherwise the original path is kept and the reason recorded.

```python
from facescope import compare_motion_refinement

planning = plan_video(source, model_path=model, policy=PlanningPolicy.AUTO, refine_motion=True)
plan = planning.plan
for shot in compare_motion_refinement(plan, planning.inspected):
    print(shot.start_frame, shot.end_frame_exclusive, shot.reason)
    print(shot.baseline_motion.travel, shot.selected_motion.travel)

# Original AUTO path on the left, selected path on the right.
render_comparison_video(plan, source, Path("output/motion_compare.mkv"), refinement_pair=True)
```

Save and replay the selected plan as above; replay uses the recorded rows without rerunning detection or refinement.

## Short review procedure

1. Use distinct short excerpts: a moving person whose face is clipped by **best static**, not merely by center crop, and a stationary dialogue control. Keep them separate from any excerpts used to tune a profile.
2. Compare best static and selected at normal speed. Confirm that the moving crop visibly rescues the face without unnecessary reframing and that stationary dialogue retains the exact fixed framing. Note the shot and frame ranges of objections.
3. Inspect the four-path diagnostic to check individual frames. Weighted retention uses only observed faces; it is absent for shots without observations. Clip counts count individual observations, not people. Travel is in aligned source rows, stationary ratio is the share of unchanged adjacent frame pairs, and peak speed, acceleration and jerk are normalized by crop height. Cuts contribute no motion, and too-short shots have no value for derivatives they cannot measure. Timing ratios are wall seconds per second of source footage. The smoothed tracker is an evaluation control, not a production policy.

## Checks

See [release checks](docs/RELEASE_CHECKS.md) for clean installs and the opt-in real-detector smoke.

```bash
uv build
uv run ruff check
uv run ruff format --check
uv run pyright
uv run pytest
```
