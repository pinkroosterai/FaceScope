# Python usage

Start with the [install and quickstart](../README.md). FaceScope is a library,
not a command-line application. Use `plan_video` and `replay_crop_plan` for
normal conversions; use `inspect_mkv_source` to check a source independently.
The exported geometry, solver evidence, and diagnostic helpers are lower-level
building blocks, not necessary to integrate the library.

## Save and replay without the detector

```python
from pathlib import Path
from facescope import dump_plan_json, load_plan_json, plan_video, replay_crop_plan

source = Path("clip.mkv")
model = Path("models/face_detection_yunet_2023mar.onnx")
plan_file = Path("clip.plan.json")
planning = plan_video(source, model_path=model)
plan_file.write_text(dump_plan_json(planning.plan), encoding="utf-8")

# Later, on the same input bytes, with FFmpeg but no model:
plan = load_plan_json(plan_file.read_text(encoding="utf-8"))
replay = replay_crop_plan(plan, source, Path("clip-16x9.mkv"))
```

A plan uses schema version 4. Loading validates the schema and rejects other
versions; it does not authenticate the evidence or check the source. Replay
checks the source bytes and stream/geometry before encoding. Re-encoding or
remuxing a source changes the fingerprint: make a fresh plan. In a plan,
`shot.crop` is the best-static baseline and `plan.crop_at_frame(i)` gives the
actual applied rectangle, including any optional adjustments.

## Choose a policy and inspect results

- **Static** (default) holds one aligned crop per detected shot. A shot without
  detections centers the crop. When not all detected boxes fit, the scores favor
  face area, track persistence and detector confidence, not identity or speech.
- **`PlanningPolicy.AUTO`** considers a bounded moving path against the same
  best static crop. It must improve weighted retention, add no net clipped
  observations, and fully rescue a previously clipped track for at least two
  consecutive frames. Movement never crosses a detected cut. `strict=True`
  surfaces solver or candidate errors instead of falling back to static; a
  valid candidate that cannot beat the static crop still stays fixed.
- **`composition=True`** is optional for fixed shots. It uses eye positions and
  face-box clearance; it does not move inside a shot or reduce observed face
  retention. It cannot infer hair or hat margins.
- **`refine_motion=True`** is optional for moving shots that AUTO already chose.
  It adjusts composition without reducing retention of any detected face and
  still checks AUTO's acceptance and motion bounds. Travel or jerk can increase.

Use `render_comparison_video(plan, source, destination)` for a diagnostic
preview. `four_paths=True` includes center, best static, a smoothed evaluation
control, and selected. Check normal-speed playback as well as still frames;
judge AUTO against best static, not just against center. Metrics describe
observations, not the faces the detector missed. The preview is silent and is
not a substitute for verified replay.

## Troubleshooting

| Error or symptom | What to check |
| --- | --- |
| `InspectionError` | Both `ffmpeg` and `ffprobe` must be on `PATH`. Check that the input meets the documented raster, cadence, color, and stream limits. Changing the file extension is not a conversion. |
| `AnalysisError` during model setup | Use the pinned YuNet weights and verify the checksum; no automatic download occurs. |
| `PlanVersionError` | Replan with the version of FaceScope you will use for replay. |
| `SourceMismatchError` | Pass the same input bytes used for planning, not a remuxed or replaced file. |
| `RenderError` or `VerificationError` | Check the tool capabilities and exception detail. With default verification, an unverified candidate does not replace the destination. |
| Unexpected headroom or missing faces | Inspect the overlay. A detector box is not a head outline, and shots with no detections fall back to center. |

Keep source files unchanged during processing. Use trusted local files and plans;
FaceScope is not a sandbox for arbitrary uploads. Planning and replay are local,
but JSON plans retain face-box and optional eye geometry, frame timing, and a
source digest. Diagnostic media can expose recognizable faces. Share them only
when appropriate. With default verification enabled, replay replaces an existing
destination after verification; use a new output path if you need to keep it.

Verification compares picture geometry, color tags, frame timing and decoded
luma against the plan, plus copied stream payloads and packet timing. It does
not establish pixel equivalence, validate all metadata, or repair source A/V
sync. Inspect the result when subtle framing or sync matters.
