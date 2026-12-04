# FaceScope usage

## Alternative installs

The [quickstart](../README.md#quickstart) installs from PyPI. To install from
source instead, clone the `v0.2.0` tag and run `uv build` from the repository
root. In the quickstart’s `uv pip install` command, replace `'facescope==0.2.0'`
with the path to `dist/facescope-0.2.0-py3-none-any.whl`. You can also pass the
path to a wheel or source distribution from the
[GitHub release](https://github.com/pinkroosterai/FaceScope/releases/tag/v0.2.0).
Follow the same model setup steps for all installation methods.

## Command-line conversion

Follow the [installation and model setup](../README.md#quickstart), then put the
virtual environment's `bin` directory on `PATH`. With FFmpeg and FFprobe on
`PATH`, run:

```bash
facescope clip.mkv wide.mkv --model models/face_detection_yunet_2023mar.onnx
```

Use a supported local MKV, MP4 or AVI source and the pinned model. The command uses
static, shot-aware framing and square-pixel 16:9 output. It does not save a crop
plan or fetch weights. The destination must be a new name in an existing writable
local directory whose filesystem supports hard links. Existing files, symlinks
and source aliases are not replaced, even if a file appears during conversion.

On success, stdout contains only the supplied destination path, followed by a
newline. Stage updates and diagnostics go to stderr. Status `0` means success
(or explicit `--help`); `2` means invalid arguments; `1` means failure. Ctrl-C
interrupts the command (typically shell status `130` on Linux). If Ctrl-C or a
closed stdout pipe occurs after publication, check the destination: the verified
output is not rolled back.

| If the command reports… | What to do |
| --- | --- |
| Missing media tools or capabilities | Check that `ffmpeg` and `ffprobe` are on `PATH` and match the [verified baseline](RELEASE_CHECKS.md#verified-baseline). |
| An unreadable or mismatched model | Check `--model` and verify the checksum in the setup instructions. |
| A source or verification error | Check the tool versions, source readability and [supported media limits](../README.md#supported-media-and-limitations). Do not use an unverified output. |
| An unusable or occupied destination | Pick an unused name and check the parent directory's permissions, available space and hard-link support. |

## Fixed headroom profile

Pass `--static-headroom` to opt into preserving more of the visible head. The
crop stays fixed within each detected shot. This profile uses the same face
observations as the default planner. It estimates the crown when it has eye
evidence; it does not detect hair or hats directly, recover anything outside
the source, or add padding. Default framing is unchanged.

For saved plans and per-shot decisions, use the Python API:

```python
from facescope import dump_plan_json, plan_video, review_headroom

plan = plan_video("clip.mkv", model_path="models/face_detection_yunet_2023mar.onnx",
                  static_headroom=True).plan
for decision in review_headroom(plan):
    if not decision.face_feasible or decision.head_feasible is False:
        print(decision.shot_start, decision.baseline_top, decision.selected_top,
              decision.selected)
saved = dump_plan_json(plan)
```

`review_headroom` compares the applied row with the old static composition
row. It reports whether each kind of protection fits on the aligned grid and
separates face loss, eye evidence, estimated head loss and soft clearance.
`head_feasible=None` means that no head estimate was available. This profile
cannot be combined with `composition=True` or `PlanningPolicy.AUTO`. A saved
plan can be loaded and replayed without running face detection again.

## Python library

Use `plan_video` and `replay_crop_plan` for
normal conversions; use `inspect_mkv_source` to check a native MKV independently.
The exported geometry, solver evidence, and diagnostic helpers are lower-level
building blocks, not necessary to integrate the library.

## Scan before planning

```python
from facescope import ProbeStatus, probe_media

scan = probe_media("episode.mkv", processed_tag="WIDESCREENARR_PROCESSED")
if scan.status == ProbeStatus.ALREADY_PROCESSED:
    print("Already processed")
```

The verdict is a standalone screening hint, not a promise that `plan_video` will accept
the file. `MediaProbeResult` keeps the observed stream inventory, SAR/DAR, duration and
rates, bitmap subtitle codecs, and timing hints separate from the verdict. Missing
values and an inconclusive timing sample can be `None`. `REMUX_NEEDED` identifies an
MP4 or AVI candidate; it does not remux the source or guarantee that stream copy works.
The processed marker is a case-insensitive container tag key with value `1`; pass
`REMASTERARR_PROCESSED` to look for RemasterArr's marker instead.

A pillarbox hint requires four of five short samples to agree on a chroma-aligned
stored-pixel crop with near-symmetric side bars. Use `sample_pillarbox=False` to skip
that sampling. The fingerprint hashes the file size and the first and last 64 KiB for
batch scanning; replay still uses the full source hash and strict validation.

## Input normalization and output tags

FaceScope handles compatible MP4 and AVI by verifying a temporary, stream-copied
MKV. It repeats normalization at replay and checks the result against the
original file, not just against the temporary copy. It rejects combinations
that cannot preserve the stream inventory, payloads, chapters, or presentation
timing (for example, when a remux loses audio priming information). It does not
drop uncopyable streams or transcode them to make a source pass. The original
is not modified.

Pass `--detect-pillarbox` (Python: `plan_video(..., detect_pillarbox=True)`)
to apply the conservative sampled side-bar crop. Without agreement it keeps
the full source width. With agreement it binds the active columns to the
plan in original stored pixels; replay does not rerun detection.

Use `--processed-tag REMASTERARR_PROCESSED` (Python:
`replay_crop_plan(..., processed_tag="REMASTERARR_PROCESSED")`) to write and
verify that container tag with value `1`. The key must start with an ASCII
letter and have at most 64 ASCII letters, digits or underscores. FaceScope
adds no processed tag unless requested; input metadata is still copied.

## What output verification checks

FaceScope re-encodes the video and copies supported non-video streams. Default
checks cover frame timing, crop alignment through decoded luma, and the payload
and timing of copied streams. They do not repair existing A/V sync issues or
judge whether the framing looks right.

## Reviewing a crop plan

Saved plans contain source fingerprints and face-derived geometry.

`shot.review()` reports evidence about the **applied** crop, including saved
motion or composition. It is not an approval decision:

- `no_faces_detected`: the plan records a no-face outcome. A legacy shot
  with no saved boxes and no known no-face outcome instead has
  `evidence_available=False` and no flags.
- `multiple_faces_cropped`: at least one box crosses the crop on a frame
  with two or more saved face tracks.
- `low_detection_score`: at least one saved detector score is below 0.70.
- `edge_clipping_risk`: at least one saved box crosses an edge or is within
  two display pixels of it.

The flags describe retained evidence, which may be sampled on long shots;
they do not guarantee that all faces were observed. Thresholds are
heuristics, not calibrated detection probabilities.

`render_review_stills(plan, source)` returns at most 12 annotated BGR images,
longest flagged shots first (ties use shot order). Each still shows the
applied and center crops alongside available face boxes. It shows the first
frame with actual clipping, otherwise the first low-score or edge-risk
frame, in that order. No-face shots use the midpoint.

```python
from facescope import render_review_stills, replay_crop_plan

stills = render_review_stills(plan, source)
# After review, center only the first shot (indices are zero-based).
centered = plan.with_center_crop_override([0])
replay_crop_plan(centered, source, "center-reviewed.mkv")
```

Omit the indices to center every shot. The override preserves the source
binding and saved observations, clears the selected shots' motion and
composition placements, and recomputes clipping evidence. Unselected
shots are unchanged. Neither the override nor replay reruns detection.

## Progress and cancellation

`probe_media`, `plan_video`, and `replay_crop_plan` accept `progress=callback` and
`cancel=predicate` as optional keyword arguments. The callback receives a `ProgressEvent`
with its stage and, when available, frame counters. Stage transitions are immediate;
updates within a stage are spaced by at least 500 ms. A true cancellation predicate
raises `CancelledError`, reaps active media processes, and prevents publication of a
partial replay. Python work checks cooperatively; a caller-supplied detector or a
solver call cannot be interrupted mid-call. Keep both hooks fast and non-blocking.

## Long inputs

`inspect_mkv_source`, `plan_video`, and `replay_crop_plan` accept an optional
positive `max_frames`. There is no default decoded-frame limit. Inspection
stops on the first frame over the limit; replay also rejects an oversized plan
before encoding. Unset does not mean unlimited RAM or disk.

Planning spills detections to a temporary file (1 MiB per frame record, 4 GiB
total). Shots through 3,600 frames retain their normal evidence. For longer
shots, planning considers the first frame with qualifying detections from each
of 128 equal-duration bins. The shot keeps its real boundaries and one fixed
crop; AUTO records `analysis_window_exceeded` instead of trying motion. Sampled
evidence can miss brief changes. The lower-level `analyze_video` still returns
all its observations in memory. A custom cutter can retain its own frame data;
FaceScope cannot bound that caller's memory.

Frame and packet probe records stream individually (1 MiB per record); small
inventory probes retain a 96 MiB capture ceiling. Timestamps, retained plan
evidence and motion paths can still grow with the input. FFmpeg can also retain
the crop command schedule internally. See [release checks](RELEASE_CHECKS.md#opt-in-long-video-benchmark)
for the measurement protocol.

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

Full-width plans use schema 4; plans with detected active columns use schema 5.
Loading validates both schemas but does not authenticate the evidence or check
the source. Replay checks the original source bytes and stream/geometry before
encoding. Re-encoding or externally remuxing a source changes its fingerprint:
make a fresh plan. In a plan,
`shot.crop` is the best-static baseline and `plan.crop_at_frame(i)` gives the
actual applied rectangle, including any optional adjustments.

## Plan a cleaned clip for an external renderer

Use `plan_frames()` when your application owns decoding, cleanup, and rendering. Feed
presentation-ordered `uint8` BGR arrays shaped `(height, width, 3)` from **the same
post-cleanup clip** you will render. The adapter verifies that the cleaned clip is
progressive CFR, has one fixed raster and pixel format (`yuv420p`, `yuv422p`, or
`yuv444p`), and has known rational sample aspect ratio (SAR), frame rate, and exact
frame count. FaceScope checks array type, shape, and count; BGR arrays don't carry
proof of the source clock or chroma alignment. The caller owns the frame iterator.

```python
from facescope import dump_crop_export_json, load_crop_export_json, plan_frames

# Build both bindings with the application's adapter. A PlanningClip combines
# original source SHA-256 + byte size, selected stream identity, resolved graph
# SHA-256, and the cleaned clip's raster, format, SAR, rate, and frame count.
plan = plan_frames(bgr_frames, clip=planning_clip, model_path="models/face_detection_yunet_2023mar.onnx")
contract = dump_crop_export_json(plan.export_static())
export = load_crop_export_json(contract, expected_clip=current_render_clip)
```

Include resolved filter settings and influencing tool/plugin versions in the graph
digest. Recompute the expected binding for the actual render graph, not from the
saved export. On a mismatch, discard the export and replan. Review decisions are
available via `shot.review()`; `plan.with_center_crop_override([0])` produces a new
plan for the same clip and leaves other shots unchanged.

The version 1 handoff is not a native replay plan. Its spans cover the cleaned clip
without gaps, use zero-based half-open frame ranges, and describe aligned stored-pixel
rectangles. For example, VapourSynth can apply a span using `CropAbs` selected by
`FrameEval`'s cleaned frame index, then scale to the declared output width and height
and set SAR to 1:1 explicitly. Apply no original-frame index mapping or additional
border offsets. This handoff is static only; in-shot movement and composition are not
exported. Native file replay still supports its existing moving and composed crops.

The host application owns muxing, timestamps, and verification of its filtered
output. Standalone luma verification compares against the unfiltered source and
is not the acceptance test for a restoration graph. Planning and rendering may
traverse that graph separately even with one final encode and no full-length
intermediate file.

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
when appropriate. With default verification enabled, Python replay replaces an existing
destination after verification; use a new output path if you need to keep it.

Verification compares picture geometry, color tags, frame timing and decoded
luma against the plan, plus copied stream payloads and packet timing. It does
not establish pixel equivalence, validate all metadata, or repair source A/V
sync. Inspect the result when subtle framing or sync matters.
