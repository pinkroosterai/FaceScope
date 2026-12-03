# FaceScope

**Reframe narrow video to widescreen without stretching it.** FaceScope uses
face detections to choose where to crop each shot instead of cropping every shot
through the center. It runs locally on CPU, accounts for non-square source
pixels, and verifies the output before writing it to its final path.

[Quickstart](#install) · [Python API](#use-from-python) ·
[Supported media](#supported-media-and-limitations) · [MIT license](LICENSE)

## Fixed center crop vs. FaceScope

https://github.com/user-attachments/assets/1a03e1df-6696-4799-b2c7-ff49b0c28453

*8 seconds, no audio. The left panel shows the source and both crop outlines;
the right panels show each output in sync with the source.*

Both outputs use the same frames and the same 640 × 360 crop. In the first shot,
the center crop cuts into the detected face box on all 96 frames. FaceScope moves
that shot's crop up and keeps the full box in frame, without moving the crop
during the shot. In the second shot, the subject is centered, so the two crops
match. These are synthetic examples; the box measures what the detector sees, not
the entire head. Neither crop can recover hair already cut off by the source.

<details>
<summary>View the annotated still and download the demo</summary>

![Upper-edge shot: the source shows two crop outlines. The fixed center crop cuts through the detected face box; the FaceScope crop retains it.](https://github.com/user-attachments/assets/b961e569-d6b7-4961-85e4-da7263c4f385)

[MP4 download](https://github.com/pinkroosterai/FaceScope/releases/download/demo-v1/center-vs-facescope.mp4) ·
[Upper-edge still (PNG)](https://github.com/pinkroosterai/FaceScope/releases/download/demo-v1/upper-edge-comparison.png) ·
[Centered control still (PNG)](https://github.com/pinkroosterai/FaceScope/releases/download/demo-v1/centered-comparison.png)

</details>

## Install

You need [uv](https://docs.astral.sh/uv/), CPython 3.12–3.14, and `ffmpeg` and
`ffprobe` on `PATH`. The tested baseline is Linux x86-64 with glibc and Ubuntu
FFmpeg 6.1.1 with `libx264`.

**1. Install FaceScope from [PyPI](https://pypi.org/project/facescope/0.2.0/).**

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python 'facescope==0.2.0'
```

To install from source instead, clone the `v0.2.0` tag, run `uv build` from the
repository root, and pass `dist/facescope-0.2.0-py3-none-any.whl` to `uv pip install`
in place of `facescope==0.2.0`. You can also install a wheel or source distribution
from the [GitHub Release](https://github.com/pinkroosterai/FaceScope/releases/tag/v0.2.0)
the same way.

**2. Download and verify the pinned YuNet weights.** The model is not bundled or
fetched automatically.

```bash
mkdir -p models
curl -fsSL -o models/face_detection_yunet_2023mar.onnx \
  https://media.githubusercontent.com/media/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
printf '%s  %s\n' \
  8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4 \
  models/face_detection_yunet_2023mar.onnx | sha256sum --check
```

**3. Convert a clip.** Replace `clip.mkv` with your source. Pick a new output
name in an existing writable directory on a filesystem that supports hard links.

```bash
.venv/bin/facescope clip.mkv wide.mkv --model models/face_detection_yunet_2023mar.onnx
```

The CLI produces a verified 16:9 Matroska file without saving a crop plan. It
never overwrites a destination. On success it prints only the output path to
stdout; progress and errors go to stderr. Run `facescope --help` for details.

## Use from Python

Use the library when you want to inspect a plan, change how a shot is framed,
or save the plan and replay it later on the same input without the detector.

```python
from pathlib import Path
from facescope import plan_video, replay_crop_plan

source = Path("clip.mkv")
model = Path("models/face_detection_yunet_2023mar.onnx")
planning = plan_video(source, model_path=model)
replay = replay_crop_plan(planning.plan, source, Path("clip-16x9.mkv"))
assert replay.verification is not None and replay.verification.passed
```

By default, the crop is fixed within each detected shot and centered when no
faces are detected. The Python API can also [save plans and opt into bounded crop
movement](docs/USAGE.md). Unlike the CLI, Python replay can replace an existing
destination after successful verification.

Use [`probe_media`](docs/USAGE.md#scan-before-planning) to screen inputs before
planning. The library exposes [progress and cancellation](docs/USAGE.md#progress-and-cancellation)
and [shot review and center overrides](docs/USAGE.md#reviewing-a-crop-plan).
If your application decodes and filters video itself, use the
[frame-fed crop export](docs/USAGE.md#plan-a-cleaned-clip-for-an-external-renderer)
to plan on the exact cleaned frames. The external renderer owns output timing,
muxing, and verification of filtered video.

## Supported media and limitations

- **Input:** trusted local MKV, or MP4/AVI if all streams can be stream-copied
  and verified in a temporary MKV. Use progressive, constant-frame-rate SDR
  video with one moving video stream. Rotation, interlace, variable cadence,
  and HDR are not supported. The target must not be narrower than the active
  display aspect ratio. Side-bar detection is opt-in; see
  [normalization and tags](docs/USAGE.md#input-normalization-and-output-tags).
- **Limits:** 1,920 pixels per side and 2,073,600 pixels per frame for source,
  analysis, and output. There is no default frame-count cap; Python callers can
  set `max_frames`. Decoded pixels are streamed, but timing, retained plan data,
  and temporary disk use can grow with video length. See [long inputs](docs/USAGE.md#long-inputs).
- **Framing:** missed detections and cuts can affect the result. FaceScope does
  not identify people or infer who is speaking, and not every group fits into a
  widescreen crop. Review the output before using it.
- **Verification:** FaceScope re-encodes the video and copies supported non-video
  streams. Default checks cover frame timing, crop alignment through decoded
  luma, and copied-stream payload and timing. They do not repair existing A/V
  sync issues. Saved plans contain source fingerprints and face-derived geometry.

## Documentation and development

- [Usage and troubleshooting](docs/USAGE.md) — CLI errors, save-and-replay,
  framing policies, and diagnostic previews.
- [Development and release checks](docs/RELEASE_CHECKS.md) — local tests, builds,
  and real-model checks for installed artifacts.
- [MIT license](LICENSE) and [third-party and model notices](LICENSES.md).
