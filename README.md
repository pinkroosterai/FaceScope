<div align="center">

# FaceScope

**Reframe narrow video to widescreen without stretching it.**

[![PyPI](https://img.shields.io/pypi/v/facescope)](https://pypi.org/project/facescope/)
[![Python 3.12–3.14](https://img.shields.io/badge/Python-3.12%20%7C%203.13%20%7C%203.14-3776AB)](docs/RELEASE_CHECKS.md#verified-baseline)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[Before and after](#before-and-after) · [Quickstart](#quickstart) · [Python API](#python-api) · [Supported media](#supported-media-and-limitations)

</div>

## Before and after

[![At 0:09, the fixed center crop on the left cuts off Buster Keaton’s face at the top. FaceScope on the right keeps his face in frame.][demo-still]][demo-video]

**At 0:09, the center crop cuts off Keaton’s face.** FaceScope shifts the crop up
and holds it there for the whole shot. Both sides use the same source frames and
the same 640 × 360 crop size.

[Download the side-by-side video][demo-video] (MP4, 10 seconds, no audio).
Footage: [*The General* (1926), Buster Keaton and Clyde Bruckman](https://archive.org/details/The_General_Buster_Keaton),
from the edition listed as public domain by the Internet Archive.

[demo-video]: https://github.com/pinkroosterai/FaceScope/releases/download/demo-v2/center-vs-facescope-the-general.mp4
[demo-still]: https://github.com/pinkroosterai/FaceScope/releases/download/demo-v2/preview.png

FaceScope uses face detections to choose where to crop each shot. By default,
it holds the crop steady within a shot and falls back to the center when no faces
are detected. It runs locally on CPU, accounts for non-square source pixels, and
verifies the rendered file before publishing it to the destination path.

## Quickstart

You’ll need [uv](https://docs.astral.sh/uv/), CPython 3.12–3.14, and `ffmpeg`
and `ffprobe` on `PATH`. The [tested baseline](docs/RELEASE_CHECKS.md#verified-baseline)
is Linux x86-64 with glibc and Ubuntu FFmpeg 6.1.1 with `libx264`.

### 1. Install FaceScope

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python 'facescope==0.2.0'
```

### 2. Download and verify YuNet

The model is not bundled or downloaded automatically.

```bash
mkdir -p models
curl -fsSL -o models/face_detection_yunet_2023mar.onnx \
  https://media.githubusercontent.com/media/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
printf '%s  %s\n' \
  8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4 \
  models/face_detection_yunet_2023mar.onnx | sha256sum --check
```

### 3. Convert a clip

Replace `clip.mkv` with your source. Pick a new output name in an existing,
writable directory on a filesystem that supports hard links.

```bash
.venv/bin/facescope clip.mkv wide.mkv --model models/face_detection_yunet_2023mar.onnx
```

You get a verified, square-pixel 16:9 Matroska file. The CLI prints the output
path to stdout and sends progress and errors to stderr. It never overwrites an
existing destination. See the [CLI usage guide](docs/USAGE.md#command-line-conversion)
for troubleshooting, or run `.venv/bin/facescope --help` for options.

## Python API

Use the library when you want to inspect or adjust a crop before rendering, or
save a plan and replay it on the same input without running face detection again.

```python
from pathlib import Path

from facescope import plan_video, replay_crop_plan

source = Path("clip.mkv")
model = Path("models/face_detection_yunet_2023mar.onnx")
plan = plan_video(source, model_path=model).plan

# Inspect the plan or override individual shots before replaying it.
replay = replay_crop_plan(plan, source, Path("wide.mkv"))
assert replay.verification is not None and replay.verification.passed
```

See the usage guide for [shot review and crop overrides](docs/USAGE.md#reviewing-a-crop-plan),
[saving and replaying plans](docs/USAGE.md#save-and-replay-without-the-detector),
and [exporting crops for your own renderer](docs/USAGE.md#plan-a-cleaned-clip-for-an-external-renderer).
Unlike the CLI, Python replay can replace an existing destination after successful verification.

## Supported media and limitations

- **Input:** Trusted local MKV, or MP4/AVI if all streams can be copied into a
  temporary MKV without loss. Use progressive, constant-frame-rate SDR video
  with one moving video stream. Rotation, interlace, variable cadence, and HDR
  are not supported.
- **Dimensions:** Up to 1,920 pixels per side and 2,073,600 pixels per frame for
  source, analysis, and output. The target aspect ratio cannot be narrower than
  the active picture’s display aspect ratio. Side-bar detection is opt-in.
- **Framing:** Missed faces or shot cuts can affect the crop, and not every group
  fits. FaceScope does not identify people or infer who is speaking. Review the
  framing even when the file passes verification.

## Docs and development

- [Usage guide](docs/USAGE.md) — [alternative installs](docs/USAGE.md#alternative-installs), CLI troubleshooting, and Python examples.
- [Development and release checks](docs/RELEASE_CHECKS.md) — tests, builds, and installed-artifact checks.
- [MIT license](LICENSE) and [third-party and model notices](LICENSES.md).
