# FaceScope

FaceScope is a command-line tool and Python library that reframes narrow video
as widescreen without stretching it. It detects faces with CPU YuNet and chooses
one fixed vertical crop per shot, accounting for non-square source pixels. The
CLI converts a video in one command; the Python API can also save a crop plan
and replay it later without the model.

## Fixed center crop vs. FaceScope

[Download the 8-second comparison (MP4)](https://github.com/pinkroosterai/FaceScope/releases/download/demo-v1/center-vs-facescope.mp4) ·
[Upper-edge comparison still (PNG)](https://github.com/pinkroosterai/FaceScope/releases/download/demo-v1/upper-edge-comparison.png) ·
[Centered control still (PNG)](https://github.com/pinkroosterai/FaceScope/releases/download/demo-v1/centered-comparison.png)

The controlled demo uses two original, synthetic 4:3 shots. All panels use the
same source frames. The source panel shows YuNet's actual detected face box, a
dashed center crop and FaceScope's solid applied crop. The outputs use the same
640 × 360 crop size.

| Shot | Fixed center | FaceScope default |
| --- | --- | --- |
| Upper-edge subject | Row 60 clips the detected face box on all 96 frames. | Row 14 retains the entire detected box on all 96 frames. |
| Stationary centered control | Row 60 retains the entire detected box. | Same crop and result. |

This shows how a shot-aware fixed crop can help without adding camera motion.
The upper-edge source already cuts off the very top of the hair; no crop can
recover it. Face boxes aren't head outlines, and track labels and weights are not
identities or active-speaker predictions.

## Install

The verified baseline is Linux x86-64 with glibc, CPython 3.12–3.14 and Ubuntu
FFmpeg/FFprobe 6.1.1 on `PATH` with `libx264`. Other builds and platforms are
untested. No GPU is required.

Install from a built wheel or source distribution in a virtual environment:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python /absolute/path/to/facescope-0.1.0-py3-none-any.whl
```

Substitute `facescope-0.1.0.tar.gz` to install from the source distribution. If
starting from a checkout, run `uv build` to produce the two files in `dist/`.

For **planning**, download the pinned YuNet weights; FaceScope does not download
or bundle them. **Replay** does not need them.

```bash
mkdir -p models
curl -fsSL -o models/face_detection_yunet_2023mar.onnx \
  https://media.githubusercontent.com/media/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
printf '%s  %s\n' \
  8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4 \
  models/face_detection_yunet_2023mar.onnx | sha256sum --check
```

## Convert a 16:9 video from the terminal

After installing FaceScope and downloading the pinned model, activate the
virtual environment and convert a supported local Matroska video:

```bash
source .venv/bin/activate
facescope clip.mkv wide.mkv --model models/face_detection_yunet_2023mar.onnx
```

The command writes a verified 16:9 Matroska video without saving a crop plan.
Choose an unused output path in an existing writable directory on a filesystem
that supports hard links. FaceScope never overwrites an existing destination.
On success, stdout contains only the output path; progress and errors go to
stderr. Run `facescope --help` for inputs and exit statuses.

## Plan and render a 16:9 video in Python

```python
from pathlib import Path
from facescope import plan_video, replay_crop_plan

source = Path("clip.mkv")
model = Path("models/face_detection_yunet_2023mar.onnx")
planning = plan_video(source, model_path=model)
replay = replay_crop_plan(planning.plan, source, Path("clip-16x9.mkv"))
assert replay.verification is not None and replay.verification.passed
```

The default keeps the crop fixed within each detected shot and centers it when
no faces are detected. Opt in with `policy=PlanningPolicy.AUTO` to allow bounded
vertical movement when the candidate beats FaceScope's best static crop on face
retention and passes the motion and clipping checks. It does not always move.

## Supported media and limitations

- Use progressive, constant-frame-rate SDR Matroska (`.mkv`) with one moving
  video stream. Rotation, interlace, variable cadence and HDR are not supported.
  The target must not be narrower than the source's display aspect ratio.
- Planning and replay cap source/analysis/output rasters at 1920 pixels per side
  and 2,073,600 pixels total, video at 180,000 decoded frames, and each FFprobe
  metadata response at 96 MiB. Decoded pixels are streamed; timing and face
  evidence can still grow with video length. These are not runtime or memory
  guarantees.
- Detection and cut boundaries can be wrong or missing. FaceScope cannot
  recover pixels outside the source or guarantee that all faces fit the crop.
  Inspect the result, especially with groups and missed cuts.
- Replay re-encodes the video and copies supported non-video streams. Default
  verification checks frame timing, crop alignment through decoded luma, and
  copied-stream payload and timing. It does not fix pre-existing lip sync or
  guarantee visual composition.
- Use trusted local files. Python replay may overwrite an existing destination **after
  successful verification**; it rejects the source itself as the destination.
  Saved plans include source fingerprints, timing and face-derived geometry.

See the [CLI and Python usage guide](docs/USAGE.md),
[developer and release checks](docs/RELEASE_CHECKS.md), and
[third-party and model notices](LICENSES.md). FaceScope itself is available under
[the MIT license](LICENSE).
