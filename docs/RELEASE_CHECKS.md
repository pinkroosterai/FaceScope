# Installed release checks

Use this opt-in check to verify a wheel or source distribution with the real CPU
YuNet detector. It requires no checkout dependencies at runtime and does not run
as part of default `pytest`. An omitted or skipped smoke is not a pass.

## Verified baseline

The first release targets Linux x86-64 on glibc with CPython 3.12, 3.13 or 3.14.
The checks use FFmpeg and FFprobe 6.1.1 from Ubuntu, including FFV1 decoding and
encoding and libx264 encoding, and the `sendcmd`, `crop`, `scale`, `setsar` and
`settb` filters. Other builds and platforms are untested. The runtime dependencies
resolved to NumPy 2.5.5, OpenCV headless 5.1.0.95 and PySceneDetect headless 0.7.3.

## Work on the source checkout

Run `uv sync --locked`, then `uv run ruff check`, `uv run ruff format --check`,
`uv run pyright`, and `uv run pytest`. The default tests use small fixtures;
keep long media conversions and real-model checks out of that loop. A change to
timing, crop geometry, or replay should include an independently observable
picture or timestamp expectation, not only a saved-plan snapshot.

## Build and provision

From the source root, run `uv build` and record the paths and hashes of the two
artifacts. Copy `tests/smoke_installed.py` and `tests/smoke_cli_installed.py` to a
separate working directory. Use
that working directory for the following commands. Assets are fetched explicitly;
FaceScope does not download them during planning or replay.

```bash
curl --fail --location --output portrait.png \
  https://raw.githubusercontent.com/scikit-image/scikit-image/e8a42ba85aaf5fd9322ef9ca51bc21063b22fcae/skimage/data/astronaut.png
curl --fail --location --output yunet.onnx \
  https://media.githubusercontent.com/media/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
sha256sum portrait.png yunet.onnx
```

Expected SHA-256 values:

| Asset | SHA-256 |
| --- | --- |
| `portrait.png` | `88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5` |
| `yunet.onnx` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |

Portrait credit: NASA / Eileen Collins (S99-00858), sourced from
[scikit-image's pinned test image](https://github.com/scikit-image/scikit-image/blob/e8a42ba85aaf5fd9322ef9ca51bc21063b22fcae/skimage/data/_fetchers.py),
whose documentation identifies it as public domain. The check uses it only as a
technical fixture; it does not imply NASA or Collins's endorsement. See
[NASA's imagery guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/)
and [third-party notices](../LICENSES.md). Neither asset is bundled.

## Verify each artifact independently

Set `WHEEL` and `SDIST` to absolute paths. Run with a fresh environment for
**each** artifact and Python minor. For example, on Python 3.12:

```bash
uv venv --python 3.12 wheel-312
uv pip install --python wheel-312/bin/python "$WHEEL"
wheel-312/bin/python -I smoke_installed.py --portrait portrait.png --model yunet.onnx

uv venv --python 3.12 sdist-312
uv pip install --python sdist-312/bin/python "$SDIST"
sdist-312/bin/python -I smoke_installed.py --portrait portrait.png --model yunet.onnx
```

Repeat with 3.13 and 3.14. Record the Python and FFmpeg versions, `uv pip freeze`
for each environment, artifact hashes and smoke output. A pass requires evidence
near the visible upper face, the expected crop retention, and successful default
verification of a replay loaded from JSON after removing the temporary model.
The smoke also checks errors for missing media tools and for missing or incorrect
weights. It exits nonzero on any failure.

## Verify the installed CLI without networking

After provisioning, run the following from the separate working directory, with
networking disabled. This Linux example uses a fresh network namespace; use a
network-disabled container or VM if your host does not allow `unshare -Urn`.
Repeat `ENV` for each of the six independent installs (`wheel-312`, `sdist-312`,
and their 3.13 and 3.14 equivalents).

```bash
ENV=wheel-312
unshare -Urn "$ENV/bin/python" -I smoke_cli_installed.py \
  --command "$ENV/bin/facescope" --portrait portrait.png --model yunet.onnx
```

The check runs the installed entry point with pipes and a pseudo-terminal. It
checks plain help without tools, bad arguments, missing tools, Ctrl-C and a
closed stdout pipe. The short conversion uses non-square source pixels and the
pinned weights. A pass requires the expected 16:9 square-pixel geometry, an
upper-face crop rather than the center crop, and unchanged audio payload and
packet timing. Record the output separately from the library smoke. Do not
count a skipped or network-enabled run as an offline pass.

## Opt-in long-video benchmark

Run this on Linux from the source checkout, only with approval for full-length
processing. First smoke the same path on a short excerpt. Use the pinned YuNet
weights and a new output under `work/`. For release acceptance, run both a
250,000-frame input at 24 fps (~2h54m) and a separate >3h input (e.g. 264,000
frames at 24 fps, 3h03m20s). Record the input hash, raster/SAR, codec and copied
streams, cadence and scene/face density; include at least one realistic
cut/face workload and note if it does not exercise moving crops. Use the same
source, policy and software when comparing versions.

```bash
uv run python tests/benchmark_long_video.py SOURCE.mkv \
  models/face_detection_yunet_2023mar.onnx work/new-output.mkv auto FRAME_COUNT
```

The runner rejects mismatched frame counts, holds the plan through verified
replay, and reports elapsed time, memory, retained evidence/motion entries and
temporary spill/schedule sizes as JSON. Record the host, CPU, commit, and
whether the source is synthetic. The memory gate is <500,000,000 bytes for the
peak **sampled concurrent sum** of worker and descendant RSS, including
FFmpeg/FFprobe. Component peaks are reported separately and need not coincide.
Samples use Linux `/proc` at about 20 ms intervals, sum shared pages in each
process's RSS, and can miss brief peaks or short-lived/buffered file writes.
Spill/schedule sizes exclude encoded output and represent observed temporary
storage, not a byte-accurate disk audit. Use local disk with adequate space.
A short smoke or low-complexity run is not evidence that every three-hour
input fits in memory. Report budget misses as failures even if replay verifies.
