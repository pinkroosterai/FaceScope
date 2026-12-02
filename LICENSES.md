# Dependency and Asset Licenses

Every runtime, build, and development dependency (and model weight artifact) must use a GPL-compatible or permissive license.

## Runtime Dependencies

| Package | Version | Role | License | Wheel / Notice Audit |
| --- | --- | --- | --- | --- |
| `opencv-python-headless` | `5.1.0.95` | CPU resize & `FaceDetectorYN` YuNet inference | Apache-2.0 (OpenCV) / MIT (packaging) | Audited `LICENSE-3RD-PARTY.txt`: LGPL-2.1/3.0 FFmpeg libs, BSD (`libvpx`, `libdav1d`, `libopus`, `librav1e`, `libwebp`, `libvorbis`, `libtheora`), MPL-2.0 (`libsrt`), zlib/libpng/libjpeg/freetype/fontconfig |
| `numpy` | `2.5.5` | Frame array & numerical processing | BSD-3-Clause (with 0BSD, MIT, Zlib, CC0-1.0 components) | Audited `numpy-2.5.5.dist-info/licenses/` |
| `scenedetect-headless` | `0.7.3` | Adaptive shot-boundary detection | BSD-3-Clause | Transitive: `click==8.5.1` (BSD-3-Clause), `platformdirs==4.14.9` (MIT), `tqdm==4.70.1` (MPL-2.0 AND MIT) |

## Model Weights (Not Bundled; Provisioned Locally in `models/`)

| Artifact | License | Size | SHA-256 | Provenance |
| --- | --- | --- | --- | --- |
| `face_detection_yunet_2023mar.onnx` | [MIT notice](https://raw.githubusercontent.com/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/LICENSE), © 2020 Shiqi Yu | 232,589 bytes | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | [OpenCV Zoo, commit `f12e127`](https://media.githubusercontent.com/media/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/face_detection_yunet_2023mar.onnx) |

## Build and Development Dependencies

| Package | Role | License | Notes |
| --- | --- | --- | --- |
| `hatchling` | PEP 517 build backend | MIT | Declared in `pyproject.toml` `[build-system]` |
| `pytest` | Test runner (`dev` group) | MIT | Unit and fixture tests |
| `ruff` | Linter and formatter (`dev` group) | MIT | Style, imports, and static checks |
| `pyright` | Strict static type checker (`dev` group) | MIT | Strict type checking across `src` and `tests` |
