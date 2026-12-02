"""Offline CPU cut detection, face detection, coordinate inversion, and shot-local tracking."""

from __future__ import annotations

import hashlib
import math
import os
import pickle
import shutil
import tempfile
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import Final, Protocol, cast

import cv2
import numpy as np
from numpy.typing import NDArray
from scenedetect import AdaptiveDetector, FrameTimecode  # pyright: ignore[reportMissingTypeStubs]

from facescope._limits import check_media_raster
from facescope._media import media_pipe
from facescope.errors import AnalysisError
from facescope.inspection import InspectedSource
from facescope.plan import SourceGeometry
from facescope.planner import FaceObservation
from facescope.progress import ExecutionControl, ProgressEvent, ProgressStage

YUNET_MODEL_FILENAME: Final[str] = "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_SHA256: Final[str] = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
YUNET_MODEL_PROVENANCE: Final[str] = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
    "f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)


@dataclass(frozen=True, slots=True)
class AnalysisTransform:
    """Invertible mapping between display coordinates and resized/padded analysis canvas."""

    canvas_width: int
    canvas_height: int
    resized_width: int
    resized_height: int
    pad_x: int
    pad_y: int
    display_width: Fraction
    display_height: Fraction
    display_left: Fraction = Fraction(0)


type _BoxEvidence = tuple[Fraction, Fraction, Fraction, Fraction, Fraction]
type _DisplayEyes = tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]
type _DisplayDetection = (
    _BoxEvidence | tuple[Fraction, Fraction, Fraction, Fraction, Fraction, _DisplayEyes]
)


@dataclass(frozen=True, slots=True)
class RawDetection:
    """Single detection emitted in analysis-canvas pixel coordinates."""

    left: float | Fraction
    top: float | Fraction
    right: float | Fraction
    bottom: float | Fraction
    confidence: float | Fraction
    eyes: (
        tuple[tuple[float | Fraction, float | Fraction], tuple[float | Fraction, float | Fraction]]
        | None
    ) = None


@dataclass(frozen=True, slots=True)
class TrackingConfig:
    """Deterministic shot-local face association settings."""

    min_confidence: Fraction = Fraction(1, 2)
    min_iou: Fraction = Fraction(1, 5)
    max_gap: int = 8


class FaceDetector(Protocol):
    """Protocol for CPU face detectors operating on BGR analysis-canvas images."""

    @property
    def input_size(self) -> tuple[int, int]: ...

    def detect(self, canvas_bgr: NDArray[np.uint8]) -> Sequence[RawDetection]: ...


class CutDetector(Protocol):
    """Protocol for shot detectors consuming a one-pass, read-only stream of canvases."""

    def detect_cuts(
        self,
        frames_bgr: Iterable[NDArray[np.uint8]],
        *,
        frame_rate: Fraction,
        frame_count: int,
    ) -> tuple[tuple[int, int], ...]: ...


def make_analysis_transform(
    source_geometry: SourceGeometry,
    *,
    canvas_size: tuple[int, int] | None = None,
    target_height: int = 360,
) -> AnalysisTransform:
    """Build an aspect-preserving resize/letterbox transform for display-space imagery."""
    disp_w = source_geometry.active_display_width
    disp_h = source_geometry.display_height
    if canvas_size is None:
        if target_height <= 0:
            raise AnalysisError(f"target_height must be > 0, got {target_height}")
        canvas_w = max(2, 2 * round(target_height * float(source_geometry.active_dar) / 2))
        canvas_h = target_height
        return AnalysisTransform(
            canvas_width=canvas_w,
            canvas_height=canvas_h,
            resized_width=canvas_w,
            resized_height=canvas_h,
            pad_x=0,
            pad_y=0,
            display_width=disp_w,
            display_height=disp_h,
            display_left=source_geometry.active_left,
        )

    canvas_w, canvas_h = canvas_size
    if canvas_w <= 0 or canvas_h <= 0:
        raise AnalysisError(f"canvas_size dimensions must be > 0, got {canvas_size}")
    scale = min(Fraction(canvas_w, 1) / disp_w, Fraction(canvas_h, 1) / disp_h)
    resized_w = max(1, min(canvas_w, round(float(disp_w * scale))))
    resized_h = max(1, min(canvas_h, round(float(disp_h * scale))))
    pad_x = (canvas_w - resized_w) // 2
    pad_y = (canvas_h - resized_h) // 2
    return AnalysisTransform(
        canvas_width=canvas_w,
        canvas_height=canvas_h,
        resized_width=resized_w,
        resized_height=resized_h,
        pad_x=pad_x,
        pad_y=pad_y,
        display_width=disp_w,
        display_height=disp_h,
        display_left=source_geometry.active_left,
    )


def prepare_canvas(frame_bgr: NDArray[np.uint8], transform: AnalysisTransform) -> NDArray[np.uint8]:
    """Resize a stored BGR frame to square-pixel display geometry and pad onto the canvas."""
    src_h, src_w = frame_bgr.shape[:2]
    interp = (
        cv2.INTER_AREA
        if transform.resized_width <= src_w and transform.resized_height <= src_h
        else cv2.INTER_LINEAR
    )
    resized = cast(
        NDArray[np.uint8],
        cv2.resize(
            frame_bgr,
            (transform.resized_width, transform.resized_height),
            interpolation=interp,
        ),
    )
    if (
        transform.pad_x == 0
        and transform.pad_y == 0
        and transform.resized_width == transform.canvas_width
        and transform.resized_height == transform.canvas_height
    ):
        return resized

    canvas = np.zeros((transform.canvas_height, transform.canvas_width, 3), dtype=np.uint8)
    y0, x0 = transform.pad_y, transform.pad_x
    canvas[y0 : y0 + transform.resized_height, x0 : x0 + transform.resized_width] = resized
    return canvas


def _to_exact_rational(value: float | Fraction) -> Fraction:
    if isinstance(value, Fraction):
        return value
    return Fraction(value).limit_denominator(10_000)


def invert_canvas_box(
    detection: RawDetection,
    transform: AnalysisTransform,
) -> _BoxEvidence | None:
    """Invert a canvas-space box back into clamped display coordinates and rational confidence."""
    c_left = _to_exact_rational(detection.left)
    c_top = _to_exact_rational(detection.top)
    c_right = _to_exact_rational(detection.right)
    c_bottom = _to_exact_rational(detection.bottom)
    conf = _to_exact_rational(detection.confidence)
    if conf <= 0:
        return None
    conf = min(Fraction(1, 1), conf)

    scale_x = transform.display_width / Fraction(transform.resized_width, 1)
    scale_y = transform.display_height / Fraction(transform.resized_height, 1)

    d_left = (c_left - transform.pad_x) * scale_x
    d_top = (c_top - transform.pad_y) * scale_y
    d_right = (c_right - transform.pad_x) * scale_x
    d_bottom = (c_bottom - transform.pad_y) * scale_y

    clamped_left = max(Fraction(0, 1), min(transform.display_width, d_left))
    clamped_top = max(Fraction(0, 1), min(transform.display_height, d_top))
    clamped_right = max(Fraction(0, 1), min(transform.display_width, d_right))
    clamped_bottom = max(Fraction(0, 1), min(transform.display_height, d_bottom))
    if clamped_left >= clamped_right or clamped_top >= clamped_bottom:
        return None
    return (
        clamped_left + transform.display_left,
        clamped_top,
        clamped_right + transform.display_left,
        clamped_bottom,
        conf,
    )


def _eye_pair(value: object) -> tuple[object, object] | None:
    if isinstance(value, tuple) and len(cast(tuple[object, ...], value)) == 2:
        return cast(tuple[object, object], value)
    return None


def _invert_canvas_eye(
    point: object, transform: AnalysisTransform
) -> tuple[Fraction, Fraction] | None:
    values = _eye_pair(point)
    if values is None:
        return None
    x, y = values
    if not isinstance(x, (int, float, Fraction)) or not isinstance(y, (int, float, Fraction)):
        return None
    if isinstance(x, bool) or isinstance(y, bool):
        return None
    if (isinstance(x, float) and not math.isfinite(x)) or (
        isinstance(y, float) and not math.isfinite(y)
    ):
        return None
    if not (transform.pad_x <= x < transform.pad_x + transform.resized_width):
        return None
    if not (transform.pad_y <= y < transform.pad_y + transform.resized_height):
        return None
    display_x = (
        (_to_exact_rational(x) - transform.pad_x)
        * transform.display_width
        / transform.resized_width
    )
    display_y = (
        (_to_exact_rational(y) - transform.pad_y)
        * transform.display_height
        / transform.resized_height
    )
    return display_x + transform.display_left, display_y


def _invert_canvas_eyes(
    eyes: object, transform: AnalysisTransform, box: _BoxEvidence
) -> _DisplayEyes | None:
    values = _eye_pair(eyes)
    if values is None:
        return None
    first = _invert_canvas_eye(values[0], transform)
    second = _invert_canvas_eye(values[1], transform)
    if first is None or second is None or first[0] == second[0]:
        return None
    left, top, right, bottom, _ = box
    if not all(
        left <= x < right and top <= y <= top + (bottom - top) * 2 / 3 for x, y in (first, second)
    ):
        return None
    return first, second


def verify_model_file(
    model_path: str | os.PathLike[str],
    *,
    expected_sha256: str | None = YUNET_MODEL_SHA256,
) -> Path:
    """Verify a locally provisioned analysis weight file exists and matches its SHA-256."""
    path = Path(model_path)
    if not path.is_file():
        raise AnalysisError(
            f"Missing local face model weights at {path}; download {YUNET_MODEL_FILENAME} "
            f"from {YUNET_MODEL_PROVENANCE} (MIT license) offline before analysis."
        )
    if expected_sha256 is not None:
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected_sha256:
            raise AnalysisError(
                f"Model weights SHA-256 mismatch at {path}: "
                f"expected {expected_sha256}, got {actual}"
            )
    return path


class YuNetFaceDetector:
    """CPU OpenCV FaceDetectorYN wrapper with no global state leakage."""

    def __init__(
        self,
        model_path: str | os.PathLike[str],
        input_size: tuple[int, int],
        *,
        score_threshold: float = 0.5,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
        expected_sha256: str | None = YUNET_MODEL_SHA256,
    ) -> None:
        verified = verify_model_file(model_path, expected_sha256=expected_sha256)
        w, h = input_size
        if w <= 0 or h <= 0:
            raise AnalysisError(f"YuNet input_size must be positive, got {input_size}")
        self._input_size = (w, h)

        prev_level = cv2.utils.logging.getLogLevel()
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
        try:
            self._detector = cv2.FaceDetectorYN.create(
                str(verified),
                "",
                (w, h),
                score_threshold,
                nms_threshold,
                top_k,
            )
        except cv2.error as exc:
            raise AnalysisError(
                f"Failed to initialize YuNet detector from {verified}: {exc}"
            ) from exc
        finally:
            cv2.utils.logging.setLogLevel(prev_level)

    @property
    def input_size(self) -> tuple[int, int]:
        """Expected (width, height) of BGR canvas inputs."""
        return self._input_size

    def detect(self, canvas_bgr: NDArray[np.uint8]) -> list[RawDetection]:
        """Detect faces on one BGR canvas matching input_size."""
        expected_h, expected_w = self._input_size[1], self._input_size[0]
        if canvas_bgr.shape[:2] != (expected_h, expected_w):
            raise AnalysisError(
                f"Canvas shape {canvas_bgr.shape[:2]} does not match detector "
                f"{(expected_h, expected_w)}"
            )
        try:
            rows_obj = cast(object, self._detector.detect(canvas_bgr)[1])
        except cv2.error as exc:
            raise AnalysisError(f"YuNet inference failed: {exc}") from exc
        if rows_obj is None:
            return []
        values = np.asarray(rows_obj, dtype=float)
        detections: list[RawDetection] = []
        for row in values:
            x, y, w, h, conf = (
                float(row[0]),
                float(row[1]),
                float(row[2]),
                float(row[3]),
                float(row[14]),
            )
            if w <= 0 or h <= 0 or conf <= 0:
                continue
            detections.append(
                RawDetection(
                    left=x,
                    top=y,
                    right=x + w,
                    bottom=y + h,
                    confidence=min(1.0, conf),
                    eyes=((float(row[4]), float(row[5])), (float(row[6]), float(row[7]))),
                )
            )
        return detections


class AdaptiveCutDetector:
    """Presentation-ordered PySceneDetect AdaptiveDetector wrapper."""

    def __init__(
        self,
        *,
        adaptive_threshold: float = 3.0,
        min_scene_len: int = 15,
        window_width: int = 2,
        min_content_val: float = 15.0,
    ) -> None:
        self._adaptive_threshold = adaptive_threshold
        self._min_scene_len = min_scene_len
        self._window_width = window_width
        self._min_content_val = min_content_val

    def detect_cuts(
        self,
        frames_bgr: Iterable[NDArray[np.uint8]],
        *,
        frame_rate: Fraction,
        frame_count: int,
    ) -> tuple[tuple[int, int], ...]:
        """Partition [0, frame_count) into contiguous shot ranges in presentation order."""
        if frame_count <= 0:
            raise AnalysisError(f"frame_count must be > 0, got {frame_count}")
        fps = float(frame_rate)
        detector = AdaptiveDetector(
            adaptive_threshold=self._adaptive_threshold,
            min_scene_len=self._min_scene_len,
            window_width=self._window_width,
            min_content_val=self._min_content_val,
        )
        raw_cuts: list[int] = []
        seen = 0
        for idx, frame in enumerate(frames_bgr):
            seen += 1
            cuts = detector.process_frame(FrameTimecode(idx, fps), frame)
            raw_cuts.extend(c.frame_num for c in cuts)
        if seen != frame_count:
            raise AnalysisError(f"Cut detector received {seen} frames, expected {frame_count}")
        post = detector.post_process(FrameTimecode(frame_count, fps))
        raw_cuts.extend(c.frame_num for c in post)

        boundaries = sorted({c for c in raw_cuts if 0 < c < frame_count})
        points = [0, *boundaries, frame_count]
        return tuple((start, end) for start, end in pairwise(points))


def _box_iou(
    a: tuple[Fraction, Fraction, Fraction, Fraction],
    b: tuple[Fraction, Fraction, Fraction, Fraction],
) -> Fraction:
    inter_w = min(a[2], b[2]) - max(a[0], b[0])
    inter_h = min(a[3], b[3]) - max(a[1], b[1])
    if inter_w <= 0 or inter_h <= 0:
        return Fraction(0, 1)
    inter = inter_w * inter_h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else Fraction(0, 1)


def _associate_tracks(
    frames: Iterable[tuple[int, Sequence[_DisplayDetection]]],
    cfg: TrackingConfig,
    check: Callable[[], None] | None,
) -> list[FaceObservation]:
    observations: list[FaceObservation] = []
    next_track_id = 0
    open_tracks: dict[int, tuple[int, tuple[Fraction, Fraction, Fraction, Fraction]]] = {}
    for frame_idx, frame_detections in frames:
        if check is not None and frame_idx % 128 == 0:
            check()
        open_tracks = {
            tid: state
            for tid, state in open_tracks.items()
            if frame_idx - state[0] <= cfg.max_gap + 1
        }
        dets = [det for det in frame_detections if det[4] >= cfg.min_confidence]
        if not dets:
            continue

        pairs: list[tuple[Fraction, int, int]] = []
        for tid, (_, last_box) in open_tracks.items():
            for d_idx, det in enumerate(dets):
                iou = _box_iou(last_box, det[:4])
                if iou >= cfg.min_iou:
                    pairs.append((iou, tid, d_idx))
        pairs.sort(key=lambda item: (-item[0], item[1], item[2]))

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        for _, tid, d_idx in pairs:
            if tid in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(d_idx)
            det = dets[d_idx]
            open_tracks[tid] = (frame_idx, det[:4])
            observations.append(
                FaceObservation(
                    frame_index=frame_idx,
                    track_id=tid,
                    left=det[0],
                    top=det[1],
                    right=det[2],
                    bottom=det[3],
                    confidence=det[4],
                    eyes=det[5] if len(det) == 6 else None,
                )
            )

        for d_idx, det in enumerate(dets):
            if d_idx in matched_dets:
                continue
            tid = next_track_id
            next_track_id += 1
            open_tracks[tid] = (frame_idx, det[:4])
            observations.append(
                FaceObservation(
                    frame_index=frame_idx,
                    track_id=tid,
                    left=det[0],
                    top=det[1],
                    right=det[2],
                    bottom=det[3],
                    confidence=det[4],
                    eyes=det[5] if len(det) == 6 else None,
                )
            )
    return observations


def associate_shot_tracks(
    shot_ranges: Sequence[tuple[int, int]],
    frame_detections: Sequence[Sequence[_DisplayDetection]],
    *,
    config: TrackingConfig | None = None,
    check: Callable[[], None] | None = None,
) -> list[FaceObservation]:
    """Associate per-frame display detections into strictly shot-local tracks."""
    cfg = TrackingConfig() if config is None else config
    observations: list[FaceObservation] = []
    for start, end in shot_ranges:
        frames = ((idx, frame_detections[idx]) for idx in range(start, end))
        observations.extend(_associate_tracks(frames, cfg, check))
    return observations


def iter_decoded_bgr_frames(
    inspected: InspectedSource, *, check: Callable[[], None] | None = None
) -> Generator[NDArray[np.uint8]]:
    """Stream exact presentation-ordered BGR24 frames from an inspected MKV stream."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise AnalysisError("Missing required tool 'ffmpeg' on PATH; install FFmpeg first.")

    width = inspected.source_geometry.stored_width
    height = inspected.source_geometry.stored_height
    expected_frames = inspected.source_geometry.frame_count
    frame_bytes = width * height * 3
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-i",
        str(inspected.path),
        "-map",
        f"0:{inspected.stream_identity.stream_index}",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-",
    ]
    with media_pipe(
        cmd, mode="read", error=AnalysisError, stage="FFmpeg decode", check=check
    ) as pipe:
        for index in range(expected_frames):
            chunk = pipe.read(frame_bytes)
            if len(chunk) != frame_bytes:
                raise AnalysisError(
                    f"Short picture decode at frame {index}/{expected_frames}: "
                    f"expected {frame_bytes} bytes, got {len(chunk)}"
                )
            yield np.frombuffer(chunk, dtype=np.uint8).reshape((height, width, 3)).copy()
        if pipe.read(1):
            raise AnalysisError(f"Picture decode exceeds expected {expected_frames} frames")


def _iter_analyzed_shots(
    inspected: InspectedSource,
    *,
    face_detector: FaceDetector | None = None,
    model_path: str | os.PathLike[str] | None = None,
    cut_detector: CutDetector | None = None,
    canvas_size: tuple[int, int] | None = None,
    tracking_config: TrackingConfig | None = None,
    expected_model_sha256: str | None = YUNET_MODEL_SHA256,
    control: ExecutionControl | None = None,
    analysis_window: int | None = None,
) -> Generator[tuple[int, int, list[FaceObservation]]]:
    """Decode a standalone file into the shared bounded shot analyzer."""
    check = None if control is None or control.cancel is None else control.check
    with closing(iter_decoded_bgr_frames(inspected, check=check)) as frames:
        yield from analyze_frame_shots(
            frames,
            geometry=inspected.source_geometry,
            frame_rate=inspected.frame_rate,
            face_detector=face_detector,
            model_path=model_path,
            cut_detector=cut_detector,
            canvas_size=canvas_size,
            tracking_config=tracking_config,
            expected_model_sha256=expected_model_sha256,
            control=control,
            analysis_window=analysis_window,
        )


def analyze_frame_shots(
    frames: Iterable[NDArray[np.uint8]],
    *,
    geometry: SourceGeometry,
    frame_rate: Fraction,
    face_detector: FaceDetector | None = None,
    model_path: str | os.PathLike[str] | None = None,
    cut_detector: CutDetector | None = None,
    canvas_size: tuple[int, int] | None = None,
    tracking_config: TrackingConfig | None = None,
    expected_model_sha256: str | None = YUNET_MODEL_SHA256,
    control: ExecutionControl | None = None,
    analysis_window: int | None = None,
) -> Generator[tuple[int, int, list[FaceObservation]]]:
    """Spool detections during the cut pass, then associate one real shot at a time."""
    if face_detector is not None:
        effective_canvas = face_detector.input_size
        transform = make_analysis_transform(geometry, canvas_size=effective_canvas)
        detector: FaceDetector = face_detector
    else:
        if model_path is None:
            raise AnalysisError(
                f"No face_detector or model_path provided; supply local {YUNET_MODEL_FILENAME} "
                f"from {YUNET_MODEL_PROVENANCE}"
            )
        transform = make_analysis_transform(geometry, canvas_size=canvas_size)
        check_media_raster(
            transform.canvas_width,
            transform.canvas_height,
            label="Analysis canvas",
            error=AnalysisError,
        )
        detector = YuNetFaceDetector(
            model_path,
            (transform.canvas_width, transform.canvas_height),
            expected_sha256=expected_model_sha256,
        )

    if face_detector is not None:
        check_media_raster(
            transform.canvas_width,
            transform.canvas_height,
            label="Analysis canvas",
            error=AnalysisError,
        )
    c_detector: CutDetector = AdaptiveCutDetector() if cut_detector is None else cut_detector
    count = geometry.frame_count
    check = None if control is None or control.cancel is None else control.check
    cfg = TrackingConfig() if tracking_config is None else tracking_config
    left, right = geometry.active_columns
    shape = (geometry.stored_height, geometry.stored_width, 3)
    feed_complete = False
    with tempfile.TemporaryFile() as spool:

        def detect_and_yield() -> Generator[NDArray[np.uint8]]:
            nonlocal feed_complete
            seen = 0
            for idx, frame in enumerate(frames):
                if idx >= count:
                    raise AnalysisError(f"Frame feed exceeds declared count {count}")
                if (
                    not isinstance(cast(object, frame), np.ndarray)
                    or frame.dtype != np.uint8
                    or frame.shape != shape
                ):
                    raise AnalysisError(f"Frame {idx} must be a uint8 BGR array of shape {shape}")
                seen += 1
                canvas = prepare_canvas(frame[:, left:right], transform)
                inverted: list[_DisplayDetection] = []
                for raw in detector.detect(canvas):
                    box = invert_canvas_box(raw, transform)
                    if box is not None:
                        eyes = _invert_canvas_eyes(raw.eyes, transform, box)
                        inverted.append(box if eyes is None else (*box, eyes))
                # This unlinked file is created and populated here, never from external data.
                data = pickle.dumps(inverted, protocol=pickle.HIGHEST_PROTOCOL)
                try:
                    if len(data) > 1024 * 1024 or spool.tell() + len(data) > 4 * 1024**3:
                        raise AnalysisError("Detection spill limit exceeded")
                    spool.write(data)
                except OSError as exc:
                    raise AnalysisError(f"Could not write detection spill: {exc}") from exc
                if control is not None:
                    control.report(ProgressEvent(ProgressStage.PLANNING, idx + 1, count))
                yield canvas
            if seen != count:
                raise AnalysisError(f"Frame feed declared {count} frames but yielded {seen}")
            feed_complete = True

        with closing(detect_and_yield()) as canvases:
            shot_ranges = c_detector.detect_cuts(canvases, frame_rate=frame_rate, frame_count=count)
            # Custom cutters may return before consuming any frames.
            for _ in canvases:
                pass

        if not feed_complete:
            raise AnalysisError("Cut detector did not permit validation of the complete frame feed")
        expected = 0
        for start, end in shot_ranges:
            if (
                type(start) is not int
                or type(end) is not int
                or start != expected
                or not start < end <= count
            ):
                raise AnalysisError(
                    "Cut detector ranges must partition the decoded frame inventory"
                )
            expected = end
        if expected != count:
            raise AnalysisError("Cut detector ranges must partition the decoded frame inventory")
        spool.seek(0)

        def shot_frames(start: int, end: int) -> Generator[tuple[int, list[_DisplayDetection]]]:
            length = end - start
            summarize = analysis_window is not None and length > analysis_window
            bins = min(128, analysis_window or 128)
            last_bin = -1
            for index in range(start, end):
                if check is not None and index % 128 == 0:
                    check()
                dets = cast(list[_DisplayDetection], pickle.load(spool))
                if summarize:
                    bucket = (index - start) * bins // length
                    if bucket == last_bin or not any(det[4] >= cfg.min_confidence for det in dets):
                        continue
                    last_bin = bucket
                yield index, dets

        for start, end in shot_ranges:
            if check is not None:
                check()
            yield start, end, _associate_tracks(shot_frames(start, end), cfg, check)


def analyze_video(
    inspected: InspectedSource,
    *,
    face_detector: FaceDetector | None = None,
    model_path: str | os.PathLike[str] | None = None,
    cut_detector: CutDetector | None = None,
    canvas_size: tuple[int, int] | None = None,
    tracking_config: TrackingConfig | None = None,
    expected_model_sha256: str | None = YUNET_MODEL_SHA256,
    control: ExecutionControl | None = None,
) -> tuple[tuple[tuple[int, int], ...], list[FaceObservation]]:
    """Run presentation-ordered cut detection, face detection, and shot-local tracking."""
    ranges: list[tuple[int, int]] = []
    observations: list[FaceObservation] = []
    shots = _iter_analyzed_shots(
        inspected,
        face_detector=face_detector,
        model_path=model_path,
        cut_detector=cut_detector,
        canvas_size=canvas_size,
        tracking_config=tracking_config,
        expected_model_sha256=expected_model_sha256,
        control=control,
    )
    with closing(shots):
        for start, end, shot_observations in shots:
            ranges.append((start, end))
            observations.extend(shot_observations)
    return tuple(ranges), observations
