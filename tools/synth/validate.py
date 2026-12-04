"""Check that FaceScope's YuNet detector finds the faces `truth.json` says are there."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np

_DEFAULT_SCORE = 0.6


@dataclass(frozen=True, slots=True)
class ValidationReport:
    frames_decoded: int
    frames_expected: int
    checked: int
    matched: int
    mean_iou: float

    @property
    def match_rate(self) -> float:
        return self.matched / self.checked if self.checked else 0.0

    def passed(self, min_rate: float = 0.95) -> bool:
        return self.frames_decoded == self.frames_expected and self.match_rate >= min_rate


def _iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def validate_clip(
    video: Path,
    truth_path: Path,
    model: Path,
    *,
    step: int = 5,
    iou_threshold: float = 0.7,
    min_face_height: float = 24.0,
    min_visible: float = 0.95,
) -> ValidationReport:
    """Detect faces on every `step`-th frame (scaled to display width) and match them.

    Only subjects whose face is fully visible and at least `min_face_height` display pixels
    tall are checked. A subject matches when some detection overlaps its truth face box
    with IoU >= `iou_threshold`; unmatched detections (background faces) are ignored.
    The threshold allows for YuNet's own box variation across scale and background
    (about 7% in height on busy scenes); misplaced truth gives IoU well below 0.5.
    """
    truth = cast(dict[str, Any], json.loads(truth_path.read_text(encoding="utf-8")))
    raster = cast(dict[str, int], truth["raster"])
    stored_w, height, display_w = raster["stored_width"], raster["height"], raster["display_width"]
    frames = cast(list[dict[str, Any]], truth["frames"])
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    detector = cv2.FaceDetectorYN.create(
        str(model), "", (display_w, height), _DEFAULT_SCORE, 0.3, 5000
    )

    frame_bytes = stored_w * height * 3
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE,
    )
    assert proc.stdout is not None
    decoded = checked = matched = 0
    ious: list[float] = []
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            index = decoded
            decoded += 1
            if index % step or index >= len(frames):
                continue
            image = np.frombuffer(buf, dtype=np.uint8).reshape(height, stored_w, 3)
            if stored_w != display_w:
                image = np.asarray(
                    cv2.resize(image, (display_w, height), interpolation=cv2.INTER_CUBIC),
                    dtype=np.uint8,
                )
            # OpenCV returns None when nothing is found, despite its stubs.
            found = cast(object, detector.detect(image)[1])
            boxes: list[list[float]] = []
            if found is not None:
                for row in np.asarray(found, dtype=np.float64):
                    x, y, w, h = (float(v) for v in row[:4])
                    boxes.append([x, y, x + w, y + h])
            for subject in cast(list[dict[str, Any]], frames[index]["subjects"]):
                box = cast(list[float], subject["face_box"]["display"])
                if subject["face_visible"] < min_visible or box[3] - box[1] < min_face_height:
                    continue
                checked += 1
                best = max((_iou(box, b) for b in boxes), default=0.0)
                ious.append(best)
                if best >= iou_threshold:
                    matched += 1
    finally:
        proc.stdout.close()
        proc.wait()
    mean = float(np.mean(ious)) if ious else 0.0
    return ValidationReport(decoded, len(frames), checked, matched, mean)
