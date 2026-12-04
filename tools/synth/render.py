"""Render a scene to a 4:3 source clip, its `truth.json` and a contact sheet."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from tools.synth.assets import AssetLibrary
from tools.synth.compose import FigureTruth, render_frame
from tools.synth.scene import Raster, Scene

TRUTH_SCHEMA = "facescope-synth-truth/1"
TARGET_DAR = Fraction(16, 9)
PREVIEW_SHOT_SECONDS = 2.0
MIN_SUBJECT_VISIBILITY = 0.5
_CONTACT_FRAMES = 8
_CONTACT_THUMB_WIDTH = 480


@dataclass(frozen=True, slots=True)
class RenderResult:
    scene_id: str
    video: Path
    truth: Path
    contact_sheet: Path
    frame_count: int


def crop_height(raster: Raster) -> int:
    """Rows of a full-width 16:9 crop of this raster (vertical size is SAR-independent)."""
    return round(raster.display_width / TARGET_DAR)


def acceptable_crop_tops(
    truths: list[FigureTruth], frame_height: int, crop_h: int
) -> tuple[float, float] | None:
    """Closed range of crop tops that keep every visible subject's head whole, or None.

    The protected span of a subject runs from the top of its head (alpha top) to its chin
    (face-box bottom), clipped to the frame. Subjects whose face is less than half visible
    are ignored; with no visible subject the result is None.
    """
    spans = [
        (max(0.0, t.head_box[1]), min(float(frame_height), t.face_box[3]))
        for t in truths
        if t.face_visible >= MIN_SUBJECT_VISIBILITY
    ]
    if not spans:
        return None
    lo = max(0.0, max(bottom for _, bottom in spans) - crop_h)
    hi = min(float(frame_height - crop_h), min(top for top, _ in spans))
    return (lo, hi) if lo <= hi else None


def _r(v: float) -> float:
    return round(v, 2)


def _box(box: tuple[float, float, float, float], sar: Fraction) -> dict[str, list[float]]:
    x0, y0, x1, y1 = box
    k = float(sar)
    return {
        "display": [_r(x0), _r(y0), _r(x1), _r(y1)],
        "stored": [_r(x0 / k), _r(y0), _r(x1 / k), _r(y1)],
    }


def _subject_json(t: FigureTruth, sar: Fraction) -> dict[str, Any]:
    return {
        "id": t.subject,
        "face_box": _box(t.face_box, sar),
        "head_box": _box(t.head_box, sar),
        "body_box": _box(t.body_box, sar),
        "eyes_display": [[_r(x), _r(y)] for x, y in t.eyes],
        "face_visible": round(t.face_visible, 3),
    }


class _Encoder:
    def __init__(self, path: Path, raster: Raster, fps: int) -> None:
        sar = f"{raster.sar.numerator}/{raster.sar.denominator}"
        cmd = [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s:v", f"{raster.stored_width}x{raster.height}", "-r", str(fps), "-i", "-",
            "-vf", f"scale=out_color_matrix=bt709:out_range=tv,setsar={sar}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-color_range", "tv",
            str(path),
        ]  # fmt: skip
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame: NDArray[np.uint8]) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.close()
        stderr = self._proc.stderr.read() if self._proc.stderr else b""
        if self._proc.wait() != 0:
            raise RuntimeError(f"ffmpeg encode failed: {stderr.decode(errors='replace')}")

    def abort(self) -> None:
        self._proc.kill()
        self._proc.wait()


def _contact_sheet(
    frames: list[tuple[int, NDArray[np.uint8], list[FigureTruth], tuple[float, float] | None]],
    crop_h: int,
) -> NDArray[np.uint8]:
    tiles: list[NDArray[np.uint8]] = []
    for index, frame, truths, crop in frames:
        tile = frame.copy()
        for t in truths:
            color = (0, 220, 0) if t.face_visible >= MIN_SUBJECT_VISIBILITY else (0, 0, 255)
            x0, y0, x1, y1 = (round(v) for v in t.face_box)
            cv2.rectangle(tile, (x0, y0), (x1, y1), color, 2)
            hx0, hy0, hx1, hy1 = (round(v) for v in t.head_box)
            cv2.rectangle(tile, (hx0, hy0), (hx1, hy1), (0, 200, 255), 1)
        w = tile.shape[1]
        if crop is None:
            cv2.putText(tile, "NO CROP", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        else:
            top = round((crop[0] + crop[1]) / 2)
            cv2.rectangle(tile, (1, top), (w - 2, top + crop_h - 1), (255, 255, 0), 2)
        cv2.putText(tile, f"#{index}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        h = round(tile.shape[0] * _CONTACT_THUMB_WIDTH / w)
        tiles.append(
            np.asarray(
                cv2.resize(tile, (_CONTACT_THUMB_WIDTH, h), interpolation=cv2.INTER_AREA),
                dtype=np.uint8,
            )
        )
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]
    return np.vstack(rows)


def render_scene(
    scene: Scene, library: AssetLibrary, out_dir: Path, *, preview: bool = False
) -> RenderResult:
    """Render `scene` into `out_dir` (created) as source.mkv, truth.json and contact.jpg.

    `preview` halves the raster and keeps at most two seconds of each shot.
    """
    raster = scene.raster.halved() if preview else scene.raster
    width, height = raster.display_width, raster.height
    crop_h = crop_height(raster)
    out_dir.mkdir(parents=True, exist_ok=True)
    video = out_dir / "source.mkv"

    counts: list[int] = []
    for shot in scene.shots:
        n = round(shot.duration * scene.fps)
        if preview:
            n = min(n, round(PREVIEW_SHOT_SECONDS * scene.fps))
        counts.append(max(1, n))
    total = sum(counts)
    sample = {round(i * (total - 1) / max(1, _CONTACT_FRAMES - 1)) for i in range(_CONTACT_FRAMES)}

    def shot_frame(
        index: int, t: float, frame_index: int
    ) -> tuple[NDArray[np.uint8], list[FigureTruth]]:
        return render_frame(
            scene.shots[index], t, library, width, height,
            seed=scene.seed * 1000 + index, frame_seed=frame_index,
        )  # fmt: skip

    shots_json: list[dict[str, Any]] = []
    transitions_json: list[dict[str, Any]] = []
    frames_json: list[dict[str, Any]] = []
    contact: list[tuple[int, NDArray[np.uint8], list[FigureTruth], tuple[float, float] | None]] = []
    subjects: dict[str, None] = {}
    encoder = _Encoder(video, raster, scene.fps)
    try:
        frame_index = 0
        for shot_index, (shot, count) in enumerate(zip(scene.shots, counts, strict=True)):
            shots_json.append(
                {
                    "index": shot_index,
                    "start_frame": frame_index,
                    "end_frame_exclusive": frame_index + count,
                    "background": shot.camera.background,
                }
            )
            dissolve = 0
            if shot_index > 0 and shot.dissolve_in > 0.0:
                dissolve = min(count, round(shot.dissolve_in * scene.fps))
                transitions_json.append(
                    {
                        "type": "dissolve",
                        "start_frame": frame_index,
                        "end_frame_exclusive": frame_index + dissolve,
                        "from_shot": shot_index - 1,
                        "to_shot": shot_index,
                    }
                )
            for i in range(count):
                frame, truths = shot_frame(shot_index, i / scene.fps, frame_index)
                if i < dissolve:
                    # Previous shot continues underneath; weights follow the cross-fade.
                    a = (i + 1) / (dissolve + 1)
                    prev_t = (counts[shot_index - 1] + i) / scene.fps
                    prev, prev_truths = shot_frame(shot_index - 1, prev_t, frame_index)
                    mixed = prev.astype(np.float32) * (1.0 - a) + frame.astype(np.float32) * a
                    frame = np.clip(mixed + 0.5, 0, 255).astype(np.uint8)
                    truths = [
                        *(replace(p, face_visible=p.face_visible * (1.0 - a)) for p in prev_truths),
                        *(replace(t, face_visible=t.face_visible * a) for t in truths),
                    ]
                crop = acceptable_crop_tops(truths, height, crop_h)
                stored = frame
                if raster.stored_width != width:
                    stored = np.asarray(
                        cv2.resize(
                            frame, (raster.stored_width, height), interpolation=cv2.INTER_AREA
                        ),
                        dtype=np.uint8,
                    )
                encoder.write(stored)
                for t in truths:
                    subjects.setdefault(t.subject)
                frames_json.append(
                    {
                        "frame": frame_index,
                        "shot": shot_index,
                        "transition": "dissolve" if i < dissolve else None,
                        "acceptable_crop_top": None if crop is None else [_r(crop[0]), _r(crop[1])],
                        "subjects": [_subject_json(t, raster.sar) for t in truths],
                    }
                )
                if frame_index in sample:
                    contact.append((frame_index, frame, truths, crop))
                frame_index += 1
    except BaseException:
        encoder.abort()
        raise
    encoder.close()

    truth = {
        "schema": TRUTH_SCHEMA,
        "scene": {"id": scene.id, "title": scene.title, "challenge": scene.challenge},
        "preview": preview,
        "raster": {
            "stored_width": raster.stored_width,
            "height": height,
            "sar": f"{raster.sar.numerator}/{raster.sar.denominator}",
            "display_width": width,
            "fps": scene.fps,
        },
        "target": {"dar": "16/9", "crop_height": crop_h},
        "conventions": {
            "coordinates": "pixels, origin top-left; display x = stored x * sar; y is shared",
            "boxes": "[x0, y0, x1, y1]",
            "face_box": "YuNet face box of the sprite, transformed (axis-aligned bound)",
            "head_box": "face box widened by 25% each side, from the alpha top of the head",
            "acceptable_crop_top": (
                "closed range of full-width 16:9 crop tops keeping every subject with "
                f"face_visible >= {MIN_SUBJECT_VISIBILITY} from head top to chin; "
                "null when no such crop exists or no subject is visible"
            ),
            "background_faces": "faces in background images are not annotated (distractors)",
            "transitions": (
                "a dissolve starts the new shot; during it both shots' subjects are listed "
                "with face_visible scaled by their opacity"
            ),
        },
        "frame_count": total,
        "subjects": list(subjects),
        "shots": shots_json,
        "transitions": transitions_json,
        "frames": frames_json,
    }
    truth_path = out_dir / "truth.json"
    truth_path.write_text(json.dumps(truth, indent=1) + "\n", encoding="utf-8")
    contact_path = out_dir / "contact.jpg"
    cv2.imwrite(str(contact_path), _contact_sheet(contact, crop_h), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return RenderResult(scene.id, video, truth_path, contact_path, total)
