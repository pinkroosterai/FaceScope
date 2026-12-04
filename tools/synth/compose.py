"""Per-frame compositing and the matching ground truth for every figure."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from tools.synth.assets import AssetLibrary, Box, Image, Point, Sprite
from tools.synth.scene import Camera, Figure, Occluder, Shot

Affine = NDArray[np.float64]  # 2x3, sprite pixels -> canvas pixels

_DOWNSCALE_PREFILTER = 0.8
_SHADOW_STRENGTH = 0.4


@dataclass(frozen=True, slots=True)
class View:
    """Background window shown on the canvas, plus the screen-space shake offset."""

    origin_x: float
    origin_y: float
    scale: float  # canvas pixels per background pixel
    background_height: int
    width: int
    height: int
    shift_x: float
    shift_y: float


@dataclass(frozen=True, slots=True)
class FigureTruth:
    subject: str
    face_box: Box
    eyes: tuple[Point, Point]
    head_box: Box
    body_box: Box
    face_visible: float


def _shake(camera: Camera, t: float, seed: int) -> tuple[float, float]:
    if camera.shake <= 0.0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.0, 2.0 * math.pi, 4)
    dx = 0.6 * math.sin(2.0 * math.pi * 1.3 * t + p[0]) + 0.4 * math.sin(
        2 * math.pi * 3.7 * t + p[1]
    )
    dy = 0.6 * math.sin(2.0 * math.pi * 1.1 * t + p[2]) + 0.4 * math.sin(
        2 * math.pi * 4.3 * t + p[3]
    )
    return camera.shake * dx, camera.shake * dy


def camera_view(
    camera: Camera, background_shape: tuple[int, ...], width: int, height: int, t: float, seed: int
) -> View:
    bg_h, bg_w = background_shape[0], background_shape[1]
    dar = width / height
    view_h = camera.view_height.at(t) * bg_h
    view_w = view_h * dar
    if view_w > bg_w:
        view_w = float(bg_w)
        view_h = view_w / dar
    if view_h > bg_h:
        raise ValueError(f"background {camera.background!r} is too small for the canvas aspect")
    dx, dy = _shake(camera, t, seed)
    ox = camera.center_x.at(t) * bg_w - view_w / 2.0 + dx * view_h
    oy = camera.center_y.at(t) * bg_h - view_h / 2.0 + dy * view_h
    ox = min(max(ox, 0.0), bg_w - view_w)
    oy = min(max(oy, 0.0), bg_h - view_h)
    return View(ox, oy, height / view_h, bg_h, width, height, -dx * height, -dy * height)


def figure_affine(figure: Figure, sprite: Sprite, t: float, view: View) -> Affine:
    """Forward 2x3 map from sprite pixels to canvas pixels at shot time `t`."""
    if figure.attach == "screen":
        unit = float(view.height)
        feet_x = figure.x.at(t) * unit + view.shift_x
        feet_y = figure.y.at(t) * unit + view.shift_y
    else:
        unit = view.background_height * view.scale
        feet_x = (figure.x.at(t) * view.background_height - view.origin_x) * view.scale
        feet_y = (figure.y.at(t) * view.background_height - view.origin_y) * view.scale
    height_px = figure.height.at(t) * unit
    scale = height_px / sprite.anchors.figure_height
    feet_y -= figure.bob_amplitude * height_px * abs(math.sin(math.pi * figure.bob_rate * t))
    theta = math.radians(figure.rotation.at(t))
    c, s = math.cos(theta), math.sin(theta)
    m = -1.0 if figure.mirror else 1.0
    linear = np.array([[c * m * scale, -s * scale], [s * m * scale, c * scale]])
    sx, sy = sprite.anchors.feet
    offset = np.array([feet_x, feet_y]) - linear @ np.array([sx, sy])
    return np.hstack([linear, offset[:, None]])


def _apply(affine: Affine, points: NDArray[np.float64]) -> NDArray[np.float64]:
    return points @ affine[:, :2].T + affine[:, 2]


def _box_aabb(affine: Affine, box: Box) -> Box:
    x0, y0, x1, y1 = box
    pts = _apply(affine, np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], dtype=np.float64))
    return (
        float(pts[:, 0].min()),
        float(pts[:, 1].min()),
        float(pts[:, 0].max()),
        float(pts[:, 1].max()),
    )


def _prefiltered(image: Image, affine: Affine) -> tuple[Image, NDArray[np.float64]]:
    """Downscale large reductions with area averaging, returning the adjusted 3x3 map."""
    full = np.vstack([affine, [0.0, 0.0, 1.0]])
    scale = math.sqrt(abs(float(np.linalg.det(affine[:, :2]))))
    if scale >= _DOWNSCALE_PREFILTER:
        return image, full
    h, w = image.shape[:2]
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    small = np.asarray(cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA), dtype=np.float32)
    fx, fy = nw / w, nh / h
    pre = np.array([[1 / fx, 0, 0.5 / fx - 0.5], [0, 1 / fy, 0.5 / fy - 0.5], [0, 0, 1]])
    return small, full @ pre


def _render_background(image: Image, view: View, blur: float) -> Image:
    k = view.scale
    affine = np.array([[k, 0.0, -view.origin_x * k], [0.0, k, -view.origin_y * k]])
    source, full = _prefiltered(image, affine)
    out = np.asarray(
        cv2.warpAffine(
            source,
            full[:2],
            (view.width, view.height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        ),
        dtype=np.float32,
    )
    if blur > 0.0:
        sigma = blur * view.height
        out = np.asarray(cv2.GaussianBlur(out, (0, 0), sigma), dtype=np.float32)
    return out


@dataclass(frozen=True, slots=True)
class _Layer:
    x0: int
    y0: int
    alpha: Image  # HxW for the ROI


def _warp_sprite(
    sprite: Sprite, affine: Affine, width: int, height: int
) -> tuple[Image, int, int] | None:
    h, w = sprite.premultiplied.shape[:2]
    x0f, y0f, x1f, y1f = _box_aabb(affine, (0.0, 0.0, float(w), float(h)))
    x0, y0 = max(0, math.floor(x0f)), max(0, math.floor(y0f))
    x1, y1 = min(width, math.ceil(x1f) + 1), min(height, math.ceil(y1f) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    source, full = _prefiltered(sprite.premultiplied, affine)
    m = full[:2].copy()
    m[:, 2] -= (x0, y0)
    roi = np.asarray(
        cv2.warpAffine(
            source,
            m,
            (x1 - x0, y1 - y0),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.0, 0.0, 0.0, 0.0),
        ),
        dtype=np.float32,
    )
    return roi, x0, y0


def _draw_shadow(canvas: Image, sprite: Sprite, affine: Affine) -> None:
    x0, _, x1, _ = sprite.anchors.body_box
    fx, fy = _apply(affine, np.array([sprite.anchors.feet], dtype=np.float64))[0]
    scale = math.sqrt(abs(float(np.linalg.det(affine[:, :2]))))
    half_w = 0.45 * (x1 - x0) * scale
    half_h = max(1.0, 0.12 * half_w)
    h, w = canvas.shape[:2]
    if fx + 3 * half_w < 0 or fx - 3 * half_w > w or fy + 3 * half_h < 0 or fy - 3 * half_h > h:
        return
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(mask, (round(fx), round(fy)), (round(half_w), round(half_h)), 0, 0, 360, 1.0, -1)
    mask = np.asarray(cv2.GaussianBlur(mask, (0, 0), half_h), dtype=np.float32)
    canvas *= (1.0 - _SHADOW_STRENGTH * mask)[:, :, None]


def _occluder_mask(occluder: Occluder, width: int, height: int) -> Image:
    mask = np.zeros((height, width), dtype=np.float32)
    p0 = (round(occluder.x0 * height), round(occluder.y0 * height))
    p1 = (round(occluder.x1 * height), round(occluder.y1 * height))
    cv2.rectangle(mask, p0, p1, 1.0, -1)
    if occluder.feather > 0.0:
        mask = np.asarray(
            cv2.GaussianBlur(mask, (0, 0), occluder.feather * height), dtype=np.float32
        )
    return mask


def _face_visibility(
    box: Box, front: list[_Layer], occluders: list[Image], width: int, height: int
) -> float:
    x0, y0, x1, y1 = box
    area = (x1 - x0) * (y1 - y0)
    if area <= 0:
        return 0.0
    cx0, cy0, cx1, cy1 = max(x0, 0.0), max(y0, 0.0), min(x1, float(width)), min(y1, float(height))
    if cx1 <= cx0 or cy1 <= cy0:
        return 0.0
    in_frame = (cx1 - cx0) * (cy1 - cy0) / area
    ix0, iy0 = math.floor(cx0), math.floor(cy0)
    ix1, iy1 = max(ix0 + 1, math.ceil(cx1)), max(iy0 + 1, math.ceil(cy1))
    clear = np.ones((iy1 - iy0, ix1 - ix0), dtype=np.float32)
    for layer in front:
        lh, lw = layer.alpha.shape
        ox0, oy0 = max(ix0, layer.x0), max(iy0, layer.y0)
        ox1, oy1 = min(ix1, layer.x0 + lw), min(iy1, layer.y0 + lh)
        if ox1 > ox0 and oy1 > oy0:
            a = layer.alpha[oy0 - layer.y0 : oy1 - layer.y0, ox0 - layer.x0 : ox1 - layer.x0]
            clear[oy0 - iy0 : oy1 - iy0, ox0 - ix0 : ox1 - ix0] *= 1.0 - a
    for mask in occluders:
        clear *= 1.0 - mask[iy0:iy1, ix0:ix1]
    return float(in_frame * clear.mean())


def subject_id(figure: Figure, index: int) -> str:
    return figure.subject or f"{figure.sprite}-{index}"


def render_frame(
    shot: Shot,
    t: float,
    library: AssetLibrary,
    width: int,
    height: int,
    *,
    seed: int,
    frame_seed: int,
) -> tuple[NDArray[np.uint8], list[FigureTruth]]:
    """Composite one display-space BGR frame and return truth for each figure, in order."""
    background = library.backgrounds[shot.camera.background]
    view = camera_view(shot.camera, background.shape, width, height, t, seed)
    canvas = _render_background(background, view, shot.camera.blur)

    placed: list[tuple[Figure, Sprite, Affine]] = []
    for figure in shot.figures:
        sprite = library.sprites[figure.sprite]
        placed.append((figure, sprite, figure_affine(figure, sprite, t, view)))
    for figure, sprite, affine in placed:
        if figure.shadow:
            _draw_shadow(canvas, sprite, affine)

    layers: list[_Layer | None] = []
    for figure, sprite, affine in placed:
        warped = _warp_sprite(sprite, affine, width, height)
        if warped is None:
            layers.append(None)
            continue
        roi, x0, y0 = warped
        brightness = figure.brightness.at(t)
        if brightness != 1.0:
            roi[:, :, :3] *= brightness
        rh, rw = roi.shape[:2]
        region = canvas[y0 : y0 + rh, x0 : x0 + rw]
        alpha = roi[:, :, 3]
        region *= (1.0 - alpha)[:, :, None]
        region += roi[:, :, :3]
        layers.append(_Layer(x0, y0, alpha))

    occluder_masks = [_occluder_mask(o, width, height) for o in shot.occluders]
    for occluder, mask in zip(shot.occluders, occluder_masks, strict=True):
        color = np.array(occluder.color_bgr, dtype=np.float32)
        canvas = canvas * (1.0 - mask[:, :, None]) + color * mask[:, :, None]

    if shot.grain > 0.0:
        rng = np.random.default_rng((seed, frame_seed))
        canvas += rng.normal(0.0, shot.grain / 255.0, (height, width, 1)).astype(np.float32)

    truths: list[FigureTruth] = []
    for index, (figure, sprite, affine) in enumerate(placed):
        anchors = sprite.anchors
        face = _box_aabb(affine, anchors.face_box)
        eye_pts = _apply(affine, np.array(anchors.eyes, dtype=np.float64))
        ordered = sorted((float(x), float(y)) for x, y in eye_pts)
        front = [layer for layer in layers[index + 1 :] if layer is not None]
        truths.append(
            FigureTruth(
                subject=subject_id(figure, index),
                face_box=face,
                eyes=(ordered[0], ordered[1]),
                head_box=_box_aabb(affine, anchors.head_box),
                body_box=_box_aabb(affine, anchors.body_box),
                face_visible=_face_visibility(face, front, occluder_masks, width, height),
            )
        )
    frame = np.clip(canvas * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return frame, truths
