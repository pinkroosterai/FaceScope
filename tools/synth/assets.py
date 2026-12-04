"""Sprite and background loading, with measured anchor points for each person sprite."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

Box = tuple[float, float, float, float]
Point = tuple[float, float]
Image = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class SpriteAnchors:
    """Sprite-pixel geometry. `eyes` are ordered image-left first."""

    face_box: Box
    eyes: tuple[Point, Point]
    head_box: Box
    body_box: Box

    @property
    def feet(self) -> Point:
        x0, _, x1, y1 = self.body_box
        return ((x0 + x1) / 2.0, y1)

    @property
    def figure_height(self) -> float:
        return self.body_box[3] - self.body_box[1]


@dataclass(frozen=True, slots=True)
class Sprite:
    name: str
    premultiplied: Image  # HxWx4 float32, BGR multiplied by alpha, 0..1
    anchors: SpriteAnchors


@dataclass(frozen=True, slots=True)
class AssetLibrary:
    sprites: Mapping[str, Sprite]
    backgrounds: Mapping[str, Image]  # HxWx3 float32 BGR, 0..1


# Face boxes and eyes measured with FaceScope's YuNet detector (see assets/index.md).
_SPRITES: dict[str, tuple[str, Box, tuple[Point, Point]]] = {
    "woman": ("person_woman.png", (452, 73, 570, 238), ((482, 139), (535, 134))),
    "man": ("person_man.png", (436, 62, 561, 245), ((470, 135), (530, 132))),
}
# Openly licensed Wikimedia Commons photos; sources and licences are in assets/index.md.
_BACKGROUNDS: dict[str, str] = {
    "office": "bg_office_coworking.jpg",
    "party": "bg_party_rooftop.jpg",
    "restaurant": "bg_restaurant_canteen.jpg",
    "street": "bg_street_shibuya.jpg",
    "zoo": "bg_zoo_bristol.jpg",
}


def make_sprite(
    name: str, bgra: NDArray[np.uint8], face_box: Box, eyes: tuple[Point, Point]
) -> Sprite:
    """Premultiply a straight-alpha BGRA image and derive head and body boxes from its alpha.

    Colour hidden under fully transparent pixels is discarded by premultiplication, so it
    can never bleed into resampled edges.
    """
    if bgra.ndim != 3 or bgra.shape[2] != 4:
        raise ValueError(f"sprite {name!r} needs a BGRA image")
    rgba = bgra.astype(np.float32) / 255.0
    alpha = rgba[:, :, 3:4]
    rgba[:, :, :3] *= alpha
    ys, xs = np.nonzero(bgra[:, :, 3] > 8)
    if xs.size == 0:
        raise ValueError(f"sprite {name!r} is fully transparent")
    body: Box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
    fx0, _, fx1, fy1 = face_box
    pad = 0.25 * (fx1 - fx0)
    head: Box = (fx0 - pad, body[1], fx1 + pad, fy1)
    return Sprite(name, rgba, SpriteAnchors(face_box, eyes, head, body))


def _read(path: Path, flags: int) -> NDArray[np.uint8]:
    image = cv2.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return np.asarray(image, dtype=np.uint8)


def load_assets(directory: Path) -> AssetLibrary:
    """Load the person sprites and backgrounds described in `assets/index.md`."""
    sprites = {
        key: make_sprite(key, _read(directory / file, cv2.IMREAD_UNCHANGED), face, eyes)
        for key, (file, face, eyes) in _SPRITES.items()
    }
    backgrounds = {
        key: _read(directory / file, cv2.IMREAD_COLOR).astype(np.float32) / 255.0
        for key, file in _BACKGROUNDS.items()
    }
    return AssetLibrary(sprites, backgrounds)
