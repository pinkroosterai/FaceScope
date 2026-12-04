"""Declarative scene description: keyframed tracks, figures, camera, shots and rasters."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from itertools import pairwise
from typing import Literal

Easing = Literal["linear", "smooth", "hold"]
Attach = Literal["screen", "world"]


@dataclass(frozen=True, slots=True)
class Track:
    """Piecewise interpolated value over shot-local time in seconds."""

    keys: tuple[tuple[float, float], ...]
    easing: Easing = "smooth"

    def __post_init__(self) -> None:
        if not self.keys:
            raise ValueError("a track needs at least one keyframe")
        if any(b[0] <= a[0] for a, b in pairwise(self.keys)):
            raise ValueError("keyframe times must strictly increase")

    def at(self, t: float) -> float:
        first_t, first_v = self.keys[0]
        if t <= first_t:
            return first_v
        for (t0, v0), (t1, v1) in pairwise(self.keys):
            if t <= t1:
                if self.easing == "hold":
                    return v0
                u = (t - t0) / (t1 - t0)
                if self.easing == "smooth":
                    u = u * u * (3.0 - 2.0 * u)
                return v0 + (v1 - v0) * u
        return self.keys[-1][1]


def const(value: float) -> Track:
    """A track that never changes."""
    return Track(((0.0, value),))


def keys(*pairs: tuple[float, float], easing: Easing = "smooth") -> Track:
    """Build a track from `(time, value)` pairs."""
    return Track(tuple(pairs), easing)


@dataclass(frozen=True, slots=True)
class Figure:
    """One composited person.

    Positions place the figure's feet point (bottom centre of its opaque area).
    With `attach="screen"` units are canvas heights (x runs 0..DAR); with
    `attach="world"` units are background heights, so the figure moves with the camera.
    `height` is the full figure height in the same units. `brightness` scales the
    figure's colour (1 = as photographed) without touching the background.
    """

    sprite: str
    x: Track
    y: Track
    height: Track
    rotation: Track = field(default_factory=lambda: const(0.0))
    mirror: bool = False
    bob_amplitude: float = 0.0
    bob_rate: float = 2.0
    attach: Attach = "screen"
    shadow: bool = True
    subject: str = ""
    brightness: Track = field(default_factory=lambda: const(1.0))


@dataclass(frozen=True, slots=True)
class Occluder:
    """A feathered solid rectangle drawn in front of all figures (screen units)."""

    x0: float
    y0: float
    x1: float
    y1: float
    color_bgr: tuple[float, float, float] = (0.1, 0.1, 0.1)
    feather: float = 0.005


@dataclass(frozen=True, slots=True)
class Camera:
    """Window into a background image.

    `center_x`/`center_y` are normalised background coordinates (0..1); `view_height` is
    the fraction of the background height shown. The window is clamped inside the image.
    `blur` and `shake` are in canvas heights.
    """

    background: str
    center_x: Track = field(default_factory=lambda: const(0.5))
    center_y: Track = field(default_factory=lambda: const(0.5))
    view_height: Track = field(default_factory=lambda: const(1.0))
    blur: float = 0.0
    shake: float = 0.0


@dataclass(frozen=True, slots=True)
class Shot:
    """One shot. `dissolve_in` cross-fades from the previous shot over its first seconds;
    the previous shot keeps running underneath until the dissolve ends."""

    duration: float
    camera: Camera
    figures: tuple[Figure, ...] = ()
    occluders: tuple[Occluder, ...] = ()
    grain: float = 2.0
    dissolve_in: float = 0.0


@dataclass(frozen=True, slots=True)
class Raster:
    """Stored raster and sample aspect ratio; display width is `stored_width * sar`."""

    stored_width: int
    height: int
    sar: Fraction = Fraction(1)

    def __post_init__(self) -> None:
        if self.stored_width % 2 or self.height % 2:
            raise ValueError("yuv420p output needs even raster dimensions")
        if (self.stored_width * self.sar).denominator != 1:
            raise ValueError("display width must be a whole number of pixels")

    @property
    def display_width(self) -> int:
        return int(self.stored_width * self.sar)

    def halved(self) -> Raster:
        def even(v: int) -> int:
            return max(2, (v // 2) // 2 * 2)

        return Raster(even(self.stored_width), even(self.height), self.sar)


SQUARE_1080 = Raster(1440, 1080)
PAL_ANAMORPHIC = Raster(720, 576, Fraction(16, 15))


@dataclass(frozen=True, slots=True)
class Scene:
    id: str
    title: str
    challenge: str
    shots: tuple[Shot, ...]
    raster: Raster = SQUARE_1080
    fps: int = 25
    seed: int = 0
