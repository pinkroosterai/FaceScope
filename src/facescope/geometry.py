"""Display-to-stored geometry and legal crop/output raster selection."""

from __future__ import annotations

import math
from collections.abc import Iterable
from fractions import Fraction
from typing import TYPE_CHECKING

from facescope.errors import FaceScopeError, PlanValidationError
from facescope.rationals import encode_rational, require_positive_rational

if TYPE_CHECKING:
    from facescope.plan import GridSpec, SourceGeometry, TargetSpec


def output_pixel_format(
    grid: GridSpec, *, error: type[FaceScopeError] = PlanValidationError
) -> str:
    """Return the encoder's 8-bit pixel format for a supported output grid."""
    if (grid.x_step, grid.y_step) == (2, 2):
        return "yuv420p"
    if (grid.x_step, grid.y_step) == (2, 1):
        return "yuv422p"
    if (grid.x_step, grid.y_step) == (1, 1):
        return "yuv444p"
    raise error(f"Unsupported output raster chroma grid {grid}")


def display_to_stored_x(x_display: Fraction, sar: Fraction) -> Fraction:
    """Convert a display-space horizontal coordinate into stored pixel columns."""
    require_positive_rational(sar, field="sar")
    return x_display / sar


def stored_to_display_x(x_stored: Fraction | int, sar: Fraction) -> Fraction:
    """Convert a stored pixel column coordinate into display-space horizontal units."""
    require_positive_rational(sar, field="sar")
    return Fraction(x_stored) * sar


def select_output_raster(
    source_geometry: SourceGeometry,
    target_dar: Fraction,
    output_grid: GridSpec,
) -> TargetSpec:
    """Choose the legal exact-DAR output raster nearest source display width (smaller on ties)."""
    from facescope.plan import TargetSpec

    dar = require_positive_rational(target_dar, field="target_dar")
    if output_grid.x_step <= 0 or output_grid.y_step <= 0:
        raise PlanValidationError("output_grid steps must be > 0")
    if dar < source_geometry.active_dar:
        raise PlanValidationError(
            f"target_dar ({encode_rational(dar)}) cannot be narrower than "
            f"source DAR ({encode_rational(source_geometry.active_dar)})"
        )

    p = dar.numerator
    q = dar.denominator
    k_step = math.lcm(
        output_grid.x_step // math.gcd(p, output_grid.x_step),
        output_grid.y_step // math.gcd(q, output_grid.y_step),
    )
    w_step = k_step * p
    h_step = k_step * q

    display_w = source_geometry.active_display_width
    m_floor = max(1, int(display_w // w_step))
    candidates = [m_floor]
    if m_floor * w_step < display_w:
        candidates.append(m_floor + 1)

    best_m = min(
        candidates,
        key=lambda m: (abs(Fraction(m * w_step, 1) - display_w), m),
    )
    return TargetSpec(
        dar=dar,
        output_width=best_m * w_step,
        output_height=best_m * h_step,
        grid=output_grid,
    )


def select_crop_height(source_geometry: SourceGeometry, target_dar: Fraction) -> int:
    """Select the nearest chroma-aligned source crop height (taller on exact tie)."""
    dar = require_positive_rational(target_dar, field="target_dar")
    if dar < source_geometry.active_dar:
        raise PlanValidationError(
            f"target_dar ({encode_rational(dar)}) cannot be narrower than "
            f"source DAR ({encode_rational(source_geometry.active_dar)})"
        )
    if dar == source_geometry.active_dar:
        return source_geometry.stored_height

    y_step = source_geometry.grid.y_step
    ideal_height = source_geometry.active_display_width / dar
    step_count = int(ideal_height // y_step)
    candidates: list[int] = []
    for candidate in (step_count * y_step, (step_count + 1) * y_step):
        if y_step <= candidate <= source_geometry.stored_height and candidate not in candidates:
            candidates.append(candidate)
    if not candidates:
        candidates.append(min(source_geometry.stored_height, y_step))

    return min(
        candidates,
        key=lambda h: (abs(Fraction(h, 1) - ideal_height), -h),
    )


def legal_crop_tops(source_geometry: SourceGeometry, crop_height: int) -> range:
    """Enumerate all chroma-aligned top row indices for a given aligned crop height."""
    y_step = source_geometry.grid.y_step
    if crop_height <= 0 or crop_height > source_geometry.stored_height or crop_height % y_step != 0:
        raise PlanValidationError(
            f"Illegal crop_height={crop_height} for stored_height={source_geometry.stored_height}, "
            f"y_step={y_step}"
        )
    max_top = source_geometry.stored_height - crop_height
    return range(0, max_top + 1, y_step)


def centered_crop_top(
    source_geometry: SourceGeometry,
    crop_height: int,
    candidates: Iterable[int] | None = None,
) -> int:
    """Pick the candidate crop top nearest vertical center, uppermost (smallest y) on tie."""
    pool = list(legal_crop_tops(source_geometry, crop_height) if candidates is None else candidates)
    if not pool:
        raise PlanValidationError("No candidate crop top positions provided")
    center_top = Fraction(source_geometry.stored_height - crop_height, 2)
    return min(pool, key=lambda y: (abs(Fraction(y, 1) - center_top), y))
