"""Resource limits at the media I/O boundary, not the abstract plan geometry."""

from __future__ import annotations

from typing import cast

from facescope.errors import FaceScopeError

MAX_MEDIA_SIDE = 1920
MAX_MEDIA_PIXELS = 1920 * 1080
MAX_PROBE_BYTES = 96 * 1024 * 1024


def check_media_raster(width: int, height: int, *, label: str, error: type[FaceScopeError]) -> None:
    if max(width, height) > MAX_MEDIA_SIDE or width * height > MAX_MEDIA_PIXELS:
        raise error(
            f"{label} {width}x{height} exceeds media limits "
            f"({MAX_MEDIA_SIDE} pixels per side, {MAX_MEDIA_PIXELS} total pixels)"
        )


def check_frame_limit(max_frames: int | None, *, error: type[FaceScopeError]) -> None:
    if max_frames is not None and (type(cast(object, max_frames)) is not int or max_frames <= 0):
        raise error("max_frames must be a positive integer or None")


def check_frame_count(count: int, max_frames: int | None, *, error: type[FaceScopeError]) -> None:
    if max_frames is not None and count > max_frames:
        raise error(f"Video frame inventory {count} exceeds limit {max_frames}")
