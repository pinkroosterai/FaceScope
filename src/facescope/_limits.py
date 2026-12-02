"""Resource limits at the media I/O boundary, not the abstract plan geometry."""

from __future__ import annotations

from facescope.errors import FaceScopeError

MAX_MEDIA_SIDE = 1920
MAX_MEDIA_PIXELS = 1920 * 1080
MAX_VIDEO_FRAMES = 180_000
MAX_PROBE_BYTES = 96 * 1024 * 1024


def check_media_raster(width: int, height: int, *, label: str, error: type[FaceScopeError]) -> None:
    if max(width, height) > MAX_MEDIA_SIDE or width * height > MAX_MEDIA_PIXELS:
        raise error(
            f"{label} {width}x{height} exceeds media limits "
            f"({MAX_MEDIA_SIDE} pixels per side, {MAX_MEDIA_PIXELS} total pixels)"
        )


def check_frame_count(count: int, *, error: type[FaceScopeError]) -> None:
    if count > MAX_VIDEO_FRAMES:
        raise error(f"Video frame inventory {count} exceeds limit {MAX_VIDEO_FRAMES}")
