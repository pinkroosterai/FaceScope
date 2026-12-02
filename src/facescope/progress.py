"""Optional per-call execution control for library consumers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from time import monotonic

from facescope.errors import CancelledError


class ProgressStage(StrEnum):
    """Stages reported by FaceScope operations."""

    PROBING = "probing"
    REMUX = "remux"
    PLANNING = "planning"
    ENCODING = "encoding"
    VERIFYING = "verifying"


@dataclass(frozen=True, slots=True)
class ProgressEvent:
    """A stage notification, optionally with a frame counter and total."""

    stage: ProgressStage
    frames_done: int | None = None
    frames_total: int | None = None


class ExecutionControl:
    """Internal state owned by one operation, never shared across calls."""

    def __init__(
        self,
        progress: Callable[[ProgressEvent], None] | None,
        cancel: Callable[[], bool] | None,
    ) -> None:
        self.progress = progress
        self.cancel = cancel
        self._stage: ProgressStage | None = None
        self._last = 0.0

    def check(self) -> None:
        if self.cancel is not None and self.cancel():
            raise CancelledError("FaceScope operation cancelled")

    def report(self, event: ProgressEvent) -> None:
        self.check()
        now = monotonic()
        if self.progress is not None and (event.stage != self._stage or now - self._last >= 0.5):
            self._stage, self._last = event.stage, now
            self.progress(event)
        self.check()
