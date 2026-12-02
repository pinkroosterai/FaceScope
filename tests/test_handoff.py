from collections.abc import Iterable
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from numpy.typing import NDArray

from facescope import (
    AnalysisError,
    CancelledError,
    PlanningClip,
    ProgressEvent,
    ProgressStage,
    SourceIdentity,
    StreamIdentity,
    dump_crop_export_json,
    load_crop_export_json,
    plan_frames,
    validate_crop_export,
)
from facescope.analysis import RawDetection
from facescope.errors import PlanValidationError, PlanVersionError, SourceMismatchError

CLIP = PlanningClip(
    SourceIdentity("sha256:" + "1" * 64, 42),
    StreamIdentity(0, "ffv1"),
    "sha256:" + "2" * 64,
    48,
    64,
    "yuv420p",
    Fraction(4, 3),
    Fraction(24000, 1001),
    8,
)


class EmptyDetector:
    input_size = (64, 64)

    def detect(self, canvas_bgr: NDArray[np.uint8]) -> tuple[RawDetection, ...]:
        return ()


class EarlyCut:
    def detect_cuts(
        self, frames_bgr: Iterable[NDArray[np.uint8]], *, frame_rate: Fraction, frame_count: int
    ) -> tuple[tuple[int, int], ...]:
        assert frame_rate == CLIP.frame_rate
        assert frame_count == 8
        return ((0, 3), (3, 8))


def _frames(count: int = 8) -> list[NDArray[np.uint8]]:
    return [np.zeros((64, 48, 3), dtype=np.uint8) for _ in range(count)]


def test_bound_frame_plan_round_trip() -> None:
    events: list[ProgressEvent] = []
    plan = plan_frames(
        iter(_frames()),
        clip=CLIP,
        face_detector=EmptyDetector(),
        cut_detector=EarlyCut(),
        progress=events.append,
    )
    assert events[0] == ProgressEvent(ProgressStage.PLANNING, 0, 8)
    assert plan.with_center_crop_override([0]).shots[1] == plan.shots[1]
    exported = plan.export_static()
    assert (exported.output_width, exported.output_height) == (64, 36)
    assert [
        (s.start_frame, s.end_frame_exclusive, s.left, s.top, s.width, s.height)
        for s in exported.spans
    ] == [(0, 3, 0, 14, 48, 36), (3, 8, 0, 14, 48, 36)]
    raw = dump_crop_export_json(exported)
    assert load_crop_export_json(raw, expected_clip=CLIP) == exported
    for other in (
        replace(CLIP, graph_sha256="sha256:" + "3" * 64),
        replace(CLIP, source=replace(CLIP.source, byte_size=43)),
        replace(CLIP, stream=replace(CLIP.stream, stream_index=1)),
        replace(CLIP, frame_count=9),
    ):
        with pytest.raises(SourceMismatchError):
            load_crop_export_json(raw, expected_clip=other)
    for first in (
        replace(exported.spans[0], top=15),
        replace(exported.spans[0], top=30),
        replace(exported.spans[0], end_frame_exclusive=2),
    ):
        with pytest.raises(PlanValidationError):
            validate_crop_export(
                replace(exported, spans=(first, exported.spans[1])), expected_clip=CLIP
            )
    with pytest.raises(PlanVersionError):
        load_crop_export_json(raw.replace('"version": 1', '"version": 2'), expected_clip=CLIP)
    with pytest.raises(PlanValidationError, match="square pixels"):
        load_crop_export_json(raw.replace('"1/1"', '"4/3"'), expected_clip=CLIP)
    with pytest.raises(PlanValidationError, match="motion"):
        replace(
            plan, shots=(replace(plan.shots[0], applied_tops=(0, 2, 4)), plan.shots[1])
        ).export_static()
    with pytest.raises(PlanValidationError, match="composition"):
        replace(
            plan, shots=(replace(plan.shots[0], composed_top=12), plan.shots[1])
        ).export_static()


@pytest.mark.parametrize("count", [7, 9])
def test_frame_feed_count_is_checked_despite_early_cut(count: int) -> None:
    with pytest.raises(AnalysisError, match=r"Frame feed (declared|exceeds)"):
        plan_frames(
            _frames(count), clip=CLIP, face_detector=EmptyDetector(), cut_detector=EarlyCut()
        )


def test_frame_feed_shape_dtype_and_cancellation() -> None:
    for bad in (np.zeros((64, 46, 3), dtype=np.uint8), np.zeros((64, 48, 3), dtype=np.float32)):
        with pytest.raises(AnalysisError, match="uint8 BGR"):
            plan_frames([bad], clip=CLIP, face_detector=EmptyDetector(), cut_detector=EarlyCut())  # type: ignore[arg-type]
    with pytest.raises(CancelledError):
        plan_frames([], clip=CLIP, face_detector=EmptyDetector(), cancel=lambda: True)
