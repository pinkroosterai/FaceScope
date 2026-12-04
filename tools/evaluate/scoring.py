"""Paired crop metrics over the retained detections in a source-bound plan."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from facescope.geometry import centered_crop_top
from facescope.plan import AppliedRect, CropPlan, ProtectedRegionEvidence

Sampling = Literal["summarized", "not summarized", "unknown"]
Queue = Literal["center_material", "rescued", "worsened", "selected_material"]
QUEUES: tuple[tuple[Queue, str], ...] = (
    ("center_material", "Worst center crops"),
    ("rescued", "Strongest FaceScope rescues"),
    ("worsened", "Made worse by FaceScope"),
    ("selected_material", "High residual FaceScope clipping"),
)
MATERIAL = Fraction(1, 10)


@dataclass(frozen=True, slots=True)
class Counts:
    observations: int = 0
    center_clipped: int = 0
    selected_clipped: int = 0
    center_material: int = 0
    selected_material: int = 0
    rescued: int = 0
    worsened: int = 0
    center_loss: Fraction = Fraction(0)
    selected_loss: Fraction = Fraction(0)

    def __add__(self, other: Counts) -> Counts:
        return Counts(
            self.observations + other.observations,
            self.center_clipped + other.center_clipped,
            self.selected_clipped + other.selected_clipped,
            self.center_material + other.center_material,
            self.selected_material + other.selected_material,
            self.rescued + other.rescued,
            self.worsened + other.worsened,
            self.center_loss + other.center_loss,
            self.selected_loss + other.selected_loss,
        )

    def percent(self, numerator: int | Fraction) -> Fraction | None:
        return 100 * Fraction(numerator) / self.observations if self.observations else None

    def queue_count(self, queue: Queue) -> int:
        if queue == "center_material":
            return self.center_material
        if queue == "selected_material":
            return self.selected_material
        return self.rescued if queue == "rescued" else self.worsened


@dataclass(frozen=True, slots=True)
class ShotScore:
    number: int
    start: int
    end: int
    start_pts: Fraction
    last_pts: Fraction
    next_pts: Fraction | None
    strategy: str
    reason: str
    evidence_frames: int
    sampling: Sampling
    counts: Counts

    @property
    def support(self) -> str:
        if self.evidence_frames == 0:
            return "no evidence"
        return "low support" if self.evidence_frames < 3 else "evidence present"


def _loss(region: ProtectedRegionEvidence, crop: AppliedRect) -> Fraction:
    width = max(0, min(region.right, crop.right) - max(region.left, crop.left))
    height = max(0, min(region.bottom, crop.bottom) - max(region.top, crop.top))
    return 1 - width * height / ((region.right - region.left) * (region.bottom - region.top))


def score_shots(
    plan: CropPlan, timestamps: Sequence[Fraction], *, analysis_window: int | None
) -> tuple[ShotScore, ...]:
    """Score validated inputs; a missing window means the evidence provenance is unknown."""
    scores: list[ShotScore] = []
    for number, shot in enumerate(plan.shots, start=1):
        start, end = shot.start_frame, shot.end_frame_exclusive
        top = Fraction(centered_crop_top(plan.source_geometry, int(shot.crop.height)))
        center = AppliedRect(shot.crop.left, top, shot.crop.right, top + shot.crop.height)
        counts = Counts()
        for region in shot.protected_regions:
            baseline = _loss(region, center)
            selected = _loss(region, shot.crop_at_frame(region.frame_index))
            counts += Counts(
                1,
                baseline > 0,
                selected > 0,
                baseline >= MATERIAL,
                selected >= MATERIAL,
                baseline >= MATERIAL and selected == 0,
                selected - baseline >= MATERIAL,
                baseline,
                selected,
            )
        sampling: Sampling = "unknown"
        if analysis_window is not None:
            sampling = "summarized" if end - start > analysis_window else "not summarized"
        scores.append(
            ShotScore(
                number,
                start,
                end,
                timestamps[start],
                timestamps[end - 1],
                timestamps[end] if end < len(timestamps) else None,
                shot.strategy.value,
                shot.reason.value,
                len({region.frame_index for region in shot.protected_regions}),
                sampling,
                counts,
            )
        )
    return tuple(scores)


def ranked(scores: Sequence[ShotScore], queue: Queue) -> list[ShotScore]:
    """Rank by affected count first, then affected share, then source order."""
    return sorted(
        (shot for shot in scores if shot.counts.queue_count(queue)),
        key=lambda shot: (
            -shot.counts.queue_count(queue),
            -Fraction(shot.counts.queue_count(queue), shot.counts.observations),
            shot.number,
        ),
    )
