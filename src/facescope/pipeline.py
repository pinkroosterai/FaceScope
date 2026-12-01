"""End-to-end offline video planning pipeline connecting inspection, analysis, and static crop."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from fractions import Fraction

from facescope.analysis import (
    YUNET_MODEL_SHA256,
    CutDetector,
    FaceDetector,
    TrackingConfig,
    analyze_video,
)
from facescope.inspection import InspectedSource, inspect_mkv_source
from facescope.plan import CropPlan, GridSpec
from facescope.planner import ImportanceWeights, plan_static_shots


@dataclass(frozen=True, slots=True)
class PlanningResult:
    """Result of end-to-end static planning for one MKV source."""

    plan: CropPlan
    inspected: InspectedSource
    analysis_seconds: float


def plan_video(
    source_path: str | os.PathLike[str],
    *,
    target_dar: Fraction = Fraction(16, 9),
    output_grid: GridSpec | None = None,
    model_path: str | os.PathLike[str] | None = None,
    face_detector: FaceDetector | None = None,
    cut_detector: CutDetector | None = None,
    canvas_size: tuple[int, int] | None = None,
    tracking_config: TrackingConfig | None = None,
    importance_weights: ImportanceWeights | None = None,
    expected_model_sha256: str | None = YUNET_MODEL_SHA256,
) -> PlanningResult:
    """Inspect source media, detect cuts/faces on CPU, and return a validated CropPlan."""
    resolved_grid = GridSpec(x_step=2, y_step=2) if output_grid is None else output_grid
    inspected = inspect_mkv_source(source_path)

    started = time.perf_counter()
    shot_ranges, observations = analyze_video(
        inspected,
        face_detector=face_detector,
        model_path=model_path,
        cut_detector=cut_detector,
        canvas_size=canvas_size,
        tracking_config=tracking_config,
        expected_model_sha256=expected_model_sha256,
    )
    analysis_seconds = time.perf_counter() - started

    plan = plan_static_shots(
        source=inspected.source_identity,
        stream=inspected.stream_identity,
        source_geometry=inspected.source_geometry,
        target_dar=target_dar,
        output_grid=resolved_grid,
        shot_ranges=shot_ranges,
        observations=observations,
        weights=importance_weights,
    )
    return PlanningResult(plan=plan, inspected=inspected, analysis_seconds=analysis_seconds)
