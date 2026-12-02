"""Unit tests and independent exhaustive score oracle for Phase 2 static crop selection."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import pytest

from facescope import (
    CompositionReason,
    CropReason,
    FaceObservation,
    GridSpec,
    ImportanceWeights,
    PlanValidationError,
    ShotPlan,
    ShotStrategy,
    SourceGeometry,
    SourceIdentity,
    StreamIdentity,
    legal_crop_tops,
    plan_static_shot,
    plan_static_shots,
    retained_vertical_fraction,
    select_crop_height,
    select_output_raster,
)
from facescope.errors import InvalidCandidateError
from facescope.motion import measure_motion
from facescope.planner import refine_fixed_shot, select_applied_shot

_DUMMY_SOURCE = SourceIdentity(content_sha256="sha256:" + ("b" * 64), byte_size=2048)
_DUMMY_STREAM = StreamIdentity(stream_index=0, codec_name="ffv1")


def _independent_best_crop_oracle(
    *,
    stored_height: int,
    crop_height: int,
    y_step: int,
    regions: list[tuple[int, int, Fraction, Fraction, Fraction]],
) -> tuple[int, Fraction, list[tuple[int, int, Fraction]]]:
    """Exhaustively score every legal y independently of facescope.planner.

    Each region tuple is (frame_index, track_id, top, bottom, weight).
    Returns (best_top, best_score, clipped_list_with_retained_fraction).
    """
    center_top = Fraction(stored_height - crop_height, 2)
    best_top: int | None = None
    best_key: tuple[Fraction, Fraction, int] | None = None
    best_score = Fraction(0, 1)

    for y in range(0, stored_height - crop_height + 1, y_step):
        total = Fraction(0, 1)
        for _, _, r_top, r_bot, weight in regions:
            overlap = max(
                Fraction(0, 1),
                min(r_bot, Fraction(y + crop_height, 1)) - max(r_top, Fraction(y, 1)),
            )
            frac = overlap / (r_bot - r_top)
            total += weight * frac
        key = (-total, abs(Fraction(y, 1) - center_top), y)
        if best_key is None or key < best_key:
            best_key = key
            best_top = y
            best_score = total

    assert best_top is not None
    clipped: list[tuple[int, int, Fraction]] = []
    for frame_idx, track_id, r_top, r_bot, _ in regions:
        overlap = max(
            Fraction(0, 1),
            min(r_bot, Fraction(best_top + crop_height, 1)) - max(r_top, Fraction(best_top, 1)),
        )
        frac = overlap / (r_bot - r_top)
        if frac < 1:
            clipped.append((frame_idx, track_id, frac))
    return best_top, best_score, clipped


def test_no_face_centers_and_breaks_position_tie_uppermost() -> None:
    geom = SourceGeometry(
        stored_width=640,
        stored_height=480,
        sar=Fraction(1, 1),
        frame_count=10,
        grid=GridSpec(x_step=2, y_step=2),
    )
    target = select_output_raster(geom, Fraction(16, 9), GridSpec(x_step=2, y_step=2))
    assert (target.output_width, target.output_height) == (640, 360)

    shot = plan_static_shot(
        start_frame=0,
        end_frame_exclusive=10,
        source_geometry=geom,
        target=target,
        observations=(),
    )
    assert shot.reason == CropReason.CENTERED_NO_FACES
    assert shot.strategy == ShotStrategy.STATIC
    assert (shot.crop.top, shot.crop.bottom) == (Fraction(60, 1), Fraction(420, 1))

    # Height tie case: ideal height = 361 under y_step=2 -> chooses 362 (more coverage)
    # Center top = (480 - 362) / 2 = 59 -> tie between 58 and 60 -> chooses 58 (uppermost)
    tie_geom = SourceGeometry(
        stored_width=722,
        stored_height=480,
        sar=Fraction(8, 9),
        frame_count=10,
        grid=GridSpec(x_step=2, y_step=2),
    )
    assert select_crop_height(tie_geom, Fraction(16, 9)) == 362
    tie_target = select_output_raster(tie_geom, Fraction(16, 9), GridSpec(x_step=2, y_step=2))
    tie_shot = plan_static_shot(
        start_frame=0,
        end_frame_exclusive=10,
        source_geometry=tie_geom,
        target=tie_target,
        observations=(),
    )
    assert (tie_shot.crop.top, tie_shot.crop.bottom) == (Fraction(58, 1), Fraction(420, 1))


def test_output_raster_tie_chooses_smaller() -> None:
    # 656x480 SAR 1/1: legal 16:9 2x2 rasters are multiples of (32, 18).
    # 656 is midway between 640 (20*32) and 672 (21*32) -> chooses 640x360.
    geom = SourceGeometry(
        stored_width=656,
        stored_height=480,
        sar=Fraction(1, 1),
        frame_count=5,
        grid=GridSpec(x_step=2, y_step=2),
    )
    target = select_output_raster(geom, Fraction(16, 9), GridSpec(x_step=2, y_step=2))
    assert (target.output_width, target.output_height) == (640, 360)


def test_off_center_feasible_face_retained_where_center_clips() -> None:
    geom = SourceGeometry(
        stored_width=640,
        stored_height=480,
        sar=Fraction(1, 1),
        frame_count=6,
        grid=GridSpec(x_step=2, y_step=2),
    )
    target = select_output_raster(geom, Fraction(16, 9), GridSpec(x_step=2, y_step=2))
    # Center crop is [60, 420). Face [10, 110) is clipped by center crop, retained by [10, 370).
    obs = [
        FaceObservation(
            frame_index=f,
            track_id=0,
            left=Fraction(240, 1),
            top=Fraction(10, 1),
            right=Fraction(340, 1),
            bottom=Fraction(110, 1),
            confidence=Fraction(9, 10),
        )
        for f in range(6)
    ]
    shot = plan_static_shot(
        start_frame=0,
        end_frame_exclusive=6,
        source_geometry=geom,
        target=target,
        observations=obs,
    )
    assert shot.reason == CropReason.ALL_FACES_RETAINED
    assert shot.clipped_observations == ()
    # Nearest feasible top to center (60) that keeps [10, 110) is top=10 ([10, 370))
    assert (shot.crop.top, shot.crop.bottom) == (Fraction(10, 1), Fraction(370, 1))


def test_incompatible_heights_confirmed_by_independent_score_oracle() -> None:
    geom = SourceGeometry(
        stored_width=640,
        stored_height=480,
        sar=Fraction(1, 1),
        frame_count=4,
        grid=GridSpec(x_step=2, y_step=2),
    )
    target = select_output_raster(geom, Fraction(16, 9), GridSpec(x_step=2, y_step=2))

    # Track 0 appears on all 4 frames near top; Track 1 appears once near bottom.
    # Span [12, 468) = 456 > 360, so no fixed crop can contain both.
    obs = [
        FaceObservation(
            frame_index=f,
            track_id=0,
            left=Fraction(100, 1),
            top=Fraction(12, 1),
            right=Fraction(260, 1),
            bottom=Fraction(172, 1),
            confidence=Fraction(9, 10),
        )
        for f in range(4)
    ] + [
        FaceObservation(
            frame_index=2,
            track_id=1,
            left=Fraction(400, 1),
            top=Fraction(408, 1),
            right=Fraction(460, 1),
            bottom=Fraction(468, 1),
            confidence=Fraction(7, 10),
        )
    ]

    shot = plan_static_shot(
        start_frame=0,
        end_frame_exclusive=4,
        source_geometry=geom,
        target=target,
        observations=obs,
    )
    assert shot.reason == CropReason.INFEASIBLE_BEST_RETENTION
    assert sum(r.weight for r in shot.protected_regions) == Fraction(1, 1)

    oracle_regions = [
        (r.frame_index, r.track_id, r.top, r.bottom, r.weight) for r in shot.protected_regions
    ]
    oracle_top, oracle_score, oracle_clipped = _independent_best_crop_oracle(
        stored_height=480,
        crop_height=360,
        y_step=2,
        regions=oracle_regions,
    )
    assert shot.crop.top == Fraction(oracle_top, 1)
    assert shot.crop.bottom == Fraction(oracle_top + 360, 1)

    actual_score = sum(
        (
            r.weight * retained_vertical_fraction(r.top, r.bottom, int(shot.crop.top), 360)
            for r in shot.protected_regions
        ),
        start=Fraction(0, 1),
    )
    assert actual_score == oracle_score
    assert [
        (c.frame_index, c.track_id, c.retained_fraction) for c in shot.clipped_observations
    ] == oracle_clipped
    assert len(shot.clipped_observations) == 1
    assert shot.clipped_observations[0].track_id == 1


def test_continuous_feasible_but_chroma_grid_infeasible() -> None:
    # Crop height 360, face at [41, 401] -> only continuous feasible y is 41, which is odd!
    geom = SourceGeometry(
        stored_width=640,
        stored_height=480,
        sar=Fraction(1, 1),
        frame_count=2,
        grid=GridSpec(x_step=2, y_step=2),
    )
    target = select_output_raster(geom, Fraction(16, 9), GridSpec(x_step=2, y_step=2))
    obs = [
        FaceObservation(
            frame_index=0,
            track_id=0,
            left=Fraction(100, 1),
            top=Fraction(41, 1),
            right=Fraction(220, 1),
            bottom=Fraction(401, 1),
            confidence=Fraction(1, 1),
        )
    ]
    shot = plan_static_shot(
        start_frame=0,
        end_frame_exclusive=2,
        source_geometry=geom,
        target=target,
        observations=obs,
    )
    assert shot.reason == CropReason.INFEASIBLE_BEST_RETENTION
    # y=40 and y=42 both retain 359/360; center_top=60 -> y=42 is closer to center than y=40!
    assert shot.crop.top == Fraction(42, 1)
    assert shot.clipped_observations[0].retained_fraction == Fraction(359, 360)


def test_equivalent_display_pictures_with_distinct_sars_agree() -> None:
    # All three represent exact 640x480 display geometry.
    square = SourceGeometry(640, 480, Fraction(1, 1), 6, GridSpec(2, 2))
    anamorphic_wide = SourceGeometry(320, 480, Fraction(2, 1), 6, GridSpec(2, 2))
    anamorphic_dvd = SourceGeometry(720, 480, Fraction(8, 9), 6, GridSpec(2, 2))

    obs = [
        FaceObservation(
            frame_index=0,
            track_id=0,
            left=Fraction(120, 1),
            top=Fraction(20, 1),
            right=Fraction(240, 1),
            bottom=Fraction(140, 1),
            confidence=Fraction(4, 5),
        ),
        FaceObservation(
            frame_index=3,
            track_id=1,
            left=Fraction(300, 1),
            top=Fraction(250, 1),
            right=Fraction(380, 1),
            bottom=Fraction(330, 1),
            confidence=Fraction(9, 10),
        ),
    ]

    plans = [
        plan_static_shots(
            source=_DUMMY_SOURCE,
            stream=_DUMMY_STREAM,
            source_geometry=geom,
            target_dar=Fraction(16, 9),
            output_grid=GridSpec(2, 2),
            shot_ranges=[(0, 3), (3, 6)],
            observations=obs,
        )
        for geom in (square, anamorphic_wide, anamorphic_dvd)
    ]

    for plan in plans[1:]:
        assert plan.target == plans[0].target
        assert [s.crop for s in plan.shots] == [s.crop for s in plans[0].shots]
        assert [s.reason for s in plan.shots] == [s.reason for s in plans[0].shots]
        assert [s.protected_regions for s in plan.shots] == [
            s.protected_regions for s in plans[0].shots
        ]


def test_equal_dar_requires_full_frame_even_with_faces() -> None:
    geom = SourceGeometry(1280, 720, Fraction(1, 1), 4, GridSpec(2, 2))
    plan = plan_static_shots(
        source=_DUMMY_SOURCE,
        stream=_DUMMY_STREAM,
        source_geometry=geom,
        target_dar=Fraction(16, 9),
        output_grid=GridSpec(2, 2),
        shot_ranges=[(0, 4)],
        observations=[
            FaceObservation(
                frame_index=1,
                track_id=0,
                left=Fraction(200, 1),
                top=Fraction(100, 1),
                right=Fraction(400, 1),
                bottom=Fraction(300, 1),
                confidence=Fraction(1, 1),
            )
        ],
    )
    assert plan.shots[0].crop.top == Fraction(0, 1)
    assert plan.shots[0].crop.bottom == Fraction(720, 1)
    assert plan.shots[0].reason == CropReason.ALL_FACES_RETAINED


def test_degenerate_weights_handling() -> None:
    geom = SourceGeometry(640, 480, Fraction(1, 1), 4, GridSpec(2, 2))
    target = select_output_raster(geom, Fraction(16, 9), GridSpec(2, 2))
    # Two incompatible faces: top is tiny/brief/high-conf; bottom is huge/persistent/low-conf
    obs = [
        FaceObservation(
            0, 0, Fraction(100), Fraction(10), Fraction(140), Fraction(50), Fraction(1, 1)
        ),
        FaceObservation(
            0, 1, Fraction(200), Fraction(400), Fraction(320), Fraction(470), Fraction(1, 5)
        ),
        FaceObservation(
            1, 1, Fraction(200), Fraction(400), Fraction(320), Fraction(470), Fraction(1, 5)
        ),
        FaceObservation(
            2, 1, Fraction(200), Fraction(400), Fraction(320), Fraction(470), Fraction(1, 5)
        ),
    ]

    # All-zero degenerate weights -> uniform 1/4 per observation (so bottom track with 3 obs wins)
    zero_shot = plan_static_shot(
        start_frame=0,
        end_frame_exclusive=4,
        source_geometry=geom,
        target=target,
        observations=obs,
        weights=ImportanceWeights(Fraction(0), Fraction(0), Fraction(0)),
    )
    assert all(r.weight == Fraction(1, 4) for r in zero_shot.protected_regions)
    assert (zero_shot.crop.top, zero_shot.crop.bottom) == (Fraction(110, 1), Fraction(470, 1))

    # Confidence-only weights -> single observation vs three observations:
    # top=1.0 vs bottom=3*0.2=0.6 -> top wins!
    conf_shot = plan_static_shot(
        start_frame=0,
        end_frame_exclusive=4,
        source_geometry=geom,
        target=target,
        observations=obs,
        weights=ImportanceWeights(Fraction(0), Fraction(0), Fraction(1)),
    )
    assert conf_shot.crop.top == Fraction(10, 1)

    # Negative weight rejected
    with pytest.raises(PlanValidationError):
        plan_static_shot(
            start_frame=0,
            end_frame_exclusive=4,
            source_geometry=geom,
            target=target,
            observations=obs,
            weights=ImportanceWeights(Fraction(-1), Fraction(1), Fraction(1)),
        )


def test_legal_crop_tops_validation() -> None:
    geom = SourceGeometry(640, 480, Fraction(1, 1), 4, GridSpec(2, 2))
    assert list(legal_crop_tops(geom, 480)) == [0]
    with pytest.raises(PlanValidationError):
        legal_crop_tops(geom, 361)


_MOTION_GEOM = SourceGeometry(16, 16, Fraction(1), 6, GridSpec(2, 2))
_UPPER = [(0, 0), (1, 0), (2, 0)]


def _motion_static(
    observations: list[tuple[int, int]],
    *,
    extra_upper: tuple[Fraction, ...] = (),
    end: int = 6,
) -> ShotPlan:
    # The upper track is [0,4); all other tracks are [12,16). Crop height is eight.
    observations_and_weights = [(f, track, Fraction(1)) for f, track in observations]
    observations_and_weights += [(3 + i % 2, 0, c) for i, c in enumerate(extra_upper)]
    faces = [
        FaceObservation(
            f,
            track,
            Fraction(0),
            Fraction(12 if track else 0),
            Fraction(4),
            Fraction(16 if track else 4),
            confidence,
        )
        for f, track, confidence in observations_and_weights
    ]
    return plan_static_shot(
        start_frame=0,
        end_frame_exclusive=end,
        source_geometry=_MOTION_GEOM,
        target=select_output_raster(_MOTION_GEOM, Fraction(2), GridSpec(2, 2)),
        observations=faces,
        weights=ImportanceWeights(Fraction(0), Fraction(0), Fraction(1)),
    )


def _select(
    static: ShotPlan,
    tops: tuple[int, ...],
    *,
    speed: Fraction = Fraction(2),
    acceleration: Fraction = Fraction(2),
) -> ShotPlan:
    return select_applied_shot(
        static,
        tops,
        source_geometry=_MOTION_GEOM,
        shot_timestamps=tuple(Fraction(7 + i) for i in range(static.end_frame_exclusive)),
        max_speed=speed,
        max_acceleration=acceleration,
    )


@pytest.mark.parametrize(
    ("observations", "extra_upper", "tops", "gain", "clips", "moves"),
    [
        ([(3, 1), (4, 1)], (), (0, 0, 0, 8, 8, 8), Fraction(2, 5), 0, True),
        ([(3, 1), (4, 1)], (Fraction(1),) * 2, (0, 0, 0, 8, 8, 8), Fraction(0), 2, False),
        ([(3, 1)], (), (0, 0, 0, 8, 8, 8), Fraction(1, 4), 0, False),
        ([(3, 1), (5, 1)], (), (0, 0, 0, 8, 8, 8), Fraction(2, 5), 0, False),
        ([(3, 1), (4, 2)], (), (0, 0, 0, 8, 8, 8), Fraction(2, 5), 0, False),
        ([(3, 1), (4, 1)], (), (0, 0, 0, 8, 6, 8), Fraction(3, 10), 1, False),
        ([(3, 1), (4, 1)], (), (0, 0, 0, 6, 6, 6), Fraction(1, 5), 2, False),
        ([(3, 1), (4, 1)], (Fraction(1, 3),) * 3, (0, 0, 0, 8, 8, 8), Fraction(1, 6), 3, False),
        ([(3, 1), (4, 1), (4, 2)], (), (0, 0, 0, 8, 8, 8), Fraction(1, 2), 0, True),
    ],
)
def test_applied_selection_against_hand_scored_oracle(
    observations: list[tuple[int, int]],
    extra_upper: tuple[Fraction, ...],
    tops: tuple[int, ...],
    gain: Fraction,
    clips: int,
    moves: bool,
) -> None:
    static = _motion_static(_UPPER + observations, extra_upper=extra_upper)
    assert static.crop.top == 0
    assert len(static.clipped_observations) == len(observations)
    # Independent row counting: integer observation/crop edges and unit-height rows.
    retained = [
        Fraction(
            sum(
                tops[reg.frame_index] <= row < tops[reg.frame_index] + 8
                for row in range(int(reg.top), int(reg.bottom))
            ),
            4,
        )
        for reg in static.protected_regions
    ]
    assert (
        sum(
            r.weight * (value - (r.track_id == 0))
            for r, value in zip(static.protected_regions, retained, strict=True)
        )
        == gain
    )
    assert sum(value != 1 for value in retained) == clips
    result = _select(static, tops)
    assert result.crop == static.crop
    assert result.protected_regions == static.protected_regions
    assert result.reason == (CropReason.MOTION_SELECTED if moves else CropReason.INSUFFICIENT_GAIN)
    assert result.applied_tops == (tops if moves else ())
    assert len(result.clipped_observations) == (clips if moves else len(observations))


def test_static_short_circuits_do_not_need_a_candidate() -> None:
    for static in (
        _motion_static([]),
        _motion_static(_UPPER),
        _motion_static([(0, 0), (0, 1)], end=1),
    ):
        assert _select(static, ()) is static


def test_aligned_path_limit_failure_is_distinct_from_non_gain() -> None:
    static = _motion_static([*_UPPER, (3, 1), (4, 1)])
    times = tuple(Fraction(i) for i in range(6))
    continuous = measure_motion((0, 0, 1, 2, 2, 2), times, 8)
    assert continuous.peak_speed == continuous.peak_acceleration == Fraction(1, 8)
    aligned = (0, 0, 0, 2, 2, 2)
    with pytest.raises(InvalidCandidateError, match="speed limit"):
        _select(static, aligned, speed=Fraction(1, 8))
    with pytest.raises(InvalidCandidateError, match="acceleration limit"):
        _select(static, aligned, acceleration=Fraction(1, 8))
    with pytest.raises(InvalidCandidateError, match="off-grid"):
        _select(static, (0, 0, 1, 2, 2, 2))
    with pytest.raises(InvalidCandidateError, match="cover every"):
        _select(static, aligned[:-1])
    assert _select(static, aligned).reason == CropReason.INSUFFICIENT_GAIN


def test_motion_uses_interval_midpoints_and_counts_stops() -> None:
    metrics = measure_motion((0, 0, 2, 6, 6), tuple(map(Fraction, (7, 8, 9, 11, 12))), 8)
    assert metrics.travel == 6
    assert metrics.stationary_ratio == Fraction(1, 2)
    assert metrics.peak_speed == Fraction(1, 4)
    assert metrics.peak_acceleration == Fraction(1, 4)
    assert metrics.peak_jerk == Fraction(1, 5)
    single = measure_motion((0,), (Fraction(7),), 8)
    assert single.travel == 0
    assert single.stationary_ratio is single.peak_speed is single.peak_acceleration is None
    assert single.peak_jerk is None


@pytest.mark.parametrize("sar", [Fraction(1), Fraction(2)])
@pytest.mark.parametrize(
    ("face", "other", "expected", "reason"),
    [
        ((42, 66, Fraction(50)), None, 22, CompositionReason.ADJUSTED),
        ((42, 66, Fraction(50)), (100, 124), 34, CompositionReason.NO_IMPROVEMENT),
        ((4, 28, Fraction(8)), None, 4, CompositionReason.NO_IMPROVEMENT),
        ((72, 96, Fraction(80)), None, 34, CompositionReason.NO_IMPROVEMENT),
        ((42, 66, Fraction(368, 7)), None, 24, CompositionReason.ADJUSTED),
        ((42, 66, None), None, 34, CompositionReason.NO_USABLE_EYES),
    ],
)
def test_fixed_composition_against_exhaustive_oracle(
    sar: Fraction,
    face: tuple[int, int, Fraction | None],
    other: tuple[int, int] | None,
    expected: int,
    reason: CompositionReason,
) -> None:
    geom = SourceGeometry(int(160 / sar), 160, sar, 1, GridSpec(2, 2))
    target = select_output_raster(geom, Fraction(16, 9), GridSpec(2, 2))
    boxes = [face]
    if other is not None:
        boxes.append((*other, None))
    observations = [
        FaceObservation(
            0,
            i,
            Fraction(60),
            Fraction(top),
            Fraction(80),
            Fraction(bottom),
            Fraction(1),
            None if eye is None else ((Fraction(65), eye), (Fraction(75), eye)),
        )
        for i, (top, bottom, eye) in enumerate(boxes)
    ]
    baseline = plan_static_shot(
        start_frame=0,
        end_frame_exclusive=1,
        source_geometry=geom,
        target=target,
        observations=observations,
    )
    baseline = replace(
        baseline,
        protected_regions=tuple(
            replace(region, eye_midpoint_y=boxes[region.track_id][2])
            for region in baseline.protected_regions
        ),
    )
    base_top = int(baseline.crop.top)
    assert baseline.crop.height == 90

    def coverage(row: int) -> list[int]:
        return [sum(top <= y < bottom for y in range(row, row + 90)) for top, bottom, _ in boxes]

    def score(row: int) -> Fraction:
        value = Fraction(0)
        for region in baseline.protected_regions:
            top, bottom, eye = boxes[region.track_id]
            # Multiply the loss by 90 throughout; same units, independent expression.
            clearance_deficit = max(
                Fraction(0), row - max(Fraction(0), top - Fraction(bottom - top, 3))
            )
            eye_error = 0 if eye is None else abs(row - eye * Fraction(7, 16))
            value += region.weight * (eye_error + clearance_deficit / 2)
        return value

    safe = [
        y
        for y in range(0, 71, 2)
        if all(a >= b for a, b in zip(coverage(y), coverage(base_top), strict=True))
    ]
    oracle = (
        base_top
        if face[2] is None
        else min(safe, key=lambda row: (score(row), abs(row - base_top), row))
    )
    chosen = refine_fixed_shot(baseline, geom)
    assert oracle == chosen.crop_at_frame(0).top == expected
    assert chosen.composition_reason == reason
    assert chosen.reason == baseline.reason and chosen.crop == baseline.crop
    assert coverage(expected) == coverage(base_top)
