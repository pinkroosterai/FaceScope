"""Unit tests for the Phase 1 crop plan contract, serialization, and validation."""

from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import cast

import pytest

from facescope import (
    PLAN_SCHEMA_VERSION,
    AppliedRect,
    ClippedObservation,
    CompositionReason,
    CropPlan,
    CropReason,
    FaceScopeError,
    GridSpec,
    PlanningPolicy,
    PlanValidationError,
    PlanVersionError,
    ProtectedRegionEvidence,
    RefinementReason,
    ReviewFlag,
    ShotPlan,
    ShotReview,
    ShotStrategy,
    SourceGeometry,
    SourceIdentity,
    SourceMismatchError,
    StreamIdentity,
    TargetSpec,
    compute_source_identity,
    dump_plan_json,
    load_plan_json,
    plan_from_dict,
    plan_to_dict,
    validate_crop_plan,
    validate_plan_for_source,
)


def _sample_source_identity() -> SourceIdentity:
    return SourceIdentity(content_sha256="sha256:" + ("a" * 64), byte_size=4096)


def _sample_stream_identity() -> StreamIdentity:
    return StreamIdentity(stream_index=0, codec_name="h264", track_uid="1001")


def _sample_anamorphic_plan() -> CropPlan:
    # 720x480 with SAR 10/11 => display width 7200/11 (~654.545), 16:9 ideal height 4050/11
    # Nearest legal even height for y_step=2 is 368.
    source_geom = SourceGeometry(
        stored_width=720,
        stored_height=480,
        sar=Fraction(10, 11),
        frame_count=20,
        grid=GridSpec(x_step=2, y_step=2),
    )
    target = TargetSpec(
        dar=Fraction(16, 9),
        output_width=640,
        output_height=360,
        grid=GridSpec(x_step=2, y_step=2),
    )
    display_w = source_geom.display_width
    shot0 = ShotPlan(
        start_frame=0,
        end_frame_exclusive=8,
        strategy=ShotStrategy.STATIC,
        crop=AppliedRect(
            left=Fraction(0, 1),
            top=Fraction(56, 1),
            right=display_w,
            bottom=Fraction(424, 1),
        ),
        reason=CropReason.CENTERED_NO_FACES,
    )
    shot1 = ShotPlan(
        start_frame=8,
        end_frame_exclusive=14,
        strategy=ShotStrategy.STATIC,
        crop=AppliedRect(
            left=Fraction(0, 1),
            top=Fraction(10, 1),
            right=display_w,
            bottom=Fraction(378, 1),
        ),
        reason=CropReason.ALL_FACES_RETAINED,
        protected_regions=(
            ProtectedRegionEvidence(
                frame_index=9,
                track_id=1,
                left=Fraction(200, 1),
                top=Fraction(20, 1),
                right=Fraction(320, 1),
                bottom=Fraction(140, 1),
                weight=Fraction(3, 4),
                confidence=Fraction(9, 10),
            ),
        ),
    )
    shot2 = ShotPlan(
        start_frame=14,
        end_frame_exclusive=20,
        strategy=ShotStrategy.STATIC,
        crop=AppliedRect(
            left=Fraction(0, 1),
            top=Fraction(0, 1),
            right=display_w,
            bottom=Fraction(368, 1),
        ),
        reason=CropReason.INFEASIBLE_BEST_RETENTION,
        protected_regions=(
            ProtectedRegionEvidence(
                frame_index=15,
                track_id=2,
                left=Fraction(100, 1),
                top=Fraction(10, 1),
                right=Fraction(220, 1),
                bottom=Fraction(130, 1),
                weight=Fraction(4, 5),
                confidence=Fraction(19, 20),
            ),
            ProtectedRegionEvidence(
                frame_index=15,
                track_id=3,
                left=Fraction(350, 1),
                top=Fraction(350, 1),
                right=Fraction(470, 1),
                bottom=Fraction(470, 1),
                weight=Fraction(1, 5),
                confidence=Fraction(4, 5),
            ),
        ),
        clipped_observations=(
            ClippedObservation(
                frame_index=15,
                track_id=3,
                retained_fraction=Fraction(3, 20),
                weight=Fraction(1, 5),
            ),
        ),
    )
    return CropPlan(
        schema_version=PLAN_SCHEMA_VERSION,
        source=_sample_source_identity(),
        stream=_sample_stream_identity(),
        source_geometry=source_geom,
        target=target,
        shots=(shot0, shot1, shot2),
    )


def test_import_and_roundtrip_without_console_output(capsys: pytest.CaptureFixture[str]) -> None:
    plan = _sample_anamorphic_plan()
    assert plan.source_geometry.display_width == Fraction(7200, 11)
    assert plan.source_geometry.dar == Fraction(15, 11)

    encoded = dump_plan_json(plan)
    decoded = load_plan_json(encoded)
    assert decoded == plan
    assert decoded.shots[0].crop.right == Fraction(7200, 11)

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_review_uses_applied_crop_and_distinguishes_missing_evidence() -> None:
    plan = _sample_anamorphic_plan()
    empty, clean, clipped = plan.shots
    assert empty.review() == ShotReview(True, (ReviewFlag.NO_FACES_DETECTED,), 4)
    assert clean.review() == ShotReview(True)
    assert replace(clean, protected_regions=()).review() == ShotReview(False)
    assert clipped.review() == ShotReview(
        True, (ReviewFlag.MULTIPLE_FACES_CROPPED, ReviewFlag.EDGE_CLIPPING_RISK), 15
    )
    box = clean.protected_regions[0]
    low = replace(box, confidence=Fraction(69, 100))
    edge = replace(box, top=clean.crop.top + 2, frame_index=8, confidence=Fraction(7, 10))
    assert replace(clean, protected_regions=(edge, low)).review() == ShotReview(
        True, (ReviewFlag.LOW_DETECTION_SCORE, ReviewFlag.EDGE_CLIPPING_RISK), 9
    )
    # A composed top, not the original static reference or saved clipping list, drives review.
    moved = replace(clean, composed_top=40)
    assert moved.review() == ShotReview(True, (ReviewFlag.EDGE_CLIPPING_RISK,), 9)
    separated = replace(
        clipped,
        protected_regions=(
            clipped.protected_regions[0],
            replace(clipped.protected_regions[1], frame_index=16),
        ),
    )
    assert separated.review().flags == (ReviewFlag.EDGE_CLIPPING_RISK,)


def test_center_override_preserves_source_and_unselected_shots() -> None:
    plan = _sample_anamorphic_plan()
    single = plan.with_center_crop_override([1])
    assert single.source == plan.source and single.stream == plan.stream
    assert single.shots[0] is plan.shots[0] and single.shots[2] is plan.shots[2]
    selected = single.shots[1]
    assert selected.crop.top == 56 and selected.reason == CropReason.CENTER_OVERRIDE
    assert selected.protected_regions == plan.shots[1].protected_regions
    assert selected.clipped_observations[0].retained_fraction == Fraction(7, 10)
    assert selected.review().flags == (ReviewFlag.EDGE_CLIPPING_RISK,)
    several = plan.with_center_crop_override([2, 0, 0])
    assert several.shots[1] is plan.shots[1]
    assert several.shots[0].review() == plan.shots[0].review()
    all_shots = plan.with_center_crop_override()
    assert all(shot.crop.top == 56 for shot in all_shots.shots)
    assert load_plan_json(dump_plan_json(all_shots)) == all_shots
    assert plan.with_center_crop_override([]) == plan
    invalid_indices: tuple[list[int], ...] = ([3], [-1], [True])
    for invalid in invalid_indices:
        with pytest.raises(PlanValidationError, match="shot index"):
            plan.with_center_crop_override(invalid)


def test_canonical_rational_encoding_in_json() -> None:
    payload = plan_to_dict(_sample_anamorphic_plan())
    geom = payload["source_geometry"]
    assert isinstance(geom, dict)
    assert geom["sar"] == "10/11"
    shots = payload["shots"]
    assert isinstance(shots, list)
    shot0 = cast(dict[str, object], shots[0])
    first_crop = shot0["crop"]
    assert first_crop == {
        "left": "0/1",
        "top": "56/1",
        "right": "7200/11",
        "bottom": "424/1",
    }


def test_content_identity_distinguishes_bytes_from_filename(tmp_path: Path) -> None:
    original = tmp_path / "episode_01.mkv"
    renamed = tmp_path / "completely_different_name.mkv"
    modified = tmp_path / "episode_01_edited.mkv"

    raw_bytes = b"matroska-test-payload-0123456789"
    original.write_bytes(raw_bytes)
    renamed.write_bytes(raw_bytes)
    modified.write_bytes(raw_bytes[:-1] + b"X")

    id_orig = compute_source_identity(original)
    id_renamed = compute_source_identity(renamed)
    id_modified = compute_source_identity(modified)

    assert id_orig == id_renamed
    assert id_orig != id_modified

    base_plan = _sample_anamorphic_plan()
    bound_plan = CropPlan(
        schema_version=base_plan.schema_version,
        source=id_orig,
        stream=base_plan.stream,
        source_geometry=base_plan.source_geometry,
        target=base_plan.target,
        shots=base_plan.shots,
    )

    validate_plan_for_source(bound_plan, original, stream=base_plan.stream)
    validate_plan_for_source(bound_plan, renamed, stream=base_plan.stream)

    with pytest.raises(SourceMismatchError):
        validate_plan_for_source(bound_plan, modified)

    wrong_stream = StreamIdentity(stream_index=1, codec_name="h264", track_uid="1001")
    with pytest.raises(SourceMismatchError):
        validate_plan_for_source(bound_plan, original, stream=wrong_stream)


def test_empty_source_rejected(tmp_path: Path) -> None:
    empty = tmp_path / "empty.mkv"
    empty.write_bytes(b"")
    with pytest.raises(PlanValidationError):
        compute_source_identity(empty)


def test_equal_dar_requires_no_vertical_crop() -> None:
    geom = SourceGeometry(
        stored_width=1280,
        stored_height=720,
        sar=Fraction(1, 1),
        frame_count=10,
        grid=GridSpec(x_step=2, y_step=2),
    )
    target = TargetSpec(
        dar=Fraction(16, 9),
        output_width=1280,
        output_height=720,
        grid=GridSpec(x_step=2, y_step=2),
    )
    valid = CropPlan(
        schema_version=PLAN_SCHEMA_VERSION,
        source=_sample_source_identity(),
        stream=_sample_stream_identity(),
        source_geometry=geom,
        target=target,
        shots=(
            ShotPlan(
                start_frame=0,
                end_frame_exclusive=10,
                strategy=ShotStrategy.STATIC,
                crop=AppliedRect(Fraction(0), Fraction(0), Fraction(1280), Fraction(720)),
                reason=CropReason.CENTERED_NO_FACES,
            ),
        ),
    )
    validate_crop_plan(valid)

    cropped = CropPlan(
        schema_version=PLAN_SCHEMA_VERSION,
        source=_sample_source_identity(),
        stream=_sample_stream_identity(),
        source_geometry=geom,
        target=target,
        shots=(
            ShotPlan(
                start_frame=0,
                end_frame_exclusive=10,
                strategy=ShotStrategy.STATIC,
                crop=AppliedRect(Fraction(0), Fraction(2), Fraction(1280), Fraction(720)),
                reason=CropReason.CENTERED_NO_FACES,
            ),
        ),
    )
    with pytest.raises(PlanValidationError):
        validate_crop_plan(cropped)


@pytest.mark.parametrize("bad_version", [0, 1, 2, 3, 6, -1, "4", True, 4.0, None])
def test_unknown_or_malformed_version_rejected(bad_version: object) -> None:
    payload = plan_to_dict(_sample_anamorphic_plan())
    payload["schema_version"] = bad_version
    with pytest.raises(PlanVersionError):
        plan_from_dict(payload)


def test_missing_version_rejected() -> None:
    payload = plan_to_dict(_sample_anamorphic_plan())
    del payload["schema_version"]
    with pytest.raises(PlanVersionError):
        plan_from_dict(payload)


@pytest.mark.parametrize(
    "bad_sar",
    ["0/1", "-1/2", "1.5", 1.5, "16:9", "1/0", "1/-2", " 1/1", "+1/1", "01/1", True, None],
)
def test_invalid_ratios_rejected(bad_sar: object) -> None:
    payload = plan_to_dict(_sample_anamorphic_plan())
    geom = payload["source_geometry"]
    assert isinstance(geom, dict)
    geom["sar"] = bad_sar
    with pytest.raises(PlanValidationError):
        plan_from_dict(payload)


def test_target_narrower_than_source_or_raster_mismatch_rejected() -> None:
    payload = plan_to_dict(_sample_anamorphic_plan())
    target = payload["target"]
    assert isinstance(target, dict)
    # Narrower than 15/11 source DAR: 4/3 < 15/11
    target["dar"] = "4/3"
    target["output_width"] = 640
    target["output_height"] = 480
    with pytest.raises(PlanValidationError):
        plan_from_dict(payload)

    # Non-16:9 output raster when target.dar is 16:9
    payload2 = plan_to_dict(_sample_anamorphic_plan())
    target2 = payload2["target"]
    assert isinstance(target2, dict)
    target2["output_width"] = 642
    target2["output_height"] = 360
    with pytest.raises(PlanValidationError):
        plan_from_dict(payload2)


def test_gaps_overlaps_and_incomplete_coverage_rejected() -> None:
    base = _sample_anamorphic_plan()

    # Gap between shot 0 [0, 8) and shot 1 [9, 14)
    gap_payload = plan_to_dict(base)
    shots = gap_payload["shots"]
    assert isinstance(shots, list)
    shots[1]["start_frame"] = 9
    with pytest.raises(PlanValidationError, match="gap or overlap"):
        plan_from_dict(gap_payload)

    # Overlap between shot 0 [0, 8) and shot 1 [7, 14)
    overlap_payload = plan_to_dict(base)
    overlap_shots = overlap_payload["shots"]
    assert isinstance(overlap_shots, list)
    overlap_shots[1]["start_frame"] = 7
    with pytest.raises(PlanValidationError, match="gap or overlap"):
        plan_from_dict(overlap_payload)

    # Incomplete coverage at end
    incomplete_payload = plan_to_dict(base)
    incomplete_shots = incomplete_payload["shots"]
    assert isinstance(incomplete_shots, list)
    incomplete_shots[-1]["end_frame_exclusive"] = 19
    with pytest.raises(PlanValidationError, match="incomplete"):
        plan_from_dict(incomplete_payload)

    # Empty shots list
    empty_shots_payload = plan_to_dict(base)
    empty_shots_payload["shots"] = []
    with pytest.raises(PlanValidationError):
        plan_from_dict(empty_shots_payload)

    # Does not start at frame 0
    nonzero_start = plan_to_dict(base)
    nz_shots = nonzero_start["shots"]
    assert isinstance(nz_shots, list)
    nz_shots[0]["start_frame"] = 1
    with pytest.raises(PlanValidationError):
        plan_from_dict(nonzero_start)


def test_illegal_rectangles_rejected() -> None:
    base = _sample_anamorphic_plan()

    # Unaligned y (odd row under y_step=2)
    unaligned = plan_to_dict(base)
    shots = unaligned["shots"]
    assert isinstance(shots, list)
    shots[0]["crop"]["top"] = "55/1"
    shots[0]["crop"]["bottom"] = "423/1"
    with pytest.raises(PlanValidationError, match="y_step"):
        plan_from_dict(unaligned)

    # Non-integer y
    non_int_y = plan_to_dict(base)
    shots = non_int_y["shots"]
    assert isinstance(shots, list)
    shots[0]["crop"]["top"] = "111/2"
    shots[0]["crop"]["bottom"] = "847/2"
    with pytest.raises(PlanValidationError, match="integer stored rows"):
        plan_from_dict(non_int_y)

    # Out of vertical bounds
    oob = plan_to_dict(base)
    shots = oob["shots"]
    assert isinstance(shots, list)
    shots[0]["crop"]["top"] = "200/1"
    shots[0]["crop"]["bottom"] = "568/1"
    with pytest.raises(PlanValidationError, match="out of bounds"):
        plan_from_dict(oob)

    # Not full display width
    narrow_x = plan_to_dict(base)
    shots = narrow_x["shots"]
    assert isinstance(shots, list)
    shots[0]["crop"]["left"] = "2/1"
    with pytest.raises(PlanValidationError, match="full display width"):
        plan_from_dict(narrow_x)

    # Wrong height relative to target DAR
    wrong_h = plan_to_dict(base)
    shots = wrong_h["shots"]
    assert isinstance(shots, list)
    shots[0]["crop"]["top"] = "100/1"
    shots[0]["crop"]["bottom"] = "200/1"
    with pytest.raises(PlanValidationError, match="DAR-selected height"):
        plan_from_dict(wrong_h)


def test_contradictory_evidence_and_malformed_json_rejected() -> None:
    base = _sample_anamorphic_plan()

    # CENTERED_NO_FACES cannot carry protected_regions
    contradictory = plan_to_dict(base)
    shots = contradictory["shots"]
    assert isinstance(shots, list)
    shots[0]["protected_regions"] = shots[1]["protected_regions"]
    shots[0]["protected_regions"][0]["frame_index"] = 1
    with pytest.raises(PlanValidationError):
        plan_from_dict(contradictory)

    # Extra key rejected
    extra_key = plan_to_dict(base)
    extra_key["unexpected"] = 123
    with pytest.raises(PlanValidationError, match="unexpected keys"):
        plan_from_dict(extra_key)

    # Non-standard JSON NaN rejected
    bad_json = json.dumps(plan_to_dict(base)).replace("4096", "NaN")
    assert "NaN" in bad_json
    with pytest.raises(FaceScopeError):
        load_plan_json(bad_json)


def _sample_mixed_plan() -> CropPlan:
    base = _sample_anamorphic_plan()
    shot0, shot1, shot2 = base.shots
    moving = replace(
        shot2,
        strategy=ShotStrategy.DYNAMIC,
        reason=CropReason.MOTION_SELECTED,
        applied_tops=(0, 0, 2, 4, 6, 6),
    )
    return replace(
        base, shots=(shot0, shot1, moving), policy=PlanningPolicy.AUTO, profile_id="test-v1"
    )


def test_mixed_roundtrip_and_lookup(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    source.write_bytes(b"fixture")
    plan = replace(_sample_mixed_plan(), source=compute_source_identity(source))
    loaded = load_plan_json(dump_plan_json(plan))
    assert loaded == plan
    validate_plan_for_source(loaded, source)
    expected_tops = [56] * 8 + [10] * 6 + [0, 0, 2, 4, 6, 6]
    for frame, top in enumerate(expected_tops):
        assert loaded.crop_at_frame(frame) == AppliedRect(
            Fraction(0), Fraction(top), Fraction(7200, 11), Fraction(top + 368)
        )
    assert loaded.shots[2].crop == _sample_anamorphic_plan().shots[2].crop
    assert loaded.target == _sample_anamorphic_plan().target
    with pytest.raises(PlanValidationError):
        loaded.crop_at_frame(20)
    with pytest.raises(PlanValidationError):
        loaded.crop_at_frame(-1)
    source.write_bytes(b"changed")
    with pytest.raises(SourceMismatchError):
        validate_plan_for_source(loaded, source)


@pytest.mark.parametrize(
    "tops",
    [
        [],
        [0] * 5,
        [0] * 7,
        [0] * 6,
        [0, 0, 1, 2, 4, 4],
        [0, 0, 114, 2, 4, 4],
        [0, 0, True, 2, 4, 4],
        [0, 0, 2.0, 2, 4, 4],
    ],
)
def test_invalid_applied_path_rejected(tops: object) -> None:
    payload = plan_to_dict(_sample_mixed_plan())
    shots = payload["shots"]
    assert isinstance(shots, list)
    shots[2]["applied_tops"] = tops
    with pytest.raises(PlanValidationError, match="applied_tops"):
        plan_from_dict(payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("composed_top", 11),
        ("composed_top", 114),
        ("composed_top", 10),
        ("composed_top", True),
        ("composition_reason", "moving_unchanged"),
        ("composition_reason", "no_usable_eyes"),
        ("composition_reason", "unknown"),
    ],
)
def test_inconsistent_composition_payload_rejected(field: str, value: object) -> None:
    base = _sample_mixed_plan()
    empty, fixed, moving = base.shots
    composed = replace(
        base,
        composition_profile_id="test-composition",
        shots=(
            replace(empty, composition_reason=CompositionReason.NO_USABLE_EYES),
            replace(
                fixed,
                composition_reason=CompositionReason.ADJUSTED,
                composed_top=12,
                protected_regions=tuple(
                    replace(region, eye_midpoint_y=(region.top + region.bottom) / 2)
                    for region in fixed.protected_regions
                ),
            ),
            replace(moving, composition_reason=CompositionReason.MOVING_UNCHANGED),
        ),
    )
    payload = plan_to_dict(composed)
    assert plan_from_dict(payload) == composed
    shots = payload["shots"]
    assert isinstance(shots, list)
    shots[1][field] = value
    with pytest.raises(PlanValidationError):
        plan_from_dict(payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("original_motion_tops", []),
        ("original_motion_tops", [0, 0, 2, 4, 6, 6]),
        ("original_motion_tops", [0, 0, 2, 4, 6, 1]),
        ("original_motion_tops", [0, 0, 2, 4, 6, 114]),
        ("refinement_reason", "no_usable_eyes"),
        ("refinement_reason", "unknown"),
    ],
)
def test_inconsistent_refinement_rejected(field: str, value: object) -> None:
    base = _sample_mixed_plan()
    empty, fixed, moving = base.shots
    refined = replace(
        base,
        refinement_profile_id="test",
        shots=(
            empty,
            fixed,
            replace(
                moving,
                refinement_reason=RefinementReason.ADJUSTED,
                original_motion_tops=(0, 2, 2, 4, 6, 6),
                protected_regions=tuple(
                    replace(r, eye_midpoint_y=(r.top + r.bottom) / 2)
                    for r in moving.protected_regions
                ),
            ),
        ),
    )
    payload = plan_to_dict(refined)
    assert plan_from_dict(payload) == refined
    shots = payload["shots"]
    assert isinstance(shots, list)
    shots[2][field] = value
    with pytest.raises(PlanValidationError):
        plan_from_dict(payload)


def test_missing_path_or_profile_and_static_path_rejected() -> None:
    payload = plan_to_dict(_sample_mixed_plan())
    shots = payload["shots"]
    assert isinstance(shots, list)
    shots[0]["applied_tops"] = []
    with pytest.raises(PlanValidationError, match="omitted for a static shot"):
        plan_from_dict(payload)
    del shots[0]["applied_tops"]
    del shots[2]["applied_tops"]
    with pytest.raises(PlanValidationError, match="cover every shot frame"):
        plan_from_dict(payload)
    del payload["profile_id"]
    with pytest.raises(PlanValidationError, match="profile_id"):
        plan_from_dict(payload)
