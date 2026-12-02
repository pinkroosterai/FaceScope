"""Integration tests for Phase 5 single-pass verified replay and safe atomic publication."""

from __future__ import annotations

import hashlib
import json
import socket
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

import facescope.renderer as renderer
from facescope import (
    AdaptiveCutDetector,
    CancelledError,
    CompositionReason,
    CropPlan,
    CropReason,
    EncodingConfig,
    FaceObservation,
    GridSpec,
    InspectedSource,
    InspectionError,
    PlanningPolicy,
    PlanValidationError,
    ProbeStatus,
    ProgressEvent,
    ProgressStage,
    RawDetection,
    RefinementReason,
    RemuxError,
    ShotStrategy,
    SourceMismatchError,
    VerificationError,
    dump_plan_json,
    inspect_mkv_source,
    load_plan_json,
    plan_static_shots,
    plan_video,
    preflight_replay_capabilities,
    probe_media,
    replay_crop_plan,
    verify_rendered_output,
)


def _run_ffmpeg(*args: str) -> None:
    proc = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr}")


class _MarkerDetector:
    def __init__(self, input_size: tuple[int, int]) -> None:
        self._input_size = input_size

    @property
    def input_size(self) -> tuple[int, int]:
        return self._input_size

    def detect(self, canvas_bgr: NDArray[np.uint8]) -> Sequence[RawDetection]:
        mask = canvas_bgr.min(axis=2) > 220
        rows, cols = np.nonzero(mask)
        if rows.size == 0:
            return []
        return [
            RawDetection(
                left=float(cols.min()),
                top=float(rows.min()),
                right=float(cols.max() + 1),
                bottom=float(rows.max() + 1),
                confidence=0.95,
            )
        ]


def test_public_stage_hooks_and_atomic_cancel(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    _run_ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x120:d=0.25", "-c:v", "ffv1", str(source))
    detector = _MarkerDetector((160, 120))
    events: list[ProgressEvent] = []
    plan = plan_video(source, face_detector=detector, progress=events.append).plan
    assert list(dict.fromkeys(event.stage for event in events)) == [
        ProgressStage.PROBING,
        ProgressStage.PLANNING,
    ]
    with pytest.raises(CancelledError):
        plan_video(source, face_detector=detector, cancel=lambda: True)
    dest = tmp_path / "out.mkv"
    sentinel = b"existing destination"
    dest.write_bytes(sentinel)
    stages = (ProgressStage.PROBING, ProgressStage.ENCODING, ProgressStage.VERIFYING)
    for stage in stages:
        events.clear()
        with pytest.raises(CancelledError):
            replay_crop_plan(
                plan,
                source,
                dest,
                progress=events.append,
                cancel=lambda stage=stage: bool(events) and events[-1].stage == stage,
            )
        assert events[-1].stage == stage
        assert dest.read_bytes() == sentinel
        assert not list(tmp_path.glob(".out.mkv.*.tmp.mkv"))

    def fail(event: ProgressEvent) -> None:
        if event.stage == ProgressStage.VERIFYING:
            raise OSError("caller progress failure")

    with pytest.raises(OSError, match="caller progress failure"):
        replay_crop_plan(plan, source, dest, progress=fail)
    assert dest.read_bytes() == sentinel
    assert not list(tmp_path.glob(".out.mkv.*.tmp.mkv"))


@pytest.mark.parametrize(
    ("container", "video_codec", "audio_codec"),
    [("mp4", "libx264", "alac"), ("avi", "mpeg4", "pcm_s16le")],
)
def test_verified_normalization_replays_original_with_copied_audio(
    tmp_path: Path, container: str, video_codec: str, audio_codec: str
) -> None:
    source = tmp_path / f"source.{container}"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=128x128:r=25:d=0.48",
        "-f",
        "lavfi",
        "-i",
        "sine=r=48000:d=0.48",
        "-c:v",
        video_codec,
        "-bf",
        "0",
        "-c:a",
        audio_codec,
        str(source),
    )
    before = source.read_bytes()
    events: list[ProgressEvent] = []
    result = plan_video(source, face_detector=_MarkerDetector((128, 128)), progress=events.append)
    assert result.inspected.path == source and result.inspected.container == container
    assert result.plan.source.content_sha256 == f"sha256:{hashlib.sha256(before).hexdigest()}"
    plan = load_plan_json(dump_plan_json(result.plan))
    assert ProgressStage.REMUX in {event.stage for event in events}
    events.clear()

    dest = tmp_path / "out.mkv"
    replay = replay_crop_plan(plan, source, dest, progress=events.append)
    assert replay.verification is not None and replay.verification.passed
    assert {"copied_streams", "copied_packet_timing"} <= {
        check.name for check in replay.verification.checks
    }
    assert ProgressStage.REMUX in {event.stage for event in events}
    assert source.read_bytes() == before
    assert probe_media(dest, sample_pillarbox=False).status != ProbeStatus.ALREADY_PROCESSED

    source.write_bytes(before + b"changed")
    with pytest.raises(SourceMismatchError):
        replay_crop_plan(plan, source, dest)


def test_remux_rejects_lost_audio_trimming_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    source = tmp_path / "primed.mp4"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=128x128:r=25:d=0.48",
        "-f",
        "lavfi",
        "-i",
        "sine=r=48000:d=0.48",
        "-c:v",
        "libx264",
        "-bf",
        "0",
        "-c:a",
        "aac",
        str(source),
    )
    with pytest.raises(RemuxError, match="sample trimming differs"):
        plan_video(source, face_detector=_MarkerDetector((128, 128)))
    assert not list(tmp_path.glob("facescope-remux-*"))


def test_remux_cancellation_removes_candidate_and_preserves_dest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    source = tmp_path / "source.mp4"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=128x128:r=25:d=0.48",
        "-c:v",
        "libx264",
        "-bf",
        "0",
        str(source),
    )
    plan = plan_video(source, face_detector=_MarkerDetector((128, 128)), detect_pillarbox=True).plan
    assert plan.schema_version == 4 and plan.source_geometry.active_width is None
    assert not list(tmp_path.glob("facescope-remux-*"))
    dest = tmp_path / "out.mkv"
    dest.write_bytes(b"existing")
    with pytest.raises(CancelledError):
        replay_crop_plan(
            plan,
            source,
            dest,
            cancel=lambda: any(tmp_path.glob("facescope-remux-*/normalized.mkv")),
        )
    assert dest.read_bytes() == b"existing"
    assert not list(tmp_path.glob("facescope-remux-*"))


def test_opt_in_pillarbox_replays_anamorphic_off_center_geometry(tmp_path: Path) -> None:
    source = tmp_path / "pillar.mkv"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=116x144:r=25:d=2",
        "-vf",
        "pad=160:144:20:0,setsar=8/5",
        "-c:v",
        "ffv1",
        str(source),
    )
    detector = _MarkerDetector((192, 144))
    native = plan_video(source, face_detector=detector).plan
    assert native.schema_version == 4 and native.source_geometry.active_width is None
    plan = plan_video(source, face_detector=detector, detect_pillarbox=True).plan
    assert plan.schema_version == 5
    assert plan.source_geometry.active_columns == (20, 136)
    assert plan.source_geometry.dar == Fraction(16, 9)
    assert plan.target.output_width == 192 and plan.target.output_height == 108
    crop = plan.crop_at_frame(0)
    assert crop.left == 32 and crop.right == Fraction(1088, 5)
    assert load_plan_json(dump_plan_json(plan)) == plan
    unaligned = replace(plan, source_geometry=replace(plan.source_geometry, active_x=21))
    with pytest.raises(PlanValidationError, match="aligned source range"):
        dump_plan_json(unaligned)

    dest = tmp_path / "out.mkv"
    result = replay_crop_plan(plan, source, dest, processed_tag="REMASTERARR_PROCESSED")
    assert result.verification is not None and result.verification.passed
    assert (
        probe_media(dest, processed_tag="remasterarr_processed", sample_pillarbox=False).status
        == ProbeStatus.ALREADY_PROCESSED
    )


def _build_rich_cut_offset_fixture(tmp_path: Path) -> Path:
    shot0 = tmp_path / "shot0.mkv"
    shot1 = tmp_path / "shot1.mkv"
    concat_txt = tmp_path / "concat.txt"
    srt = tmp_path / "subs.srt"
    att = tmp_path / "note.txt"
    chapters = tmp_path / "chapters.txt"
    source = tmp_path / "rich_source.mkv"

    # Shot 0 [0,10): dark blue with bright marker at y=8..48 (inside top crop)
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=0x102050:s=320x240:r=24000/1001",
        "-frames:v",
        "10",
        "-vf",
        "drawbox=x=100:y=8:w=60:h=40:color=white:t=fill,format=yuv420p",
        "-c:v",
        "ffv1",
        str(shot0),
    )
    # Shot 1 [10,20): warm brown with bright marker at y=184..224 (inside bottom crop)
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=0x503010:s=320x240:r=24000/1001",
        "-frames:v",
        "10",
        "-vf",
        "drawbox=x=100:y=184:w=60:h=40:color=white:t=fill,format=yuv420p",
        "-c:v",
        "ffv1",
        str(shot1),
    )
    concat_txt.write_text(f"file '{shot0}'\nfile '{shot1}'\n", encoding="utf-8")
    srt.write_text("1\n00:00:00,050 --> 00:00:00,400\nLine 1\n", encoding="utf-8")
    att.write_text("attached-payload-123", encoding="utf-8")
    chapters.write_text(
        ";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=1500\nEND=2300\ntitle=Scene One\n",
        encoding="utf-8",
    )

    _run_ffmpeg(
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_txt),
        "-itsoffset",
        "0.125",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=0.84",
        "-i",
        str(srt),
        "-i",
        str(chapters),
        "-attach",
        str(att),
        "-metadata:s:t:0",
        "mimetype=text/plain",
        "-metadata:s:t:0",
        "filename=note.txt",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map",
        "2:s:0",
        "-map_metadata",
        "3",
        "-vf",
        "setsar=1/1,format=yuv420p",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-color_range",
        "tv",
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        "-c:s",
        "srt",
        "-metadata:s:a:0",
        "language=eng",
        "-metadata:s:s:0",
        "language=eng",
        "-output_ts_offset",
        "1.5",
        str(source),
    )
    return source


def test_preflight_replay_succeeds() -> None:
    ffmpeg_bin, ffprobe_bin = preflight_replay_capabilities()
    assert Path(ffmpeg_bin).name == "ffmpeg"
    assert Path(ffprobe_bin).name == "ffprobe"


def test_saved_plan_replays_offline_preserving_markers_streams_offsets_and_color(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _build_rich_cut_offset_fixture(tmp_path)
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()

    planned = plan_video(
        source,
        face_detector=_MarkerDetector((320, 240)),
        cut_detector=AdaptiveCutDetector(min_scene_len=5),
    )
    saved_json = dump_plan_json(planned.plan)

    # Reload model-free and forbid network access during replay
    reloaded = load_plan_json(saved_json)
    assert [(s.start_frame, s.end_frame_exclusive) for s in reloaded.shots] == [(0, 10), (10, 20)]

    def _forbid_network(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("Network access forbidden during replay")

    monkeypatch.setattr(socket, "create_connection", _forbid_network)

    out_dir = tmp_path / "publish"
    out_dir.mkdir()
    dest = out_dir / "reframed.mkv"

    result = replay_crop_plan(
        reloaded,
        source,
        dest,
        encoding=EncodingConfig(preset="ultrafast", crf=14),
    )
    assert result.verification is not None
    assert result.verification.passed
    assert list(out_dir.iterdir()) == [dest]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_sha

    # Independently check decoded frames straddling the cut (frame 9 vs frame 10) for markers
    out_raw = subprocess.check_output(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(dest),
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ]
    )
    w, h = reloaded.target.output_width, reloaded.target.output_height
    frames = np.frombuffer(out_raw, dtype=np.uint8).reshape((20, h, w))
    for idx in (0, 9, 10, 19):
        # Marker must remain completely unclipped and bright inside the output picture
        assert 2300 <= int((frames[idx] > 220).sum()) <= 2500

    # Identify copied audio by packet content and compare its offset from the visible cut.
    def markers(path: Path) -> tuple[Fraction, dict[str, Fraction]]:
        probe = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_packets",
                    "-show_data_hash",
                    "sha256",
                    "-show_entries",
                    "packet=stream_index,pts_time,data_hash",
                    "-of",
                    "json",
                    str(path),
                ]
            )
        )
        packets = probe["packets"]
        cut_pts = sorted(Fraction(p["pts_time"]) for p in packets if p["stream_index"] == 0)[10]
        audio = {
            p["data_hash"]: Fraction(p["pts_time"]) - cut_pts
            for p in packets
            if p["stream_index"] == 1
        }
        return cut_pts, audio

    source_cut, source_audio = markers(source)
    output_cut, output_audio = markers(dest)
    assert abs(source_cut - Fraction(1917, 1000)) <= Fraction(1, 1000)
    assert abs(output_cut - source_cut) <= Fraction(1, 1000)
    before = max(
        (key for key, pts in source_audio.items() if pts < 0), key=source_audio.__getitem__
    )
    after = min((key for key, pts in source_audio.items() if pts > 0), key=source_audio.__getitem__)
    assert min(source_audio.values()) > Fraction(-1, 3)  # Audio starts late by design.
    for marker in (before, after):
        assert abs(output_audio[marker] - source_audio[marker]) <= Fraction(1, 1000)


def test_anamorphic_raster_tie_replays_to_smaller_square_pixel_16_9(tmp_path: Path) -> None:
    # 328x480 with SAR=2/1 => display width = 656, midway between 640 and 672 -> selects 640x360!
    source = tmp_path / "anamorphic_tie.mkv"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=328x480:rate=25",
        "-frames:v",
        "6",
        "-vf",
        "setsar=2/1,format=yuv420p",
        "-c:v",
        "libx264",
        str(source),
    )
    planned = plan_video(
        source,
        face_detector=_MarkerDetector((320, 240)),
        cut_detector=AdaptiveCutDetector(min_scene_len=5),
    )
    assert (planned.plan.target.output_width, planned.plan.target.output_height) == (640, 360)

    dest = tmp_path / "anamorphic_out.mkv"
    result = replay_crop_plan(
        planned.plan,
        source,
        dest,
        encoding=EncodingConfig(preset="ultrafast", crf=14),
    )
    assert result.verification is not None
    assert result.verification.passed
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_streams",
                "-of",
                "json",
                str(dest),
            ]
        )
    )
    v = probe["streams"][0]
    assert (v["width"], v["height"]) == (640, 360)
    assert v["sample_aspect_ratio"] == "1:1"
    assert v["display_aspect_ratio"] == "16:9"


@pytest.mark.parametrize("sar", [1, 2])
def test_dynamic_replay_matches_independent_row_and_time_markers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sar: int,
) -> None:
    w, h = 160, 160 if sar == 1 else 240
    expected_h = 90 * sar
    expected_w = 160 * sar
    moving_rows = (8, 8, 4, 0, 0, 0)
    hold = 26  # Not congruent to either adjacent shot's row in the stripe pattern.
    expected_rows = (*moving_rows, hold, hold, 8)
    # Two-row stripes distinguish adjacent legal crop rows. Each frame has a different luma code.
    source_rows = [
        ((np.arange(h) // 2 + i) % 4 * 40 + 24 + i).astype(np.uint8)
        for i in range(len(expected_rows))
    ]
    raw_input = tmp_path / "markers.yuv"
    with raw_input.open("wb") as handle:
        for rows in source_rows:
            handle.write(np.repeat(rows[:, None], w, axis=1).tobytes())
            handle.write(bytes([128]) * (w * h // 2))
    source = tmp_path / "motion.mkv"
    _run_ffmpeg(
        "-f",
        "rawvideo",
        "-pixel_format",
        "yuv420p",
        "-video_size",
        f"{w}x{h}",
        "-framerate",
        "24000/1001",
        "-i",
        str(raw_input),
        "-vf",
        f"setsar={sar}",
        "-c:v",
        "ffv1",
        "-output_ts_offset",
        "1.5",
        str(source),
    )
    inspected = inspect_mkv_source(source)
    assert inspected.frame_pts_times[0] == Fraction(3, 2)
    plan = plan_static_shots(
        source=inspected.source_identity,
        stream=inspected.stream_identity,
        source_geometry=inspected.source_geometry,
        target_dar=Fraction(16, 9),
        output_grid=GridSpec(2, 2),
        shot_ranges=((0, 6), (6, 8), (8, 9)),
        observations=[
            FaceObservation(
                6, 0, Fraction(60), Fraction(60), Fraction(90), Fraction(84), Fraction(1)
            ),
            FaceObservation(
                2, 0, Fraction(60), Fraction(6), Fraction(90), Fraction(20), Fraction(1)
            ),
        ],
    )
    starting, fixed, ending = plan.shots
    assert fixed.crop.top != hold
    assert starting.crop.top != moving_rows[0]
    plan = replace(
        plan,
        policy=PlanningPolicy.AUTO,
        profile_id="fixture-only",
        composition_profile_id="fixture-composition",
        refinement_profile_id="fixture-refinement",
        shots=(
            replace(
                starting,
                strategy=ShotStrategy.DYNAMIC,
                reason=CropReason.MOTION_SELECTED,
                applied_tops=moving_rows,
                composition_reason=CompositionReason.MOVING_UNCHANGED,
                refinement_reason=RefinementReason.ADJUSTED,
                original_motion_tops=(10, 8, 6, 0, 0, 0),
                protected_regions=(
                    replace(starting.protected_regions[0], eye_midpoint_y=Fraction(10)),
                ),
            ),
            replace(
                fixed,
                composed_top=hold,
                composition_reason=CompositionReason.ADJUSTED,
                protected_regions=(
                    replace(fixed.protected_regions[0], eye_midpoint_y=Fraction(68)),
                ),
            ),
            replace(
                ending,
                crop=replace(ending.crop, top=Fraction(8), bottom=Fraction(8 + expected_h)),
                composition_reason=CompositionReason.NO_USABLE_EYES,
            ),
        ),
    )
    plan = load_plan_json(dump_plan_json(plan))
    dest = tmp_path / "replay.mkv"
    cfg = EncodingConfig(preset="ultrafast", lossless=True)
    result = replay_crop_plan(plan, source, dest, encoding=cfg)
    assert result.verification is not None and result.verification.passed
    decoded = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(dest), "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"],
        capture_output=True,
        check=True,
    ).stdout
    plane = expected_w * expected_h
    frame_size = plane * 3 // 2
    assert len(decoded) == frame_size * len(expected_rows)
    for i, top in enumerate(expected_rows):
        expected = np.repeat(source_rows[i][top : top + expected_h, None], expected_w, axis=1)
        assert decoded[i * frame_size : i * frame_size + plane] == expected.tobytes(), i

    def with_tops(tops: tuple[int, ...]) -> CropPlan:
        return replace(plan, shots=(replace(plan.shots[0], applied_tops=tops), *plan.shots[1:]))

    shifted = with_tops((8, 8, 6, 0, 0, 0))
    late = with_tops((8, 8, 8, 4, 0, 0))
    for wrong_plan in (shifted, late):
        wrong_report = verify_rendered_output(inspected, wrong_plan, dest)
        assert [c.name for c in wrong_report.checks if not c.passed] == ["picture_markers"]

    if sar == 1:
        overridden = load_plan_json(dump_plan_json(plan.with_center_crop_override([0, 1])))
        assert overridden.shots[2] == plan.shots[2]
        for original, centered in zip(plan.shots[:2], overridden.shots[:2], strict=True):
            assert centered.protected_regions == original.protected_regions
            assert not centered.applied_tops and not centered.original_motion_tops
            assert centered.composed_top is None and centered.refinement_reason is None
            assert centered.composition_reason == CompositionReason.CENTER_OVERRIDE
        centered = replay_crop_plan(overridden, source, tmp_path / "centered.mkv", encoding=cfg)
        assert centered.verification is not None and centered.verification.passed
        saved = dest.read_bytes()
        original_schedule = renderer._sendcmd_script  # pyright: ignore[reportPrivateUsage]

        def late_schedule(
            _plan: CropPlan, facts: InspectedSource, *, check: Callable[[], None] | None = None
        ) -> tuple[str, ...]:
            schedule = "".join(original_schedule(plan, facts, check=check))
            cut = round((facts.frame_pts_times[5] + facts.frame_pts_times[6]) * 500_000)
            late_cut = round((facts.frame_pts_times[6] + facts.frame_pts_times[7]) * 500_000)
            assert f"{cut}us crop y {hold};" in schedule
            return (schedule.replace(f"{cut}us crop y {hold};", f"{late_cut}us crop y {hold};"),)

        monkeypatch.setattr(renderer, "_sendcmd_script", late_schedule)
        with pytest.raises(VerificationError, match="picture_markers"):
            replay_crop_plan(plan, source, dest, encoding=cfg)
        assert dest.read_bytes() == saved
        assert not list(tmp_path.glob(".replay.mkv.*.tmp.mkv"))
    print(f"SAR {sar}: all {len(expected_rows)} row markers match; both wrong paths rejected")


def test_replay_preserves_existing_destination_on_mismatch_corruption_and_interruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "src.mkv"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=navy:s=320x240:r=25",
        "-f",
        "lavfi",
        "-i",
        "sine=duration=0.24",
        "-frames:v",
        "6",
        "-vf",
        "format=yuv420p",
        "-c:v",
        "libx264",
        str(source),
    )
    planned = plan_video(source, face_detector=_MarkerDetector((320, 240)))

    dest_dir = tmp_path / "dest"
    dest_dir.mkdir()
    dest = dest_dir / "existing.mkv"
    sentinel_bytes = b"previous-good-destination-bytes"
    dest.write_bytes(sentinel_bytes)

    # 1. Corrupt plan edge -> fails validation before render, preserves destination
    bad_dict = json.loads(dump_plan_json(planned.plan))
    bad_dict["shots"][0]["crop"]["top"] = "31/1"
    bad_dict["shots"][0]["crop"]["bottom"] = "211/1"
    with pytest.raises(PlanValidationError):
        load_plan_json(json.dumps(bad_dict))

    # Unsupported targets fail before any detector or encoder work.
    with pytest.raises(PlanValidationError, match="cannot be narrower"):
        plan_video(source, target_dar=Fraction(1, 1))
    with pytest.raises(PlanValidationError, match="Unsupported output raster chroma grid"):
        plan_video(source, output_grid=GridSpec(x_step=4, y_step=4))
    unsupported = replace(planned.plan, target=replace(planned.plan.target, grid=GridSpec(4, 4)))
    with pytest.raises(renderer.RenderError, match="Unsupported output raster chroma grid"):
        replay_crop_plan(unsupported, source, dest)
    assert dest.read_bytes() == sentinel_bytes

    huge_dar = Fraction(2000, 1)
    with pytest.raises(PlanValidationError, match="Output raster 4000x2 exceeds media limits"):
        plan_video(source, target_dar=huge_dar)
    big_raster = replace(planned.plan.target, dar=huge_dar, output_width=4000, output_height=2)
    with pytest.raises(renderer.RenderError, match="Output raster 4000x2 exceeds media limits"):
        replay_crop_plan(replace(planned.plan, target=big_raster), source, dest)
    with pytest.raises(InspectionError, match="Video frame inventory 5 exceeds limit 4"):
        plan_video(source, max_frames=4)
    with pytest.raises(renderer.RenderError, match="Video frame inventory 6 exceeds limit 4"):
        replay_crop_plan(planned.plan, source, dest, max_frames=4)
    assert dest.read_bytes() == sentinel_bytes
    assert list(dest_dir.iterdir()) == [dest]

    # Simulate a candidate that lost its trailing audio stream; exercise real verification.
    run_media = renderer.run_media

    def _drop_audio(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        if kwargs["stage"] == "FFmpeg replay":
            return run_media(
                [*cmd[:-1], "-an", cmd[-1]],
                error=renderer.RenderError,
                stage="FFmpeg replay",
                cwd=str(kwargs["cwd"]),
            )
        return run_media(cmd, error=renderer.RenderError, stage=str(kwargs["stage"]), timeout=30)

    with monkeypatch.context() as patch:
        patch.setattr(renderer, "run_media", _drop_audio)
        with pytest.raises(VerificationError, match="streams: stream count 1 != source 2"):
            replay_crop_plan(
                planned.plan, source, dest, encoding=EncodingConfig(preset="ultrafast")
            )
    assert dest.read_bytes() == sentinel_bytes
    assert list(dest_dir.iterdir()) == [dest]

    # 3. Interruption during verification -> preserves destination and cleans temp candidate
    def _interrupt_verify(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt("simulated interrupt")

    monkeypatch.setattr("facescope.renderer.verify_rendered_output", _interrupt_verify)
    with pytest.raises(KeyboardInterrupt):
        replay_crop_plan(planned.plan, source, dest, encoding=EncodingConfig(preset="ultrafast"))
    assert dest.read_bytes() == sentinel_bytes
    assert list(dest_dir.iterdir()) == [dest]

    # 4. Changed source bytes -> SourceMismatchError, preserves destination
    source.write_bytes(source.read_bytes() + b"\x00")
    with pytest.raises(SourceMismatchError):
        replay_crop_plan(planned.plan, source, dest)
    assert dest.read_bytes() == sentinel_bytes
