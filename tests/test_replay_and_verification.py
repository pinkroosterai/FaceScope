"""Integration tests for Phase 5 single-pass verified replay and safe atomic publication."""

from __future__ import annotations

import hashlib
import json
import socket
import subprocess
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from facescope import (
    AdaptiveCutDetector,
    EncodingConfig,
    PlanValidationError,
    RawDetection,
    SourceMismatchError,
    VerificationError,
    VerificationReport,
    dump_plan_json,
    load_plan_json,
    plan_video,
    preflight_replay_capabilities,
    replay_crop_plan,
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
        assert int(frames[idx].max()) > 220
        assert int((frames[idx].mean(axis=1) > 15).sum()) >= 35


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

    # 2. Verification failure -> raises VerificationError, preserves destination, no temp file left
    def _failing_verify(*_args: object, **_kwargs: object) -> VerificationReport:
        from facescope import VerificationCheck

        return VerificationReport(checks=(VerificationCheck("forced", False, "forced fail"),))

    monkeypatch.setattr("facescope.renderer.verify_rendered_output", _failing_verify)
    with pytest.raises(VerificationError):
        replay_crop_plan(planned.plan, source, dest, encoding=EncodingConfig(preset="ultrafast"))
    assert dest.read_bytes() == sentinel_bytes
    assert list(dest_dir.iterdir()) == [dest]

    # 3. Interruption during verification -> preserves destination and cleans temp candidate
    def _interrupt_verify(*_args: object, **_kwargs: object) -> VerificationReport:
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
