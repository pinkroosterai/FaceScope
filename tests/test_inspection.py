"""Integration and negative tests for Phase 3 MKV source inspection."""

from __future__ import annotations

import hashlib
import subprocess
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import pytest

from facescope import (
    GridSpec,
    InspectionError,
    PillarboxCrop,
    ProbeStatus,
    inspect_mkv_source,
    preflight_inspection_capabilities,
    probe_media,
)
from facescope.inspection import _probe_records  # pyright: ignore[reportPrivateUsage]


def _run_ffmpeg(*args: str) -> None:
    proc = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr}")


@pytest.mark.parametrize("pattern", ["pillarbox", "black", "wide"])
def test_probe_sampled_pillarbox_consensus(tmp_path: Path, pattern: str) -> None:
    source = tmp_path / "sample.mkv"
    filters = {
        "pillarbox": "drawbox=x=40:y=0:w=240:h=180:color=white:t=fill",
        "black": "null",
        "wide": "drawbox=x=0:y=0:w=320:h=180:color=white:t=fill",
    }
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=black:s=320x180:r=30:d=3",
        "-vf",
        filters[pattern],
        "-c:v",
        "ffv1",
        str(source),
    )
    result = probe_media(source)
    expected = (
        ProbeStatus.ELIGIBLE_PILLARBOXED if pattern == "pillarbox" else ProbeStatus.UNSUPPORTED_WIDE
    )
    assert result.status == expected
    assert result.pillarbox == (PillarboxCrop(40, 0, 240, 180) if pattern == "pillarbox" else None)
    assert result.sar == 1 and result.dar == Fraction(16, 9)
    assert result.duration == 3 and result.frame_count is None and result.vfr_hint is None
    assert result.fingerprint is not None and result.fingerprint.startswith("sample-sha256:")


def test_probe_remux_tag_and_cfr_uncertainty(tmp_path: Path) -> None:
    source = tmp_path / "tagged.mp4"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=160x120:d=0.25",
        "-c:v",
        "libx264",
        "-movflags",
        "use_metadata_tags",
        "-metadata",
        "remasterarr_processed=1",
        str(source),
    )
    scanned = probe_media(source, sample_pillarbox=False)
    assert scanned.status == ProbeStatus.REMUX_NEEDED
    assert scanned.interlaced is False and scanned.vfr_hint is None
    assert scanned.frame_count is not None
    assert not scanned.processed
    tagged = probe_media(source, processed_tag="REMASTERARR_PROCESSED", sample_pillarbox=False)
    assert tagged.status == ProbeStatus.ALREADY_PROCESSED
    assert tagged.fingerprint == scanned.fingerprint
    with pytest.raises(InspectionError, match="expected Matroska"):
        inspect_mkv_source(source)
    assert probe_media(tmp_path / "missing.mkv").status == ProbeStatus.INVALID


@pytest.mark.parametrize(
    ("filters", "extra", "status", "hint"),
    [
        (
            "setpts=PTS+floor(N/2)",
            ("-fps_mode", "passthrough"),
            ProbeStatus.UNSUPPORTED_VFR,
            "vfr_hint",
        ),
        ("tinterlace=interleave_top", (), ProbeStatus.UNSUPPORTED_INTERLACE, "interlaced"),
        ("null", ("-color_trc", "smpte2084"), ProbeStatus.UNSUPPORTED_HDR, "hdr_hint"),
        ("scale=1922:120", (), ProbeStatus.UNSUPPORTED_RESOLUTION, None),
    ],
)
def test_probe_positive_exclusions(
    tmp_path: Path, filters: str, extra: tuple[str, ...], status: ProbeStatus, hint: str | None
) -> None:
    source = tmp_path / "sample.mkv"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=160x120:d=0.6",
        "-vf",
        filters,
        "-c:v",
        "ffv1",
        *extra,
        str(source),
    )
    result = probe_media(source, sample_pillarbox=False)
    assert result.status == status
    assert result.moving_stream_count == 1
    if hint is not None:
        assert getattr(result, hint) is True
    with pytest.raises(InspectionError):
        inspect_mkv_source(source)


def test_preflight_inspection_succeeds() -> None:
    path = preflight_inspection_capabilities()
    assert Path(path).name == "ffprobe"


def test_fractional_cfr_anamorphic_offset_with_streams_and_chapters(tmp_path: Path) -> None:
    mkv = tmp_path / "anamorphic_offset.mkv"
    srt = tmp_path / "subs.srt"
    srt.write_text("1\n00:00:01,500 --> 00:00:01,900\nHello FaceScope\n", encoding="utf-8")
    meta = tmp_path / "chapters.txt"
    meta.write_text(
        ";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=1500\nEND=1900\ntitle=Intro\n",
        encoding="utf-8",
    )

    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=24000/1001:duration=0.4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=0.4",
        "-i",
        str(srt),
        "-i",
        str(meta),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map",
        "2:s:0",
        "-map_metadata",
        "3",
        "-vf",
        "setsar=10/11,format=yuv420p",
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
        str(mkv),
    )

    before_sha = hashlib.sha256(mkv.read_bytes()).hexdigest()
    inspected = inspect_mkv_source(mkv)
    after_sha = hashlib.sha256(mkv.read_bytes()).hexdigest()
    assert before_sha == after_sha

    assert inspected.stream_identity.stream_index == 0
    assert inspected.stream_identity.codec_name == "h264"
    assert inspected.source_geometry.stored_width == 320
    assert inspected.source_geometry.stored_height == 240
    assert inspected.source_geometry.sar == Fraction(10, 11)
    assert inspected.source_geometry.grid == GridSpec(x_step=2, y_step=2)
    assert inspected.source_geometry.frame_count == 10
    assert inspected.frame_rate == Fraction(24000, 1001)
    assert inspected.video_start_time == Fraction(3, 2)
    assert len(inspected.frame_pts_times) == 10
    assert inspected.frame_pts_times == tuple(sorted(inspected.frame_pts_times))

    assert inspected.color.color_primaries == "bt709"
    assert inspected.color.color_transfer == "bt709"
    assert inspected.color.color_space == "bt709"
    assert inspected.color.color_range == "tv"

    kinds = [s.codec_type for s in inspected.streams]
    assert kinds == ["video", "audio", "subtitle"]
    assert inspected.streams[1].language == "eng"
    assert len(inspected.chapters) == 1
    assert inspected.chapters[0].title == "Intro"


def test_vfr_counterexample_rejected(tmp_path: Path) -> None:
    # Build two short clips at different rates (10fps and 30fps) concatenated in VFR MKV
    seg1 = tmp_path / "seg1.mkv"
    seg2 = tmp_path / "seg2.mkv"
    vfr = tmp_path / "vfr.mkv"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=10:duration=0.4",
        "-c:v",
        "libx264",
        str(seg1),
    )
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=30:duration=0.4",
        "-c:v",
        "libx264",
        str(seg2),
    )
    concat_list = tmp_path / "concat.txt"
    concat_list.write_text(f"file '{seg1}'\nfile '{seg2}'\n", encoding="utf-8")
    _run_ffmpeg("-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(vfr))

    with pytest.raises(InspectionError, match="Variable frame rate"):
        inspect_mkv_source(vfr)


def test_rotated_video_rejected(tmp_path: Path) -> None:
    base = tmp_path / "base.mkv"
    rotated = tmp_path / "rotated.mkv"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=25:duration=0.2",
        "-c:v",
        "libx264",
        str(base),
    )
    _run_ffmpeg(
        "-display_rotation:v:0",
        "90",
        "-i",
        str(base),
        "-c",
        "copy",
        str(rotated),
    )
    with pytest.raises(InspectionError, match="Rotated"):
        inspect_mkv_source(rotated)


def test_interlaced_video_rejected(tmp_path: Path) -> None:
    interlaced = tmp_path / "interlaced.mkv"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=50:duration=0.2",
        "-vf",
        "tinterlace=mode=interleave_top",
        "-flags",
        "+ildct+ilme",
        "-c:v",
        "libx264",
        str(interlaced),
    )
    with pytest.raises(InspectionError, match=r"[Ii]nterlaced"):
        inspect_mkv_source(interlaced)


def test_hdr_video_rejected(tmp_path: Path) -> None:
    hdr = tmp_path / "hdr.mkv"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=25:duration=0.2",
        "-vf",
        "format=yuv420p10le",
        "-color_primaries",
        "bt2020",
        "-color_trc",
        "smpte2084",
        "-colorspace",
        "bt2020nc",
        "-c:v",
        "libx264",
        str(hdr),
    )
    with pytest.raises(InspectionError, match=r"HDR|SDR"):
        inspect_mkv_source(hdr)


def test_multiple_video_streams_rejected(tmp_path: Path) -> None:
    multi = tmp_path / "multi_video.mkv"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=25:duration=0.2",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=25:duration=0.2",
        "-map",
        "0:v:0",
        "-map",
        "1:v:0",
        "-c:v",
        "libx264",
        str(multi),
    )
    with pytest.raises(InspectionError, match="video streams"):
        inspect_mkv_source(multi)


def test_non_mkv_and_malformed_rejected(tmp_path: Path) -> None:
    mp4 = tmp_path / "clip.mp4"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=25:duration=0.2",
        "-c:v",
        "libx264",
        str(mp4),
    )
    with pytest.raises(InspectionError, match="Matroska"):
        inspect_mkv_source(mp4)

    corrupt = tmp_path / "corrupt.mkv"
    corrupt.write_bytes(b"not-a-valid-matroska-stream")
    with pytest.raises(InspectionError):
        inspect_mkv_source(corrupt)


def test_probe_capture_rejects_inventory_over_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "probe.mkv"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=160x120",
        "-frames:v",
        "1",
        "-c:v",
        "ffv1",
        str(source),
    )
    monkeypatch.setattr("facescope.inspection.MAX_PROBE_BYTES", 64)
    with pytest.raises(InspectionError, match="ffprobe inventory exceeds 64 bytes"):
        inspect_mkv_source(source)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b'{\n    "frames": [\n        {\n            ' + b"x" * (1024 * 1024), "exceeds"),
        (b'{\n    "frames": [\n        {\n        }\n', "Truncated"),
    ],
)
def test_probe_stream_rejects_bad_records(tmp_path: Path, payload: bytes, message: str) -> None:
    from sys import executable

    fake = tmp_path / "fake_probe.py"
    fake.write_text(f"#!{executable}\nimport sys\nsys.stdout.buffer.write({payload!r})\n")
    fake.chmod(0o700)
    with pytest.raises(InspectionError, match=message):
        list(_probe_records(str(fake), [], section="frames"))


def test_oversized_source_rejected_without_decoding(tmp_path: Path) -> None:
    source = tmp_path / "oversized.mkv"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=1922x32:rate=25",
        "-frames:v",
        "1",
        "-c:v",
        "ffv1",
        str(source),
    )
    with pytest.raises(InspectionError, match="Source raster 1922x32 exceeds media limits"):
        inspect_mkv_source(source)


def test_cover_picture_before_moving_stream_rejected(tmp_path: Path) -> None:
    source = tmp_path / "ambiguous.mkv"
    source.write_bytes(b"mocked by ffprobe fixture")
    container = {
        "format": {"format_name": "matroska,webm"},
        "streams": [
            {
                "index": 0,
                "codec_type": "video",
                "codec_name": "mjpeg",
                "disposition": {"attached_pic": 1},
            },
            {
                "index": 1,
                "codec_type": "video",
                "codec_name": "h264",
                "disposition": {"attached_pic": 0},
            },
        ],
    }
    with patch("facescope.inspection._run_ffprobe", return_value=container) as probe:
        with pytest.raises(InspectionError, match="first video stream must be the moving picture"):
            inspect_mkv_source(source)
        probe.assert_called_once()


def test_ambiguous_missing_sar_and_conflicting_metadata_rejected(tmp_path: Path) -> None:
    valid_mkv = tmp_path / "valid.mkv"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=25:duration=0.2",
        "-c:v",
        "libx264",
        str(valid_mkv),
    )

    # Simulate ffprobe reporting missing/zero SAR so silent 1:1 assumption is prevented
    missing_sar_container = {
        "format": {"format_name": "matroska,webm", "start_time": "0.000000"},
        "streams": [
            {
                "index": 0,
                "codec_type": "video",
                "codec_name": "h264",
                "width": 160,
                "height": 120,
                "pix_fmt": "yuv420p",
                "sample_aspect_ratio": "0:1",
                "r_frame_rate": "25/1",
                "time_base": "1/1000",
                "field_order": "progressive",
                "disposition": {"attached_pic": 0},
            }
        ],
        "chapters": [],
    }
    pix_fmt_table: dict[str, object] = {
        "pixel_formats": [
            {
                "name": "yuv420p",
                "log2_chroma_w": 1,
                "log2_chroma_h": 1,
                "flags": {},
                "components": [{"bit_depth": 8}, {"bit_depth": 8}, {"bit_depth": 8}],
            }
        ]
    }
    frames_payload = {
        "frames": [
            {
                "width": 160,
                "height": 120,
                "pix_fmt": "yuv420p",
                "sample_aspect_ratio": "1:1",
                "interlaced_frame": 0,
                "repeat_pict": 0,
                "pts_time": "0.000000",
            }
        ]
    }

    with patch(
        "facescope.inspection._run_ffprobe",
        side_effect=[missing_sar_container, pix_fmt_table],
    ):
        with pytest.raises(InspectionError, match="sample_aspect_ratio"):
            inspect_mkv_source(valid_mkv)

    # Simulate conflicting stream vs frame SAR
    conflict_container = {
        "format": {"format_name": "matroska,webm", "start_time": "0.000000"},
        "streams": [
            {
                "index": 0,
                "codec_type": "video",
                "codec_name": "h264",
                "width": 160,
                "height": 120,
                "pix_fmt": "yuv420p",
                "sample_aspect_ratio": "10:11",
                "r_frame_rate": "25/1",
                "time_base": "1/1000",
                "field_order": "progressive",
                "disposition": {"attached_pic": 0},
            }
        ],
        "chapters": [],
    }
    with (
        patch(
            "facescope.inspection._run_ffprobe",
            side_effect=[conflict_container, pix_fmt_table],
        ),
        patch(
            "facescope.inspection._probe_records",
            return_value=(frame for frame in frames_payload["frames"]),
        ),
    ):
        with pytest.raises(InspectionError, match="conflicts with stream SAR"):
            inspect_mkv_source(valid_mkv)
