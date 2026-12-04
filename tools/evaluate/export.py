"""Lossless, video-only shot and comparison exports verified against their inputs."""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from facescope.geometry import centered_crop_top
from facescope.inspection import InspectedSource
from facescope.plan import CropPlan, ShotPlan
from tools.evaluate.scoring import QUEUES, ShotScore, ranked

_TB = "1/1000000"
_REBASE = f"settb={_TB},setpts=PTS-STARTPTS"
_FFMPEG = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-n", "-filter_threads", "1"]
_ENCODE = [
    "-an",
    "-c:v",
    "ffv1",
    "-threads",
    "2",
    "-enc_time_base",
    _TB,
    "-fps_mode",
    "passthrough",
    "-map_metadata",
    "-1",
    "-map_chapters",
    "-1",
]
MAX_PREVIEWS = 40


@dataclass(frozen=True, slots=True)
class Artifact:
    shot: int
    kind: str
    path: str


@dataclass(frozen=True, slots=True)
class FrameInventory:
    dimensions: tuple[int, int]
    sar: Fraction
    pts: tuple[Fraction, ...]
    hashes: tuple[str, ...]


def preview_shots(scores: Sequence[ShotScore], limit: int) -> list[ShotScore]:
    """Deduplicate round-robin across queues; no queue gets all slots by default."""
    queues = [ranked(scores, queue) for queue, _ in QUEUES]
    selected: dict[int, ShotScore] = {}
    for i in range(max(map(len, queues))):
        for queue in queues:
            if len(selected) == limit:
                return list(selected.values())
            if i < len(queue):
                selected.setdefault(queue[i].number, queue[i])
    return list(selected.values())


def _run(args: list[str], stage: str) -> str:
    result = subprocess.run(
        [*_FFMPEG, *args],
        capture_output=True,
        text=True,
        timeout=24 * 60 * 60,
        check=False,
    )
    if result.returncode:
        raise ValueError(f"{stage}: {result.stderr.strip()[-3000:]}")
    return result.stdout


def _inventory(path: Path, stream: int, *, rgb: bool = False) -> FrameInventory:
    filters = _REBASE + (",format=bgr24" if rgb else "")
    result = _run(
        [
            "-copyts",
            "-i",
            str(path),
            "-map",
            f"0:{stream}",
            "-vf",
            filters,
            "-an",
            "-c:v",
            "rawvideo",
            "-threads",
            "1",
            "-enc_time_base",
            _TB,
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "bgr24" if rgb else "+",
            "-f",
            "framehash",
            "-",
        ],
        f"Decode checksums for {path.name}",
    )
    headers: dict[str, str] = {}
    pts: list[Fraction] = []
    hashes: list[str] = []
    for line in result.splitlines():
        if line.startswith("#"):
            key, _, value = line.partition(":")
            headers[key] = value.strip()
        else:
            _, _, tick, _, _, digest = line.split(",", maxsplit=5)
            pts.append(Fraction(int(tick), 1_000_000))
            hashes.append(digest.strip())
    if headers.get("#tb 0") != _TB or headers.get("#hash") != "SHA256" or not hashes:
        raise ValueError(f"Invalid frame checksum inventory: {path.name}")
    dimensions = headers.get("#dimensions 0", "").split("x")
    if len(dimensions) != 2 or "#sar 0" not in headers:
        raise ValueError(f"Missing raster or sample aspect ratio: {path.name}")
    return FrameInventory(
        (int(dimensions[0]), int(dimensions[1])),
        Fraction(headers["#sar 0"]),
        tuple(pts),
        tuple(hashes),
    )


def _reference_paths(
    directory: Path, inspected: InspectedSource, shots: Sequence[ShotScore], *, all_shots: bool
) -> dict[int, Path]:
    directory.mkdir()
    cumulative = 0
    boundaries: list[str] = []
    for shot in shots[:-1]:
        cumulative += shot.end - shot.start
        boundaries.append(str(cumulative))
    # Positions in a selected-only stream are contiguous even when their source PTS are not.
    selection = "+".join(f"between(n,{s.start},{s.end - 1})" for s in shots)
    filters = _REBASE if all_shots else f"select='{selection}',{_REBASE}"
    options = ["-pix_fmt", "+", "-g", "1"]
    if boundaries:
        options += [
            "-f",
            "segment",
            "-segment_format",
            "nut",
            "-segment_frames",
            ",".join(boundaries),
            "-reset_timestamps",
            "1",
            "-segment_start_number",
            "1",
        ]
        destination = directory / "reference-%06d.nut"
    else:
        destination = directory / "reference-000001.nut"
    _run(
        [
            "-copyts",
            "-i",
            str(inspected.path),
            "-map",
            f"0:{inspected.stream_identity.stream_index}",
            "-vf",
            filters,
            *_ENCODE,
            *options,
            str(destination),
        ],
        "Encode source shots",
    )
    files = sorted(directory.glob("*.nut"))
    if len(files) != len(shots):
        raise ValueError(f"Expected {len(shots)} reference shots, found {len(files)}")
    paths: dict[int, Path] = {}
    # Use source shot IDs rather than segment ordinals, including in subsets.
    for shot, path in zip(shots, files, strict=True):
        paths[shot.number] = path.rename(directory / f"shot-{shot.number:06d}.nut")
    return paths


def _relative(timestamps: Sequence[Fraction]) -> tuple[Fraction, ...]:
    return tuple(t - timestamps[0] for t in timestamps)


def _row_expression(tops: Sequence[int], start: int, end: int) -> str:
    if all(tops[i] == tops[start] for i in range(start, end)):
        return str(tops[start])
    mid = (start + end) // 2
    return f"if(lt(n,{mid}),{_row_expression(tops, start, mid)},{_row_expression(tops, mid, end)})"


def _verify_panel_pixels(
    path: Path, expected: FrameInventory, shot: ShotPlan, plan: CropPlan, center: int
) -> None:
    geom = plan.source_geometry
    width, height = geom.active_stored_width, int(shot.crop.height)
    stride = geom.stored_width * 3
    frame_size = stride * geom.stored_height
    x = geom.active_x * 3
    cmd = [
        *_FFMPEG,
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-vf",
        "format=bgr24",
        "-threads",
        "1",
        "-fps_mode",
        "passthrough",
        "-c:v",
        "rawvideo",
        "-f",
        "rawvideo",
        "-",
    ]
    with (
        tempfile.TemporaryFile() as log,
        subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, stdin=subprocess.DEVNULL) as proc,
    ):
        pipe = proc.stdout
        assert pipe is not None
        try:
            for i, digest in enumerate(expected.hashes):
                frame = pipe.read(frame_size)
                if len(frame) != frame_size:
                    raise ValueError(f"Short panel verification input: {path.name}, frame {i}")
                pixels = memoryview(frame)
                selected = int(shot.crop_at_frame(shot.start_frame + i).top)
                hasher = hashlib.sha256()
                for y in range(height):
                    for top in (center, selected):
                        start = (y + top) * stride + x
                        hasher.update(pixels[start : start + width * 3])
                if hasher.hexdigest() != digest:
                    raise ValueError(
                        f"Panel pixels disagree with crop plan: {path.name}, frame {i}"
                    )
            if pipe.read(1) or proc.wait(timeout=10):
                raise ValueError(
                    f"Panel verification has extra frames or a decode error: {path.name}"
                )
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def _write_preview(
    reference: Path, path: Path, shot: ShotPlan, plan: CropPlan, pts: tuple[Fraction, ...]
) -> None:
    geom = plan.source_geometry
    width, height = geom.active_stored_width, int(shot.crop.height)
    center = centered_crop_top(geom, height)
    y = (
        _row_expression(shot.applied_tops, 0, len(shot.applied_tops))
        if shot.applied_tops
        else str(shot.crop_at_frame(shot.start_frame).top)
    )
    crop = f"crop={width}:{height}:{geom.active_x}:"
    graph = (
        f"[0:v]format=bgr0,{_REBASE},split[a][b];[a]{crop}{center}[c];"
        f"[b]{crop}'{y}'[s];[c][s]hstack=inputs=2,setsar={geom.sar}:max=2147483647[out]"
    )
    # Filter script avoids argv length limits on long per-frame schedules.
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        script = Path(temp) / "panel.filter"
        script.write_text(graph, encoding="ascii")
        _run(
            [
                "-copyts",
                "-i",
                str(reference),
                "-filter_complex_threads",
                "1",
                "-filter_complex_script",
                str(script),
                "-map",
                "[out]",
                *_ENCODE,
                str(path),
            ],
            f"Encode review for {reference.name}",
        )
    panel = _inventory(path, 0, rgb=True)
    if panel.pts != pts or panel.dimensions != (width * 2, height) or panel.sar != geom.sar:
        raise ValueError(f"Panel frame timing or display geometry changed: {path.name}")
    _verify_panel_pixels(reference, panel, shot, plan, center)


def export_media(
    out: Path,
    inspected: InspectedSource,
    plan: CropPlan,
    scores: Sequence[ShotScore],
    *,
    all_shots: bool,
    preview_limit: int,
    artifacts: list[Artifact],
) -> None:
    previews = preview_shots(scores, preview_limit)
    references = scores if all_shots else sorted(previews, key=lambda s: s.number)
    if not references:
        return
    geom = plan.source_geometry
    original = _inventory(inspected.path, plan.stream.stream_index)
    if (
        original.pts != _relative(inspected.frame_pts_times)
        or original.sar != geom.sar
        or original.dimensions != (geom.stored_width, geom.stored_height)
    ):
        raise ValueError(
            "Source raster, SAR or microsecond PTS differ from the inspected inventory"
        )
    with tempfile.TemporaryDirectory(dir=out) as temp:
        directory = (out if all_shots else Path(temp)) / "source-shots"
        paths = _reference_paths(directory, inspected, references, all_shots=all_shots)
        verified: dict[int, tuple[Fraction, ...]] = {}
        for score in references:
            path = paths[score.number]
            excerpt = _inventory(path, 0)
            pts = _relative(original.pts[score.start : score.end])
            if (
                excerpt.pts != pts
                or excerpt.hashes != original.hashes[score.start : score.end]
                or excerpt.dimensions != original.dimensions
                or excerpt.sar != original.sar
            ):
                raise ValueError(
                    f"Source frame identity, display geometry or timing mismatch: {path.name}"
                )
            verified[score.number] = pts
            if all_shots:
                artifacts.append(Artifact(score.number, "source", str(path.relative_to(out))))
        if previews:
            (out / "review").mkdir()
        for score in previews:
            path = out / "review" / f"shot-{score.number:06d}.nut"
            _write_preview(
                paths[score.number],
                path,
                plan.shots[score.number - 1],
                plan,
                verified[score.number],
            )
            artifacts.append(Artifact(score.number, "review", str(path.relative_to(out))))
