"""Opt-in Linux benchmark; not collected by pytest. See docs/RELEASE_CHECKS.md."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path


def _sample(pid: int) -> tuple[int, int, int, int]:
    pending = [pid]
    parent = children = largest_child = spill = 0
    files: set[tuple[int, int]] = set()
    while pending:
        current = pending.pop()
        proc = Path(f"/proc/{current}")
        try:
            status = (proc / "status").read_text()
            rss = next(
                int(line.split()[1]) * 1024
                for line in status.splitlines()
                if line.startswith("VmRSS:")
            )
        except (OSError, StopIteration):
            continue
        if current == pid:
            parent = rss
        else:
            children += rss
            largest_child = max(largest_child, rss)
        try:
            pending.extend(
                int(child) for child in (proc / f"task/{current}/children").read_text().split()
            )
        except OSError:
            pass
        if current == pid:
            for fd in (proc / "fd").iterdir():
                try:
                    if not fd.readlink().name.endswith(" (deleted)"):
                        continue
                    stat = fd.stat()
                except OSError:
                    continue
                key = (stat.st_dev, stat.st_ino)
                if key not in files:
                    files.add(key)
                    spill += stat.st_size
    return parent, children, largest_child, spill


def _worker(source: Path, model: Path, output: Path, policy: str, expected_frames: int) -> None:
    from facescope import PlanningPolicy, plan_video, replay_crop_plan

    started = time.monotonic()
    result = plan_video(
        source, model_path=model, policy=PlanningPolicy(policy), max_frames=expected_frames
    )
    planned = time.monotonic()
    geometry = result.plan.source_geometry
    if geometry.frame_count != expected_frames:
        raise ValueError(f"Expected {expected_frames} frames, found {geometry.frame_count}")
    replay = replay_crop_plan(result.plan, source, output, max_frames=expected_frames)
    if replay.verification is None:
        raise RuntimeError("Replay did not verify")
    with model.open("rb") as file:
        model_sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    print(
        json.dumps(
            {
                "frames": geometry.frame_count,
                "frame_rate": str(result.inspected.frame_rate),
                "duration_seconds": geometry.frame_count / float(result.inspected.frame_rate),
                "source_bytes": source.stat().st_size,
                "model_sha256": model_sha256,
                "shots": len(result.plan.shots),
                "retained_protected_regions": sum(
                    len(s.protected_regions) for s in result.plan.shots
                ),
                "retained_applied_tops": sum(len(s.applied_tops) for s in result.plan.shots),
                "analysis_seconds": result.analysis_seconds,
                "planning_seconds": result.planning_seconds,
                "plan_wall_seconds": planned - started,
                "verified_replay_wall_seconds": time.monotonic() - planned,
                "output_bytes": output.stat().st_size,
                "verification": "passed",
            }
        )
    )


def main() -> None:
    """Run the worker with exact input size and sample concurrent Linux RSS."""
    args = sys.argv[1:]
    if len(args) == 6 and args[0] == "--worker":
        _worker(Path(args[1]), Path(args[2]), Path(args[3]), args[4], int(args[5]))
        return
    if len(args) != 5 or not sys.platform.startswith("linux"):
        raise SystemExit(
            "Linux usage: benchmark_long_video.py SOURCE MODEL NEW_OUTPUT static|auto FRAME_COUNT"
        )
    source, model, output = (Path(arg).resolve() for arg in args[:3])
    if output.exists():
        raise SystemExit(f"Output already exists: {output}")
    if args[3] not in {"static", "auto"} or int(args[4]) < 1:
        raise SystemExit("Specify static or auto and a positive frame count")
    peaks = dict.fromkeys(
        (
            "tree_rss_bytes",
            "worker_rss_bytes",
            "children_rss_bytes",
            "largest_child_rss_bytes",
            "detection_spill_bytes",
            "schedule_bytes",
        ),
        0,
    )
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        command = [
            sys.executable,
            __file__,
            "--worker",
            str(source),
            str(model),
            str(output),
            *args[3:],
        ]
        with subprocess.Popen(command, env={**os.environ, "TMPDIR": temp}) as child:
            try:
                while child.poll() is None:
                    parent, children, largest_child, spill = _sample(child.pid)
                    schedule = 0
                    for file in Path(temp).glob("*/commands.txt"):
                        try:
                            schedule += file.stat().st_size
                        except FileNotFoundError:
                            pass
                    for key, value in zip(
                        peaks,
                        (parent + children, parent, children, largest_child, spill, schedule),
                        strict=True,
                    ):
                        peaks[key] = max(peaks[key], value)
                    time.sleep(0.02)
            finally:
                if child.poll() is None:
                    child.terminate()
            if child.returncode:
                raise SystemExit(child.returncode)
    print(
        json.dumps(
            {
                "facescope": version("facescope"),
                "python": platform.python_version(),
                "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[
                    0
                ],
                "ffprobe": subprocess.check_output(["ffprobe", "-version"], text=True).splitlines()[
                    0
                ],
                "policy": args[3],
                "sample_sleep_seconds": 0.02,
                "tree_rss_under_500_mb": 0 < peaks["tree_rss_bytes"] < 500_000_000,
                **peaks,
            }
        )
    )


if __name__ == "__main__":
    main()
