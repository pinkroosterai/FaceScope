"""Opt-in offline artifact check for the installed FaceScope command."""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import pty
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

_PORTRAIT = "88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5"
_MODEL = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
_EXAMPLE = "facescope clip.mkv wide.mkv --model models/face_detection_yunet_2023mar.onnx"
_STAGES = (
    "facescope: planning crop...\n"
    "facescope: rendering and verifying...\n"
    "facescope: publishing output...\n"
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _plain(output: str) -> bool:
    return all(token not in output for token in ("\x1b", "Traceback", "BrokenPipe"))


def _check_help(help_text: str) -> None:
    _require(_plain(help_text) and _EXAMPLE in help_text, "Help is not plain or lacks the example")
    _require(max(map(len, help_text.splitlines())) <= 80, "Help exceeds 80 columns")


def _check_shell(command: Path, args: list[str]) -> None:
    env = {**os.environ, "PATH": "", "PYTHON_COLORS": "1", "TERM": "xterm-256color"}
    for options, status in ((["--help"], 0), ([], 2), (["--no-such-option"], 2), (args, 1)):
        result = subprocess.run(
            [command, *options], env=env, capture_output=True, text=True, timeout=15
        )
        _require(result.returncode == status, f"Wrong status for {options}: {result.stderr}")
        if status == 0:
            _require(not result.stderr, f"Help leaked to stderr: {result.stderr}")
            _check_help(result.stdout)
        else:
            expected = "on PATH" if status == 1 else "usage: facescope"
            _require(
                not result.stdout and _plain(result.stderr) and expected in result.stderr,
                f"Wrong error streams: {result.stdout!r}, {result.stderr!r}",
            )

    reader, writer = pty.openpty()
    try:
        try:
            result = subprocess.run(
                [command, "--help"], env=env, stdout=writer, stderr=subprocess.PIPE, timeout=15
            )
        finally:
            os.close(writer)
        _require(result.returncode == 0 and not result.stderr, f"Terminal help failed: {result}")
        output = bytearray()
        while True:
            try:
                chunk = os.read(reader, 4096)
            except OSError as exc:
                if exc.errno != errno.EIO:  # Linux PTY hangup after draining output.
                    raise
                break
            if not chunk:
                break
            output.extend(chunk)
        _check_help(output.decode())
    finally:
        os.close(reader)

    reader, writer = os.pipe()
    os.close(reader)
    try:
        result = subprocess.run(
            [command, "--help"], stdout=writer, stderr=subprocess.PIPE, timeout=15
        )
        _require(result.returncode == 1 and not result.stderr, f"Non-quiet closed pipe: {result}")
    finally:
        os.close(writer)


def _check_interrupt(command: Path, args: list[str], workspace: Path) -> None:
    # Stop in a live FFprobe child so scheduling never decides which stage receives Ctrl-C.
    shim_dir = workspace / "shim"
    shim_dir.mkdir()
    marker = shim_dir / "ready"
    shim = shim_dir / "ffprobe"
    shim.write_text(
        f"#!{sys.executable}\n"
        "import os, signal\nfrom pathlib import Path\n"
        f"Path({str(marker)!r}).write_text(str(os.getpid()))\n"
        "signal.pause()\n",
        encoding="utf-8",
    )
    shim.chmod(0o755)
    with subprocess.Popen(
        [command, *args],
        env={**os.environ, "PATH": f"{shim_dir}{os.pathsep}{os.environ['PATH']}"},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as proc:
        try:
            deadline = time.monotonic() + 15
            pid = ""
            while time.monotonic() < deadline and proc.poll() is None:
                if marker.exists() and (pid := marker.read_text()).isdigit():
                    break
                time.sleep(0.01)
            _require(pid.isdigit(), "Installed command did not reach a live FFprobe child")
            os.killpg(proc.pid, signal.SIGINT)
            stdout, stderr = proc.communicate(timeout=10)
            _require(
                proc.returncode == -signal.SIGINT
                and not stdout
                and stderr == "facescope: planning crop...\nfacescope: interrupted.\n",
                f"Unexpected interrupt status or streams: {proc.returncode}, "
                f"{stdout!r}, {stderr!r}",
            )
            try:
                os.kill(int(pid), 0)
            except OSError as exc:
                if exc.errno != errno.ESRCH:
                    raise
            else:
                raise RuntimeError("Interrupted command left FFprobe running")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)


def _capture(*command: str | Path) -> bytes:
    return subprocess.check_output(command, timeout=30)


def _check_video(source: Path, output: Path) -> None:
    def probe(path: Path) -> dict[str, str | int]:
        return json.loads(
            _capture(
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,sample_aspect_ratio,display_aspect_ratio",
                "-of",
                "json",
                path,
            )
        )["streams"][0]

    _require(
        probe(source)
        == {
            "width": 256,
            "height": 512,
            "sample_aspect_ratio": "2:1",
            "display_aspect_ratio": "1:1",
        },
        "Unexpected source geometry",
    )
    _require(
        probe(output)
        == {
            "width": 512,
            "height": 288,
            "sample_aspect_ratio": "1:1",
            "display_aspect_ratio": "16:9",
        },
        "Unexpected output geometry",
    )

    def luma(path: Path, height: int) -> np.ndarray[tuple[int, int], np.dtype[np.float32]]:
        data = _capture(
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            "-map",
            "0:v:0",
            "-vf",
            f"scale=512:{height}",
            "-frames:v",
            "1",
            "-threads",
            "1",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "-",
        )
        return np.frombuffer(data, dtype=np.uint8).reshape(height, 512).astype(np.float32)

    reference = luma(source, 512)
    actual = luma(output, 288)
    errors = [float(np.mean(np.abs(reference[y : y + 288] - actual))) for y in range(225)]
    top = errors.index(min(errors))
    # Independent image evidence: visible eyes and chin are around rows 100 to 180.
    # The center crop starts at 112; require real match above it, without pinning a detector box.
    _require(
        top <= 90 and errors[top] < 5 and errors[top] < errors[112] / 2,
        f"Expected a tight image match retaining the upper face; got row {top}, "
        f"luma error {errors[top]:.2f}, center {errors[112]:.2f}",
    )
    print(f"PASS: 256x512 SAR 2:1 → 512x288 SAR 1:1; upper crop matched at row {top}")

    def audio_packets(path: Path) -> list[dict[str, str]]:
        return json.loads(
            _capture(
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_packets",
                "-show_entries",
                "packet=pts_time,duration_time,data_hash",
                "-show_data_hash",
                "sha256",
                "-of",
                "json",
                path,
            )
        )["packets"]

    packets = audio_packets(source)
    _require(bool(packets) and packets == audio_packets(output), "Audio payload or timing changed")
    print(f"PASS: {len(packets)} audio packet hashes and timestamps unchanged")


def _smoke(command: Path, portrait: Path, model: Path, workspace: Path) -> None:
    for file, digest in ((portrait, _PORTRAIT), (model, _MODEL)):
        _require(
            hashlib.sha256(file.read_bytes()).hexdigest() == digest, f"Wrong SHA-256 for {file}"
        )
    _require(shutil.which("ffmpeg") is not None, "FFmpeg is missing")
    source = workspace / "clip.mkv"
    output = workspace / "wide.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-loop",
            "1",
            "-framerate",
            "24",
            "-i",
            portrait,
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.5",
            "-vf",
            "scale=256:512,setsar=2/1,format=yuv420p",
            "-t",
            "0.5",
            "-threads",
            "1",
            "-c:v",
            "ffv1",
            "-c:a",
            "pcm_s16le",
            source,
        ],
        check=True,
        timeout=30,
    )
    source_digest = hashlib.sha256(source.read_bytes()).digest()
    args = [source.name, output.name, "--model", str(model)]
    # Relative names deliberately match the documented command; all scratch files are isolated.
    os.chdir(workspace)
    _check_shell(command, args)
    _check_interrupt(command, args, workspace)
    _require(
        not output.exists() and not list(workspace.glob(".facescope-*")), "Interrupt left files"
    )
    print("PASS: plain terminal and pipe help, exit statuses, Ctrl-C and closed stdout")
    result = subprocess.run([command, *args], capture_output=True, text=True, timeout=60)
    _require(
        result.returncode == 0 and result.stdout == "wide.mkv\n" and result.stderr == _STAGES,
        f"Conversion failed: {result.returncode}, {result.stdout!r}, {result.stderr!r}",
    )
    _require(
        {p.name for p in workspace.iterdir()} == {source.name, output.name, "shim"},
        "Conversion left work files or a saved plan",
    )
    _require(hashlib.sha256(source.read_bytes()).digest() == source_digest, "Source changed")
    _check_video(source, output)


def main() -> int:
    """Check a real installed entry point with provisioned local fixture assets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--command", required=True, type=Path, help="installed facescope executable"
    )
    parser.add_argument("--portrait", required=True, type=Path, help="pinned NASA portrait PNG")
    parser.add_argument("--model", required=True, type=Path, help="pinned local YuNet ONNX file")
    args = parser.parse_args()
    original = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="facescope-cli-smoke-") as temp:
        try:
            _smoke(
                args.command.absolute(), args.portrait.resolve(), args.model.resolve(), Path(temp)
            )
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            print(f"CLI smoke failed: {exc}", file=sys.stderr)
            return 1
        finally:
            os.chdir(original)
    return 0


if __name__ == "__main__":
    sys.exit(main())
