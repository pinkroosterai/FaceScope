"""Parser and process contracts for the one-step CLI."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from facescope import ProbeStatus, probe_media
from facescope.cli import main

# Replace only the detector (not planning, rendering, or verification) for the
# fast process tests. The opt-in installed smoke uses the pinned real detector.
_HARNESS = """
import sys
from functools import partial
from pathlib import Path
from facescope import cli, renderer, VerificationCheck, VerificationReport

class EmptyDetector:
    input_size = (96, 96)

    def detect(self, canvas):
        return []

mode, *args = sys.argv[1:]
cli.plan_video = partial(cli.plan_video, face_detector=EmptyDetector())
if mode == 'verify-failure':
    renderer.verify_rendered_output = lambda *a, **k: VerificationReport((
        VerificationCheck('fixture check', False, 'forced verification failure'),
    ))
elif mode == 'race':
    verify = renderer.verify_rendered_output

    def competing_writer(*a, **k):
        report = verify(*a, **k)
        Path(args[1]).write_bytes(b'competitor')
        return report

    renderer.verify_rendered_output = competing_writer
sys.exit(cli.main(args))
"""


def _command(*args: str, mode: str | None = None) -> list[str]:
    if mode is None:
        return [sys.executable, "-m", "facescope.cli", *args]
    return [sys.executable, "-c", _HARNESS, mode, *args]


def _run(*args: str, mode: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(_command(*args, mode=mode), capture_output=True, text=True, timeout=30)


def _plain(stderr: str) -> None:
    assert "\x1b" not in stderr
    assert "Traceback" not in stderr


@pytest.mark.parametrize(
    "args",
    [["--unknown"], ["clip.mkv", "out.mkv", "--mod", "weights.onnx"], []],
)
def test_parse_rejects_bad_syntax_without_media_work(
    args: list[str], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", "")
    assert main(args) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("usage: facescope")
    assert "planning crop" not in captured.err
    _plain(captured.err)
    if not args:
        assert len(captured.err.splitlines()) <= 3
        assert "SOURCE DESTINATION" in captured.err and "--help" in captured.err


def test_help_has_prerequisites_status_and_example(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("PYTHON_COLORS", "1")
    monkeypatch.setenv("COLUMNS", "30")
    assert main(["--help"]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    _plain(captured.out)
    assert max(map(len, captured.out.splitlines())) <= 80
    assert "SOURCE DESTINATION" in captured.out
    assert "facescope clip.mkv wide.mkv --model" in captured.out
    assert "FFmpeg and FFprobe" in captured.out and "YuNet weights" in captured.out
    assert "--detect-pillarbox" in captured.out and "--processed-tag KEY" in captured.out
    assert "--static-headroom" in captured.out
    assert "0 success, 2 invalid invocation, 1 operation failed" in captured.out


@pytest.fixture
def media(tmp_path: Path) -> tuple[Path, Path, Path]:
    source = tmp_path / "source with spaces.mkv"
    model = tmp_path / "test.onnx"
    model.write_bytes(b"not real weights")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=96x108:rate=25",
            "-frames:v",
            "4",
            "-vf",
            "setsar=3/2",
            "-c:v",
            "ffv1",
            str(source),
        ],
        check=True,
        timeout=15,
    )
    return source, tmp_path / "wide.mkv", model


def _args(media: tuple[Path, Path, Path]) -> tuple[str, str, str, str]:
    source, destination, model = media
    return str(source), str(destination), "--model", str(model)


def test_cli_static_headroom_keeps_the_conversion_contract(media: tuple[Path, Path, Path]) -> None:
    result = _run(*_args(media), "--static-headroom", mode="normal")
    _, dest, _ = media
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"{dest}\n"
    assert dest.is_file()
    _plain(result.stderr)


def test_cli_writes_only_explicit_processed_marker(media: tuple[Path, Path, Path]) -> None:
    result = _run(*_args(media), "--processed-tag", "REMASTERARR_PROCESSED", mode="normal")
    _, dest, _ = media
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"{dest}\n"
    assert (
        probe_media(dest, processed_tag="REMASTERARR_PROCESSED", sample_pillarbox=False).status
        == ProbeStatus.ALREADY_PROCESSED
    )
    assert probe_media(dest, sample_pillarbox=False).status != ProbeStatus.ALREADY_PROCESSED


@pytest.mark.parametrize(
    ("case", "diagnostic", "hint"),
    [
        ("tools", "missing ffmpeg, ffprobe on PATH", "Install the supported FFmpeg"),
        ("model", "SHA-256 mismatch", "Check the video and the pinned YuNet weights"),
        ("model_path", "cannot read model", "Provision the pinned YuNet weights"),
        ("source", "cannot inspect source", "use supported SDR video"),
        ("parent", "cannot use destination", "Choose an existing writable directory"),
        ("parent_file", "cannot use destination", "Choose an existing writable directory"),
        ("encoder", "lacks required 'libx264'", "required FFmpeg capabilities"),
    ],
)
def test_operational_errors_return_one_and_explain_recovery(
    media: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    diagnostic: str,
    hint: str,
) -> None:
    source, destination, model = media
    if case == "tools":
        monkeypatch.setenv("PATH", "")
    elif case == "model_path":
        model = model.with_name("missing.onnx")
    elif case == "source":
        source = source.with_name("not-video.mkv")
        source.write_text("not a video")
    elif case == "parent":
        destination = destination.parent / "absent" / destination.name
    elif case == "parent_file":
        destination = model / destination.name
    elif case == "encoder":
        original = shutil.which("ffmpeg")
        assert original is not None
        shim = source.parent / "ffmpeg"
        shim.write_text(
            f"#!{sys.executable}\n"
            "import os, sys\nif '-encoders' in sys.argv:\n    sys.exit(0)\n"
            f"os.execv({original!r}, [{original!r}, *sys.argv[1:]])\n"
        )
        shim.chmod(0o755)
        monkeypatch.setenv("PATH", f"{source.parent}{os.pathsep}{os.environ['PATH']}")
    result = _run(
        *_args((source, destination, model)), mode="success" if case == "encoder" else None
    )
    assert result.returncode == 1 and result.stdout == ""
    assert diagnostic in result.stderr and hint in result.stderr
    _plain(result.stderr)
    assert not destination.exists()
    assert not (source.parent / "absent").exists()
    assert not list(source.parent.glob(".facescope-*"))


@pytest.mark.parametrize("kind", ["file", "directory", "source", "symlink", "hardlink", "dangling"])
def test_existing_output_entries_are_untouched(media: tuple[Path, Path, Path], kind: str) -> None:
    source, destination, model = media
    source_bytes = source.read_bytes()
    if kind == "file":
        destination.write_bytes(b"unchanged")
    elif kind == "directory":
        destination.mkdir()
    elif kind == "source":
        destination = source
    elif kind == "hardlink":
        destination.hardlink_to(source)
    elif kind == "symlink":
        destination.symlink_to(source)
    else:
        destination.symlink_to(source.with_name("absent.mkv"))
    before = destination.lstat()
    result = _run(*_args((source, destination, model)))
    assert result.returncode == 1 and result.stdout == ""
    assert "already exists" in result.stderr and "Choose a new output path" in result.stderr
    assert "planning crop" not in result.stderr
    assert destination.lstat() == before and source.read_bytes() == source_bytes
    if kind == "file":
        assert destination.read_bytes() == b"unchanged"


@pytest.mark.parametrize("mode", ["success", "race", "verify-failure"])
def test_replay_publication_requires_verification_and_preserves_a_race_winner(
    media: tuple[Path, Path, Path], mode: str
) -> None:
    source, destination, _ = media
    source_bytes = source.read_bytes()
    sentinel = source.parent / "unrelated.mkv"
    sentinel.write_bytes(b"not part of this conversion")
    result = _run(*_args(media), mode=mode)
    assert sentinel.read_bytes() == b"not part of this conversion"
    if mode == "success":
        assert result.returncode == 0, result.stderr
        assert result.stdout == f"{destination}\n"
        assert result.stderr.splitlines() == [
            "facescope: planning crop...",
            "facescope: rendering and verifying...",
            "facescope: publishing output...",
        ]
        assert destination.is_file()
    else:
        assert result.returncode == 1 and result.stdout == ""
        if mode == "race":
            assert "already exists" in result.stderr and destination.read_bytes() == b"competitor"
        else:
            assert "forced verification failure" in result.stderr and not destination.exists()
            assert "publishing output" not in result.stderr
    _plain(result.stderr)
    assert source.read_bytes() == source_bytes and not list(source.parent.glob(".facescope-*"))
    assert not list(source.parent.glob("*.json"))


@pytest.mark.parametrize("help_only", [True, False])
def test_closed_stdout_pipe_is_quiet_and_does_not_undo_publication(
    media: tuple[Path, Path, Path], help_only: bool
) -> None:
    command = _command("--help") if help_only else _command(*_args(media), mode="success")
    reader, writer = os.pipe()
    os.close(reader)
    try:
        result = subprocess.run(
            command, stdout=writer, stderr=subprocess.PIPE, text=True, timeout=30
        )
    finally:
        os.close(writer)
    assert result.returncode == 1
    _plain(result.stderr)
    assert "BrokenPipe" not in result.stderr
    assert media[1].exists() is not help_only


@pytest.mark.parametrize(
    ("stage", "group"), [("planning", False), ("rendering", False), ("rendering", True)]
)
def test_interrupt_preserves_source_and_reaps_live_media_child(
    media: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch, stage: str, group: bool
) -> None:
    source, destination, _ = media
    source_bytes = source.read_bytes()
    tool = "ffprobe" if stage == "planning" else "ffmpeg"
    original = shutil.which(tool)
    assert original is not None
    ready = source.parent / "child.pid"
    shim = source.parent / tool
    shim.write_text(
        f"#!{sys.executable}\n"
        "import os, signal, sys\nfrom pathlib import Path\n"
        f"if {stage == 'planning'!r} or '-y' in sys.argv:\n"
        f"    Path({str(ready)!r}).write_text(str(os.getpid()))\n"
        "    signal.pause()\n"
        f"os.execv({original!r}, [{original!r}, *sys.argv[1:]])\n"
    )
    shim.chmod(0o755)
    monkeypatch.setenv("PATH", f"{source.parent}{os.pathsep}{os.environ['PATH']}")
    with subprocess.Popen(
        _command(*_args(media), mode="success"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as proc:
        try:
            deadline = time.monotonic() + 15
            pid = ""
            while time.monotonic() < deadline and proc.poll() is None:
                if ready.exists() and (pid := ready.read_text()).isdigit():
                    break
                time.sleep(0.01)
            if not pid.isdigit():
                pytest.fail(f"no synchronized {tool} child before timeout")
            assert proc.stderr is not None
            assert proc.stderr.readline() == "facescope: planning crop...\n"
            if stage == "rendering":
                assert proc.stderr.readline() == "facescope: rendering and verifying...\n"
                assert list(source.parent.glob(".facescope-*/*.tmp.mkv"))
            if group:
                os.killpg(proc.pid, signal.SIGINT)
            else:
                proc.send_signal(signal.SIGINT)
            stdout, stderr = proc.communicate(timeout=10)
            assert proc.returncode == -signal.SIGINT
            assert stdout == "" and stderr == "facescope: interrupted.\n"
            with pytest.raises(ProcessLookupError):
                os.kill(int(pid), 0)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
    assert not destination.exists() and not list(source.parent.glob(".facescope-*"))
    assert source.read_bytes() == source_bytes
