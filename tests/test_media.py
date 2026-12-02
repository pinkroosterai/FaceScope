"""Media pipe regression tests using real, short-lived subprocesses."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from time import monotonic

import pytest

from facescope._media import media_pipe, run_media
from facescope.errors import AnalysisError, CancelledError
from facescope.progress import ExecutionControl, ProgressEvent, ProgressStage


@pytest.mark.parametrize("interrupt", [False, True])
def test_raw_child_reaped_after_stall_or_interruption(*, interrupt: bool) -> None:
    expected = KeyboardInterrupt if interrupt else AnalysisError
    child = (
        "import os, sys, time; "
        "sys.stderr.write('x' * 262144 + 'child diagnostic\\n'); sys.stderr.flush(); "
        "sys.stdout.write(f'{os.getpid():012d}'); sys.stdout.flush(); time.sleep(20)"
    )
    pid = None
    with pytest.raises(expected, match=None if interrupt else "no pipe progress.*child diagnostic"):
        with media_pipe(
            [sys.executable, "-c", child],
            mode="read",
            error=AnalysisError,
            stage="fixture decode",
            timeout=1.0,
        ) as pipe:
            pid = int(pipe.read(12))
            if interrupt:
                raise KeyboardInterrupt
            pipe.read(1)
    assert pid is not None
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.parametrize("mode", ["capture", "pipe", "eof"])
def test_cancellation_reaps_stalled_child_ignoring_terminate(tmp_path: Path, mode: str) -> None:
    stamp = tmp_path / "pid"
    child = (
        "import os, signal, sys, time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "Path(sys.argv[1]).write_text(str(os.getpid())); "
        "os.close(1) if sys.argv[2] == 'eof' else None; time.sleep(20)"
    )
    cmd = [sys.executable, "-c", child, str(stamp), mode]
    requested: float | None = None

    def check() -> None:
        nonlocal requested
        if stamp.is_file() and stamp.stat().st_size:
            if requested is None:
                requested = monotonic()
            elif monotonic() - requested > 0.1:
                raise CancelledError("fixture cancel")

    with pytest.raises(CancelledError, match="fixture cancel"):
        if mode == "capture":
            run_media(cmd, error=AnalysisError, stage="fixture", check=check)
        else:
            with media_pipe(
                cmd, mode="read", error=AnalysisError, stage="fixture", check=check
            ) as pipe:
                assert not pipe.read(1)
    assert requested is not None and monotonic() - requested < 3.0
    with pytest.raises(ProcessLookupError):
        os.kill(int(stamp.read_text()), 0)


def test_progress_has_per_stage_throttle_and_immediate_transitions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter((0.0, 0.1, 0.5, 0.51, 0.52, 1.01))
    monkeypatch.setattr("facescope.progress.monotonic", lambda: next(clock))
    events: list[ProgressEvent] = []
    control = ExecutionControl(events.append, None)
    submitted = [
        ProgressEvent(ProgressStage.PLANNING, 0, 100),
        ProgressEvent(ProgressStage.PLANNING, 1, 100),
        ProgressEvent(ProgressStage.PLANNING, 50, 100),
        ProgressEvent(ProgressStage.VERIFYING, 0, 100),
        ProgressEvent(ProgressStage.VERIFYING, 1, 100),
        ProgressEvent(ProgressStage.VERIFYING, 50, 100),
    ]
    for event in submitted:
        control.report(event)
    assert events == [submitted[index] for index in (0, 2, 3, 5)]
