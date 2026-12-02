"""Media pipe regression tests using real, short-lived subprocesses."""

from __future__ import annotations

import os
import sys

import pytest

from facescope._media import media_pipe
from facescope.errors import AnalysisError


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
