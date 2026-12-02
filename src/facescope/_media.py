"""Private FFmpeg/ffprobe process lifetimes and pipe I/O."""

from __future__ import annotations

import os
import selectors
import subprocess
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from typing import IO, Literal

from facescope.errors import FaceScopeError

_CAPTURE_TIMEOUT = 24 * 60 * 60
_PIPE_TIMEOUT = 60.0


def run_media(
    cmd: list[str],
    *,
    error: type[FaceScopeError],
    stage: str,
    cwd: str | None = None,
    timeout: float = _CAPTURE_TIMEOUT,
) -> subprocess.CompletedProcess[bytes]:
    """Drain both capture pipes and identify launch errors and overdue commands."""
    try:
        with subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
        ) as proc:
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
                return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
            finally:
                # On Ctrl-C, explicitly reap the child before unwinding caller cleanup.
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
    except subprocess.TimeoutExpired as exc:
        raise error(f"{stage} timed out after {timeout:g}s") from exc
    except OSError as exc:
        raise error(f"Could not start {stage}: {exc}") from exc


class MediaPipe:
    """One raw stream, with a deadline on waiting for the child to make progress."""

    def __init__(
        self, pipe: IO[bytes], selector: selectors.BaseSelector, *, timeout: float
    ) -> None:
        self._fd = pipe.fileno()
        self._selector = selector
        self._timeout = timeout

    def _ready(self) -> None:
        if not self._selector.select(self._timeout):
            raise TimeoutError(f"no pipe progress for {self._timeout:g}s")

    def read(self, size: int) -> bytes:
        """Read exactly size bytes unless the child reaches EOF first."""
        data = bytearray()
        while len(data) < size:
            self._ready()
            try:
                chunk = os.read(self._fd, size - len(data))
            except BlockingIOError:
                continue
            if not chunk:
                break
            data.extend(chunk)
        return bytes(data)

    def write(self, data: bytes) -> None:
        """Send the entire frame, even when the pipe accepts only a partial write."""
        pending = memoryview(data)
        while pending:
            self._ready()
            try:
                pending = pending[os.write(self._fd, pending) :]
            except BlockingIOError:
                continue


def _diagnostics(log: IO[bytes]) -> str:
    end = log.seek(0, os.SEEK_END)
    log.seek(max(0, end - 8192))
    return log.read().decode("utf-8", errors="replace").strip()


@contextmanager
def media_pipe(
    cmd: list[str],
    *,
    mode: Literal["read", "write"],
    error: type[FaceScopeError],
    stage: str,
    timeout: float = _PIPE_TIMEOUT,
) -> Generator[MediaPipe]:
    """Drain stderr independently of raw I/O and always close and reap the child."""
    reading = mode == "read"
    with tempfile.TemporaryFile() as log:
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL if reading else subprocess.PIPE,
                stdout=subprocess.PIPE if reading else subprocess.DEVNULL,
                stderr=log,
            )
        except OSError as exc:
            raise error(f"Could not start {stage}: {exc}") from exc
        pipe = proc.stdout if reading else proc.stdin
        assert pipe is not None
        try:
            with pipe, selectors.DefaultSelector() as selector:
                os.set_blocking(pipe.fileno(), False)
                selector.register(pipe, selectors.EVENT_READ if reading else selectors.EVENT_WRITE)
                yield MediaPipe(pipe, selector, timeout=timeout)
            returncode = proc.wait(timeout=timeout)
            if returncode != 0:
                raise error(f"{stage} failed ({returncode}): {_diagnostics(log)}")
        except (OSError, subprocess.TimeoutExpired) as exc:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            detail = _diagnostics(log)
            raise error(f"{stage}: {exc}" + (f"; {detail}" if detail else "")) from exc
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
