"""Private FFmpeg/ffprobe process lifetimes and pipe I/O."""

from __future__ import annotations

import os
import selectors
import subprocess
import tempfile
from collections.abc import Callable, Generator
from contextlib import contextmanager
from time import monotonic
from typing import IO, Literal

from facescope.errors import FaceScopeError

_CAPTURE_TIMEOUT = 24 * 60 * 60
_PIPE_TIMEOUT = 60.0
_POLL_INTERVAL = 0.1


def _wait_cooperatively[T](
    wait: Callable[[float], T], timeout: float, check: Callable[[], None] | None
) -> T:
    if check is None:
        return wait(timeout)
    deadline = monotonic() + timeout
    while True:
        check()
        remaining = max(0.0, deadline - monotonic())
        try:
            return wait(min(remaining, _POLL_INTERVAL))
        except subprocess.TimeoutExpired:
            if remaining <= _POLL_INTERVAL:
                raise


def _reap(proc: subprocess.Popen[bytes], *, graceful: bool) -> None:
    if proc.poll() is not None:
        return
    if graceful:
        proc.terminate()
        try:
            proc.wait(timeout=1.0)
            return
        except subprocess.TimeoutExpired:
            pass
    proc.kill()
    proc.wait()


def run_media(
    cmd: list[str],
    *,
    error: type[FaceScopeError],
    stage: str,
    cwd: str | None = None,
    timeout: float = _CAPTURE_TIMEOUT,
    check: Callable[[], None] | None = None,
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
                stdout, stderr = _wait_cooperatively(
                    lambda interval: proc.communicate(timeout=interval), timeout, check
                )
                return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
            finally:
                _reap(proc, graceful=check is not None)
    except subprocess.TimeoutExpired as exc:
        raise error(f"{stage} timed out after {timeout:g}s") from exc
    except OSError as exc:
        raise error(f"Could not start {stage}: {exc}") from exc


class MediaPipe:
    """One raw stream, with a deadline on waiting for the child to make progress."""

    def __init__(
        self,
        pipe: IO[bytes],
        selector: selectors.BaseSelector,
        *,
        timeout: float,
        check: Callable[[], None] | None = None,
    ) -> None:
        self._fd = pipe.fileno()
        self._selector = selector
        self._timeout = timeout
        self._check = check

    def _ready(self) -> None:
        deadline = monotonic() + self._timeout
        while True:
            delay = self._timeout
            if self._check is not None:
                self._check()
                delay = min(_POLL_INTERVAL, max(0.0, deadline - monotonic()))
            if self._selector.select(delay):
                return
            if self._check is None or monotonic() >= deadline:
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

    def lines(self, max_bytes: int) -> Generator[bytes]:
        """Yield LF-delimited records without buffering more than one bounded line."""
        pending = bytearray()
        while chunk := self.read(8192):
            parts = chunk.split(b"\n")
            for i, part in enumerate(parts):
                pending.extend(part)
                if len(pending) > max_bytes:
                    raise ValueError(f"line exceeds {max_bytes} bytes")
                if i < len(parts) - 1:
                    yield bytes(pending)
                    pending.clear()
        if pending:
            yield bytes(pending)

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
    check: Callable[[], None] | None = None,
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
                yield MediaPipe(pipe, selector, timeout=timeout, check=check)
            returncode = _wait_cooperatively(lambda interval: proc.wait(interval), timeout, check)
            if returncode != 0:
                raise error(f"{stage} failed ({returncode}): {_diagnostics(log)}")
        except (OSError, subprocess.TimeoutExpired) as exc:
            _reap(proc, graceful=False)
            detail = _diagnostics(log)
            raise error(f"{stage}: {exc}" + (f"; {detail}" if detail else "")) from exc
        finally:
            _reap(proc, graceful=check is not None)
