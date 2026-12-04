"""Opt-in launchers for the existing standalone check runners."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def add_benchmark_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("source", type=Path, help="source with the declared frame count")
    parser.add_argument("model", type=Path, help="local pinned YuNet weights")
    parser.add_argument("output", type=Path, help="new output video under work/")
    parser.add_argument("policy", choices=["static", "auto"], help="crop policy")
    parser.add_argument("frame_count", type=int, help="expected positive source frame count")


def add_smoke_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="check", required=True)
    library = sub.add_parser("library", help="verify the installed FaceScope library")
    cli = sub.add_parser("cli", help="verify the installed facescope command")
    for child in (library, cli):
        child.add_argument(
            "--python", required=True, type=Path, help="installed environment's Python"
        )
        child.add_argument(
            "--cwd", required=True, type=Path, help="working directory for the smoke"
        )
        child.add_argument("--portrait", required=True, type=Path, help="local pinned portrait PNG")
        child.add_argument("--model", required=True, type=Path, help="local pinned YuNet weights")
    cli.add_argument(
        "--command",
        dest="executable",
        required=True,
        type=Path,
        help="installed facescope executable",
    )


def _launch(command: list[str], cwd: Path) -> int:
    status = subprocess.run(command, cwd=cwd, check=False).returncode
    return status if status >= 0 else 128 - status


def run_benchmark(args: argparse.Namespace) -> int:
    try:
        work = ROOT / "work"
        output = args.output.resolve()
        if work.is_symlink() or work not in output.parents or output.exists():
            raise ValueError("Output must be a new file under the checkout's work/")
        if not output.parent.is_dir():
            raise ValueError(f"Create the output directory first: {output.parent}")
        if args.frame_count < 1:
            raise ValueError("Specify a positive source frame count")
        return _launch(
            [
                sys.executable,
                str(ROOT / "tests/benchmark_long_video.py"),
                str(args.source.resolve()),
                str(args.model.resolve()),
                str(output),
                args.policy,
                str(args.frame_count),
            ],
            ROOT,
        )
    except (OSError, ValueError) as exc:
        print(f"Benchmark not started: {exc}", file=sys.stderr)
        return 1


def run_smoke(args: argparse.Namespace) -> int:
    try:
        # Do not resolve the interpreter symlink: venv selection depends on its path.
        python = args.python.absolute()
        script = "smoke_installed.py" if args.check == "library" else "smoke_cli_installed.py"
        command = [
            str(python),
            "-I",
            str(ROOT / "tests" / script),
            "--portrait",
            str(args.portrait),
            "--model",
            str(args.model),
        ]
        if args.check == "cli":
            command.extend(["--command", str(args.executable)])
        return _launch(command, args.cwd.resolve())
    except (OSError, ValueError) as exc:
        print(f"Smoke not started: {exc}", file=sys.stderr)
        return 1
