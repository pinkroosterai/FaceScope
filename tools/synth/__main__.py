"""Compatibility entry point; prefer `python -m tools.evaluate synth`."""

from __future__ import annotations

import argparse

from tools.synth.cli import add_arguments, run_command


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.synth", description=__doc__)
    add_arguments(parser)
    return run_command(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
