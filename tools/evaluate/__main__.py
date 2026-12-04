"""Run FaceScope developer evaluation from the source checkout."""

from __future__ import annotations

import argparse

from tools.synth import cli as synth


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.evaluate", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    synth.add_arguments(sub.add_parser("synth", help="render and benchmark synthetic scenes"))
    return synth.run_command(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
