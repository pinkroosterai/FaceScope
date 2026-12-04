"""Run FaceScope developer evaluation from the source checkout."""

from __future__ import annotations

import argparse

from tools.evaluate import audit
from tools.synth import cli as synth


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.evaluate", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    synth.add_arguments(sub.add_parser("synth", help="render and benchmark synthetic scenes"))
    audit.add_arguments(sub.add_parser("audit", help="compare center and FaceScope by shot"))
    args = parser.parse_args(argv)
    if args.command == "audit":
        return audit.run_command(args)
    return synth.run_command(args)


if __name__ == "__main__":
    raise SystemExit(main())
