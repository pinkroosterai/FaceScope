"""Run FaceScope developer evaluation from the source checkout."""

from __future__ import annotations

import argparse

from tools.evaluate import audit, checks
from tools.synth import cli as synth


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.evaluate", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    synth.add_arguments(sub.add_parser("synth", help="render and benchmark synthetic scenes"))
    audit.add_arguments(sub.add_parser("audit", help="compare center and FaceScope by shot"))
    checks.add_benchmark_arguments(
        sub.add_parser("benchmark-long", help="measure opt-in long-video time and peak RSS")
    )
    checks.add_smoke_arguments(
        sub.add_parser("smoke-installed", help="check a separately installed artifact")
    )
    args = parser.parse_args(argv)
    runners = {
        "audit": audit.run_command,
        "benchmark-long": checks.run_benchmark,
        "smoke-installed": checks.run_smoke,
        "synth": synth.run_command,
    }
    return runners[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
