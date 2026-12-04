"""One-step command-line conversion using the FaceScope library."""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import sys
import tempfile
from pathlib import Path

from facescope.errors import AnalysisError, FaceScopeError, InspectionError, VerificationError
from facescope.pipeline import plan_video
from facescope.renderer import replay_crop_plan


class _Arguments(argparse.Namespace):
    source: Path
    destination: str
    model: Path
    detect_pillarbox: bool
    static_headroom: bool
    processed_tag: str | None


class _ConversionError(Exception):
    """An expected CLI failure with a recovery step."""


def _help_formatter(prog: str) -> argparse.HelpFormatter:
    return argparse.RawDescriptionHelpFormatter(prog, width=78)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="facescope",
        usage="%(prog)s SOURCE DESTINATION --model PATH [OPTIONS]",
        allow_abbrev=False,
        formatter_class=_help_formatter,
        description="Convert local MKV, MP4 or AVI to verified 16:9 MKV without overwriting.",
        epilog=(
            "Requires FFmpeg and FFprobe on PATH and separately provisioned pinned\n"
            "YuNet weights. See the FaceScope setup guide for tools and model setup.\n"
            "\n"
            "Example:\n"
            "  facescope clip.mkv wide.mkv --model models/face_detection_yunet_2023mar.onnx\n"
            "\n"
            "Status: 0 success, 2 invalid invocation, 1 operation failed.\n"
            "Ctrl-C interrupts the command."
        ),
    )
    if sys.version_info >= (3, 14):
        parser.color = False
    parser.add_argument(
        "source", metavar="SOURCE", type=Path, help="local MKV or stream-copy-compatible MP4/AVI"
    )
    parser.add_argument(
        "destination",
        metavar="DESTINATION",
        help="new output MKV in an existing writable directory",
    )
    parser.add_argument(
        "--model", metavar="PATH", type=Path, required=True, help="local YuNet model"
    )
    parser.add_argument(
        "--detect-pillarbox", action="store_true", help="remove side bars if samples agree"
    )
    parser.add_argument(
        "--static-headroom",
        action="store_true",
        help="protect estimated headroom with a fixed crop",
    )
    parser.add_argument(
        "--processed-tag", metavar="KEY", help="write and verify the MKV tag KEY=1 (default: none)"
    )
    return parser


def _destination_path(requested: str) -> Path:
    destination = Path(requested)
    try:
        parent = destination.parent.resolve(strict=True)
        if not parent.is_dir():
            raise NotADirectoryError(str(parent))
    except (OSError, RuntimeError) as exc:
        raise _ConversionError(
            f"cannot use destination {requested!r}: {exc}. Choose an existing writable directory."
        ) from exc
    destination = parent / destination.name
    try:
        destination.lstat()  # An occupied name includes a dangling symlink.
    except FileNotFoundError:
        return destination
    except OSError as exc:
        raise _ConversionError(
            f"cannot check {requested!r}: {exc}. Check path permissions."
        ) from exc
    raise _ConversionError(f"destination {requested!r} already exists. Choose a new output path.")


def _plan_and_replay(args: _Arguments, staged: Path) -> None:
    print("facescope: planning crop...", file=sys.stderr, flush=True)
    try:
        planning = plan_video(
            args.source,
            model_path=args.model,
            detect_pillarbox=args.detect_pillarbox,
            static_headroom=args.static_headroom,
        )
    except InspectionError as exc:
        raise _ConversionError(
            f"cannot inspect source {str(args.source)!r}: {exc}. "
            "Check the file and use supported SDR video in a compatible MKV, MP4 or AVI."
        ) from exc
    except AnalysisError as exc:
        raise _ConversionError(
            f"cannot analyze source {str(args.source)!r}: {exc}. "
            f"Check the video and the pinned YuNet weights at {str(args.model)!r}."
        ) from exc
    except (FaceScopeError, OSError) as exc:
        raise _ConversionError(
            f"cannot plan source {str(args.source)!r}: {exc}. "
            f"Check the source and verify the model path {str(args.model)!r} is readable."
        ) from exc

    print("facescope: rendering and verifying...", file=sys.stderr, flush=True)
    try:
        replay_crop_plan(planning.plan, args.source, staged, processed_tag=args.processed_tag)
    except VerificationError as exc:
        raise _ConversionError(
            f"cannot verify output for {args.destination!r}: {exc}. "
            "Check the source and FFmpeg against the supported baseline before retrying."
        ) from exc
    except (FaceScopeError, OSError) as exc:
        raise _ConversionError(
            f"cannot render {args.destination!r}: {exc}. "
            "Check source and destination access and the required FFmpeg capabilities."
        ) from exc


def _convert(args: _Arguments) -> None:
    if not args.source.is_file() or not os.access(args.source, os.R_OK):
        raise _ConversionError(
            f"cannot read source {str(args.source)!r}. "
            "Choose a readable local MKV, MP4 or AVI file."
        )
    if not args.model.is_file() or not os.access(args.model, os.R_OK):
        raise _ConversionError(
            f"cannot read model {str(args.model)!r}. Provision the pinned YuNet weights "
            "and pass their path with --model."
        )
    destination = _destination_path(args.destination)
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise _ConversionError(
            f"missing {', '.join(missing)} on PATH. Install the supported FFmpeg."
        )

    try:
        with tempfile.TemporaryDirectory(prefix=".facescope-", dir=destination.parent) as temp:
            staged = Path(temp) / "verified.mkv"
            _plan_and_replay(args, staged)
            print("facescope: publishing output...", file=sys.stderr, flush=True)
            try:
                os.link(staged, destination)
            except FileExistsError as exc:
                raise _ConversionError(
                    f"destination {args.destination!r} already exists. Choose a new output path."
                ) from exc
            except OSError as exc:
                raise _ConversionError(
                    f"cannot publish {args.destination!r} without overwriting: {exc}. "
                    "Choose a writable destination on a local filesystem that supports hard links."
                ) from exc
    except OSError as exc:
        raise _ConversionError(
            f"cannot use staging for {args.destination!r}: {exc}. "
            "Check free space and destination directory permissions."
        ) from exc


def main(argv: list[str] | None = None) -> int:
    """Run the installed command with optional explicit arguments for testing."""
    args = sys.argv[1:] if argv is None else argv
    parser = _parser()
    try:
        if not args:
            parser.print_usage(sys.stderr)
            print(
                "facescope: provide a source, destination and model; see --help.", file=sys.stderr
            )
            return 2
        options = _Arguments()
        try:
            parser.parse_args(args, namespace=options)
        except SystemExit as exc:
            sys.stdout.flush()
            assert isinstance(exc.code, int)
            return exc.code
        try:
            _convert(options)
        except (_ConversionError, OSError) as exc:
            print(f"facescope: {exc}", file=sys.stderr)
            return 1
        print(options.destination, flush=True)
        return 0
    except KeyboardInterrupt:
        print("facescope: interrupted.", file=sys.stderr, flush=True)
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGINT)
        return 130
    except BrokenPipeError:
        # Avoid a second flush error as Python shuts down.
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
        return 1


if __name__ == "__main__":
    sys.exit(main())
