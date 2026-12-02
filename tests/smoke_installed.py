"""Opt-in artifact smoke. See docs/RELEASE_CHECKS.md for fixture setup."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

from facescope import (
    AnalysisError,
    CropReason,
    EncodingConfig,
    FaceScopeError,
    RenderError,
    dump_plan_json,
    load_plan_json,
    plan_video,
    preflight_replay_capabilities,
    replay_crop_plan,
)

_PORTRAIT_SHA256 = "88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5"


def _expect_failure(
    action: Callable[[], object], error: type[FaceScopeError], message: str
) -> None:
    try:
        action()
    except error as exc:
        if message in str(exc):
            return
        raise RuntimeError(f"Expected error containing {message!r}, got: {exc}") from exc
    raise RuntimeError(f"Expected {error.__name__}: {message}")


def _smoke(portrait: Path, weights: Path) -> None:
    if hashlib.sha256(portrait.read_bytes()).hexdigest() != _PORTRAIT_SHA256:
        raise ValueError(f"Wrong portrait SHA-256 for {portrait}; see docs/RELEASE_CHECKS.md")
    with patch.dict(os.environ, {"PATH": ""}):
        _expect_failure(preflight_replay_capabilities, RenderError, "ffmpeg")
    ffmpeg, _ = preflight_replay_capabilities()

    with tempfile.TemporaryDirectory(prefix="facescope-smoke-") as temp:
        directory = Path(temp)
        source = directory / "portrait.mkv"
        subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-loop",
                "1",
                "-framerate",
                "24",
                "-i",
                str(portrait),
                "-vf",
                "setsar=1,format=yuv420p",
                "-frames:v",
                "12",
                "-threads",
                "1",
                "-c:v",
                "ffv1",
                str(source),
            ],
            check=True,
            timeout=30,
        )
        model = directory / "yunet.onnx"
        _expect_failure(
            lambda: plan_video(source, model_path=model), AnalysisError, "Missing local"
        )
        model.write_bytes(b"not a model")
        _expect_failure(
            lambda: plan_video(source, model_path=model), AnalysisError, "SHA-256 mismatch"
        )
        shutil.copyfile(weights, model)
        plan = plan_video(source, model_path=model).plan
        model.unlink()

        if len(plan.shots) != 1 or plan.source_geometry.frame_count != 12:
            raise RuntimeError("Expected one stationary shot of 12 frames")
        shot = plan.shots[0]
        # The visible face is above the image center, with eyes and chin around y=100 to 180.
        # A centered 512x288 crop starts at y=112. Require real evidence near the face,
        # not exact detector coordinates, and require the crop to retain the visible region.
        face_frames = {
            box.frame_index
            for box in shot.protected_regions
            if 190 <= (box.left + box.right) / 2 <= 250 and 85 <= (box.top + box.bottom) / 2 <= 155
        }
        crop = shot.crop_at_frame(0)
        if (
            len(face_frames) < 10
            or shot.reason != CropReason.ALL_FACES_RETAINED
            or crop.top > 90
            or crop.bottom < 185
        ):
            raise RuntimeError("YuNet did not retain the upper face as expected on the portrait")
        saved = directory / "crop.json"
        saved.write_text(dump_plan_json(plan), encoding="utf-8")
        result = replay_crop_plan(
            load_plan_json(saved.read_text(encoding="utf-8")),
            source,
            directory / "widescreen.mkv",
            encoding=EncodingConfig(preset="ultrafast"),
        )
        if result.verification is None or not result.verification.passed:
            raise RuntimeError("Model-free replay did not pass default verification")
        print(f"PASS: {len(face_frames)}/12 face frames retained; saved-plan replay verified")


def main() -> int:
    """Verify an installed FaceScope artifact with separately provisioned assets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portrait", required=True, type=Path, help="pinned NASA portrait PNG")
    parser.add_argument("--model", required=True, type=Path, help="pinned local YuNet ONNX file")
    args = parser.parse_args()
    try:
        _smoke(args.portrait, args.model)
    except (FaceScopeError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Smoke failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
