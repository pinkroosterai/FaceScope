from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_checkout_help_without_media_tools_or_weights(tmp_path: Path) -> None:
    env = {**os.environ, "PATH": "", "PYTHONPATH": str(ROOT)}
    help_result = subprocess.run(
        [sys.executable, "-m", "tools.evaluate", "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "synth" in help_result.stdout
    assert help_result.stderr == ""


@pytest.mark.parametrize("scene_set", ["calibration", "heldout"])
def test_synth_list_matches_compatibility_command(tmp_path: Path, scene_set: str) -> None:
    env = {**os.environ, "PATH": "", "PYTHONPATH": str(ROOT)}
    outputs = [
        subprocess.run(
            [sys.executable, "-m", *command, "list", "--set", scene_set],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        for command in (["tools.evaluate", "synth"], ["tools.synth"])
    ]
    assert outputs[0].stdout == outputs[1].stdout
    assert outputs[0].stdout.strip()
    assert not any(result.stderr for result in outputs)
