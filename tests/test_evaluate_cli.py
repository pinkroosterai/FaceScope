from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools.evaluate import checks
from tools.evaluate.__main__ import main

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


@pytest.mark.parametrize("kind", ["library", "cli"])
def test_installed_smoke_uses_explicit_python_and_working_directory(
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout = tmp_path / "checkout"
    scripts = checkout / "tests"
    scripts.mkdir(parents=True)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    python = tmp_path / "caller-python"
    python.symlink_to(sys.executable)
    name = "smoke_installed.py" if kind == "library" else "smoke_cli_installed.py"
    (scripts / name).write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "assert sys.flags.isolated\n"
        "Path('invocation.json').write_text(json.dumps([sys.executable, *sys.argv[1:]]))\n"
        "sys.exit(23)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(checks, "ROOT", checkout)
    media = ["--portrait", "portrait.png", "--model", "pinned.onnx"]
    command = ["--command", "venv/bin/facescope"] if kind == "cli" else []
    assert (
        main(
            [
                "smoke-installed",
                kind,
                "--python",
                str(python),
                "--cwd",
                str(workspace),
                *media,
                *command,
            ]
        )
        == 23
    )
    assert json.loads((workspace / "invocation.json").read_text()) == [
        str(python),
        *media,
        *command,
    ]


def test_long_benchmark_dispatch_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    scripts = tmp_path / "tests"
    scripts.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    (scripts / "benchmark_long_video.py").write_text(
        "import json, sys\nprint(json.dumps(sys.argv[1:]))\nsys.exit(29)\n", encoding="utf-8"
    )
    monkeypatch.setattr(checks, "ROOT", tmp_path)
    source, model, output = (
        str(tmp_path / name) for name in ("sample.mkv", "model", "work/out.mkv")
    )
    assert main(["benchmark-long", source, model, output, "auto", "0"]) == 1
    assert not capfd.readouterr().out
    args = [source, model, output, "auto", "123"]
    assert main(["benchmark-long", *args]) == 29
    assert json.loads(capfd.readouterr().out) == args


def test_opt_in_launchers_never_run_for_synth_or_help(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*_args: object) -> int:
        pytest.fail("Opt-in check started implicitly")

    monkeypatch.setattr(checks, "_launch", unexpected)
    assert main(["synth", "list"]) == 0
    for command in ("benchmark-long", "smoke-installed"):
        with pytest.raises(SystemExit) as exc:
            main([command, "--help"])
        assert exc.value.code == 0
