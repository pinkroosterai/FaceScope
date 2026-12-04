"""Synthetic clip generator: geometry, compositing and truth, on tiny procedural sprites."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from tools.synth.assets import AssetLibrary, Sprite, make_sprite
from tools.synth.compose import FigureTruth, render_frame
from tools.synth.render import acceptable_crop_tops, render_scene
from tools.synth.scene import Camera, Figure, Raster, Scene, Shot, Track, const, keys
from tools.synth.score import score_tops

# A 40x100 sprite: grey body, a 20x20 "face" at x 10..30, y 4..24; red hidden under alpha 0.
_FACE = (10.0, 4.0, 30.0, 24.0)


def _sprite() -> Sprite:
    bgra = np.zeros((100, 40, 4), dtype=np.uint8)
    bgra[:, :, 2] = 255  # hidden red: must never leak into the composite
    bgra[0:100, 4:36] = (128, 128, 128, 255)
    return make_sprite("p", bgra, _FACE, ((14.0, 12.0), (26.0, 12.0)))


def _library() -> AssetLibrary:
    return AssetLibrary({"p": _sprite()}, {"black": np.zeros((60, 80, 3), dtype=np.float32)})


def _frame(
    *figures: Figure, width: int = 80, height: int = 60
) -> tuple[NDArray[np.uint8], list[FigureTruth]]:
    shot = Shot(1.0, Camera("black"), figures, grain=0.0)
    return render_frame(shot, 0.0, _library(), width, height, seed=0, frame_seed=0)


def test_track_interpolates_and_holds() -> None:
    track = keys((0, 0.0), (2, 10.0), easing="linear")
    assert (track.at(-1), track.at(1), track.at(5)) == (0.0, 5.0, 10.0)
    assert keys((0, 0.0), (2, 10.0)).at(0.5) == pytest.approx(10 * (0.25**2 * (3 - 0.5)))
    assert Track(((0, 1.0), (1, 2.0)), "hold").at(0.99) == 1.0
    with pytest.raises(ValueError, match="increase"):
        Track(((1, 0.0), (1, 1.0)))


def test_figure_truth_follows_feet_anchor_and_scale() -> None:
    # Body spans y 0..100 in the sprite; height 0.5 of a 60 px canvas = 30 px, scale 0.3.
    _, (truth,) = _frame(Figure("p", x=const(0.5), y=const(0.9), height=const(0.5), shadow=False))
    feet_x, feet_y = 0.5 * 60, 0.9 * 60
    expected = (
        feet_x + (10 - 20) * 0.3,
        feet_y + (4 - 100) * 0.3,
        feet_x + (30 - 20) * 0.3,
        feet_y + (24 - 100) * 0.3,
    )
    assert truth.face_box == pytest.approx(expected)
    assert truth.face_visible == pytest.approx(1.0)
    assert truth.eyes[0][0] < truth.eyes[1][0]


def test_mirror_keeps_eyes_ordered_left_to_right() -> None:
    fig = Figure("p", x=const(0.5), y=const(0.9), height=const(0.5), mirror=True, shadow=False)
    _, (truth,) = _frame(fig)
    assert truth.eyes[0][0] < truth.eyes[1][0]


def test_premultiplied_compositing_has_no_hidden_colour_halo() -> None:
    fig = Figure(
        "p", x=const(0.6), y=const(0.95), height=const(0.83), rotation=const(7.0), shadow=False
    )
    frame, _ = _frame(fig)
    b, g, r = (frame[:, :, i].astype(int) for i in range(3))
    assert frame.max() > 100  # the grey body is there
    assert int(np.max(r - g)) <= 1 and int(np.max(r - b)) <= 1


def test_visibility_drops_off_frame_and_behind_a_front_figure() -> None:
    _, (half,) = _frame(Figure("p", x=const(0.0), y=const(0.9), height=const(0.5), shadow=False))
    assert half.face_visible == pytest.approx(0.5, abs=0.05)
    back = Figure("p", x=const(0.5), y=const(0.9), height=const(0.5), shadow=False, subject="back")
    front = Figure(
        "p", x=const(0.5), y=const(0.95), height=const(0.6), shadow=False, subject="front"
    )
    _, (behind, in_front) = _frame(back, front)
    assert behind.face_visible < 0.1
    assert in_front.face_visible == pytest.approx(1.0)


def _truth(head_top: float, chin: float, visible: float = 1.0) -> FigureTruth:
    return FigureTruth(
        "s",
        (0, head_top + 5, 10, chin),
        ((0, 0), (1, 0)),
        (0, head_top, 10, chin),
        (0, 0, 1, 1),
        visible,
    )


def test_acceptable_crop_range_feasible_infeasible_and_empty() -> None:
    assert acceptable_crop_tops([_truth(200, 300)], 1080, 810) == (0.0, 200.0)
    assert acceptable_crop_tops([_truth(50, 150), _truth(900, 1000)], 1080, 810) is None
    assert acceptable_crop_tops([_truth(50, 150), _truth(900, 1000, 0.2)], 1080, 810) == (0.0, 50.0)
    assert acceptable_crop_tops([], 1080, 810) is None


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")
def test_render_scene_writes_anamorphic_clip_and_truth(tmp_path: Path) -> None:
    raster = Raster(60, 48, Fraction(16, 15))
    scene = Scene(
        "t",
        "tiny",
        "test",
        (
            Shot(
                0.2, Camera("black"), (Figure("p", x=const(0.6), y=const(0.9), height=const(0.6)),)
            ),
            Shot(0.2, Camera("black"), ()),
        ),
        raster=raster,
        fps=10,
    )
    result = render_scene(scene, _library(), tmp_path)
    truth = json.loads(result.truth.read_text(encoding="utf-8"))
    assert result.frame_count == truth["frame_count"] == len(truth["frames"]) == 4
    assert [s["start_frame"] for s in truth["shots"]] == [0, 2]
    assert truth["raster"]["display_width"] == 64
    assert truth["target"]["crop_height"] == 36
    face = truth["frames"][0]["subjects"][0]["face_box"]
    assert face["stored"][0] == pytest.approx(face["display"][0] * 15 / 16, abs=0.01)
    assert (
        truth["frames"][3]["subjects"] == [] and truth["frames"][3]["acceptable_crop_top"] is None
    )
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=width,height,sample_aspect_ratio,nb_read_frames",
         "-of", "json", str(result.video)],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    stream = json.loads(probe.stdout)["streams"][0]
    assert (stream["width"], stream["height"]) == (60, 48)
    assert stream["sample_aspect_ratio"] == "16:15"
    assert int(stream["nb_read_frames"]) == 4
    assert cv2.imread(str(result.contact_sheet)) is not None


def test_brightness_scales_only_the_figure() -> None:
    bright, _ = _frame(Figure("p", x=const(0.5), y=const(0.9), height=const(0.5), shadow=False))
    dim, _ = _frame(
        Figure(
            "p", x=const(0.5), y=const(0.9), height=const(0.5), shadow=False, brightness=const(0.5)
        )
    )
    assert int(dim.max()) == pytest.approx(int(bright.max()) / 2, abs=2)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")
def test_dissolve_lists_both_shots_with_opacity_weighted_visibility(tmp_path: Path) -> None:
    fig = Figure("p", x=const(0.6), y=const(0.9), height=const(0.6), shadow=False, subject="a")
    fig_b = replace(fig, subject="b")
    scene = Scene(
        "d", "dissolve", "test",
        (
            Shot(0.4, Camera("black"), (fig,), grain=0.0),
            Shot(0.4, Camera("black"), (fig_b,), grain=0.0, dissolve_in=0.3),
        ),
        raster=Raster(80, 60), fps=10,
    )  # fmt: skip
    truth = json.loads(render_scene(scene, _library(), tmp_path).truth.read_text("utf-8"))
    assert truth["transitions"] == [
        {
            "type": "dissolve",
            "start_frame": 4,
            "end_frame_exclusive": 7,
            "from_shot": 0,
            "to_shot": 1,
        }
    ]
    first = truth["frames"][4]
    assert first["transition"] == "dissolve"
    vis = {s["id"]: s["face_visible"] for s in first["subjects"]}
    assert vis == pytest.approx({"a": 0.75, "b": 0.25}, abs=0.01)
    assert [s["id"] for s in truth["frames"][7]["subjects"]] == ["b"]


def test_score_tops_counts_range_hits_clipping_and_missed_cuts() -> None:
    def subject(top: float, bottom: float) -> dict[str, object]:
        box = {"display": [0.0, top, 10.0, bottom]}
        return {"face_visible": 1.0, "face_box": box, "head_box": box}

    truth: dict[str, object] = {
        "target": {"crop_height": 50},
        "raster": {"height": 100},
        "shots": [{"start_frame": 0}, {"start_frame": 2}],
        "transitions": [],
        "frames": [
            {"acceptable_crop_top": [10.0, 20.0], "subjects": [subject(20, 30)]},
            {"acceptable_crop_top": [10.0, 20.0], "subjects": [subject(20, 30)]},
            {"acceptable_crop_top": None, "subjects": []},
        ],
    }
    scored = score_tops(truth, [15, 25, 25], boundaries=[])
    assert scored["in_range"] == 1 and scored["frames_with_range"] == 2
    assert scored["subject_clipped"] == 1 and scored["head_cut"] == 1
    assert scored["head_retention"] == pytest.approx(0.75)
    assert scored["travel"] == 10 and scored["missed_cuts"] == 1
    assert score_tops(truth, [15, 15, 15], boundaries=[3])["missed_cuts"] == 0
