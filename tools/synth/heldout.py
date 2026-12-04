"""The `heldout_v1` scene catalogue: unseen variants of the calibration challenges.

One scene per challenge group (still, high face, stand-up, walking, two heights, crowd, cuts
and dissolve, anamorphic), each pairing sprites, backgrounds, positions and timing in ways
`synth_v1` does not. Run these only after a change's settings are frozen (see the held-out
rule in `tools.synth.bench`). Screen units as in `tools.synth.catalog`.
"""

from __future__ import annotations

from dataclasses import replace

from tools.synth.catalog import feet_for_eye
from tools.synth.scene import PAL_ANAMORPHIC, Camera, Figure, Occluder, Scene, Shot, const, keys

_BOB = 0.012


def _x1() -> Scene:
    return Scene(
        "x1-zoo-single-still",
        "Zoo plaza, one man left of centre, swaying slightly",
        "Control: a single near-static subject over a background with small distant faces.",
        (
            Shot(
                7.0,
                Camera("zoo", center_y=const(0.62), view_height=const(0.8)),
                (
                    Figure(
                        "man",
                        x=const(0.48),
                        y=const(feet_for_eye(0.4, 1.5)),
                        height=const(1.5),
                        rotation=keys((0, 0.8), (3.5, -0.8), (7, 0.8)),
                        subject="man",
                    ),
                ),
            ),
        ),
        seed=101,
    )


def _x2() -> Scene:
    return Scene(
        "x2-restaurant-high-face",
        "Canteen, woman's face near the top edge",
        "Headroom: only crops pinned near the top keep the head whole.",
        (
            Shot(
                7.0,
                Camera("restaurant", center_y=const(0.5), view_height=const(0.7), blur=0.008),
                (
                    Figure(
                        "woman",
                        x=const(0.55),
                        y=const(feet_for_eye(0.13, 2.1)),
                        height=const(2.1),
                        mirror=True,
                        subject="woman",
                    ),
                ),
            ),
        ),
        seed=102,
    )


def _x3() -> Scene:
    h = 1.6
    return Scene(
        "x3-street-slow-rise",
        "Woman rises slowly from behind a barrier at a crossing",
        "Slow vertical move of the face within one shot, later than in the calibration set.",
        (
            Shot(
                8.0,
                Camera("street", center_y=const(0.5), view_height=const(0.7), blur=0.006),
                (
                    Figure(
                        "woman",
                        x=const(0.45),
                        y=keys(
                            (0, feet_for_eye(0.62, h)),
                            (3.5, feet_for_eye(0.62, h)),
                            (5.5, feet_for_eye(0.22, h)),
                        ),
                        height=const(h),
                        shadow=False,
                        subject="woman",
                    ),
                ),
                occluders=(Occluder(0.0, 0.84, 4 / 3, 1.0, (0.25, 0.27, 0.3), 0.002),),
            ),
        ),
        seed=103,
    )


def _x4() -> Scene:
    return Scene(
        "x4-office-walk-closer",
        "Woman walks from the back of the office towards the camera",
        "Scale change with a face that rises in frame as it grows, over six seconds.",
        (
            Shot(
                7.0,
                Camera("office"),
                (
                    Figure(
                        "woman",
                        x=keys((0, 0.9), (6.0, 0.6), easing="linear"),
                        y=keys((0, 0.72), (6.0, feet_for_eye(0.28, 1.9))),
                        height=keys((0, 0.45), (6.0, 1.9)),
                        bob_amplitude=_BOB,
                        bob_rate=2.0,
                        subject="woman",
                    ),
                ),
            ),
        ),
        seed=104,
    )


def _x5_shot() -> Shot:
    return Shot(
        7.0,
        Camera("street", center_y=const(0.62), view_height=const(0.6)),
        (
            Figure(
                "woman",
                x=const(0.3),
                y=const(feet_for_eye(0.08, 0.45)),
                height=const(0.45),
                subject="woman",
            ),
            Figure(
                "man",
                x=const(0.95),
                y=const(feet_for_eye(0.8, 1.6)),
                height=const(1.6),
                mirror=True,
                rotation=keys((0, 1.0), (3.5, -1.0), (7, 1.0)),
                subject="man",
            ),
        ),
    )


def _x5() -> Scene:
    return Scene(
        "x5-street-two-heights",
        "Woman's face at the top, man's face low in the foreground",
        "Infeasible: no 16:9 crop keeps both heads; the planner must choose.",
        (_x5_shot(),),
        seed=105,
    )


def _x6() -> Scene:
    return Scene(
        "x6-party-crowd-two",
        "Two people among party guests, the woman crossing behind the man",
        "Many mid-size background faces around two subjects, one moving.",
        (
            Shot(
                8.0,
                Camera("party", center_y=const(0.55), view_height=const(0.85)),
                (
                    Figure(
                        "woman",
                        x=keys((0, -0.2), (8, 0.7), easing="linear"),
                        y=const(feet_for_eye(0.42, 0.9)),
                        height=const(0.9),
                        bob_amplitude=_BOB,
                        bob_rate=1.6,
                        subject="woman",
                    ),
                    Figure(
                        "man",
                        x=const(1.0),
                        y=const(feet_for_eye(0.55, 1.3)),
                        height=const(1.3),
                        mirror=True,
                        subject="man",
                    ),
                ),
            ),
        ),
        seed=106,
    )


def _x7() -> Scene:
    def cu(sprite: str, x: float, eye: float, height: float, mirror: bool) -> Figure:
        return Figure(
            sprite,
            x=const(x),
            y=const(feet_for_eye(eye, height)),
            height=const(height),
            mirror=mirror,
            subject=sprite,
        )

    return Scene(
        "x7-cuts-and-dissolve",
        "Three close-ups joined by two cuts, then a dissolve to a wide shot",
        "Cut and dissolve detection with a fresh crop decision after each transition.",
        (
            Shot(2.0, Camera("zoo", blur=0.012), (cu("woman", 0.6, 0.3, 3.0, False),)),
            Shot(2.0, Camera("office", blur=0.012), (cu("man", 0.7, 0.55, 3.2, True),)),
            Shot(2.0, Camera("party", blur=0.012), (cu("woman", 0.66, 0.26, 3.4, True),)),
            Shot(
                3.0,
                Camera("restaurant", center_y=const(0.55), view_height=const(0.8)),
                (cu("man", 0.5, 0.45, 1.3, False),),
                dissolve_in=0.6,
            ),
        ),
        seed=107,
    )


def _x8() -> Scene:
    return replace(
        _x3(),
        id="x8-street-slow-rise-anamorphic",
        title="Scene x3 with non-square pixels",
        challenge=_x3().challenge + " Stored as 720x576 with SAR 16:15 (non-square pixels).",
        raster=PAL_ANAMORPHIC,
        seed=108,
    )


def heldout_catalog() -> tuple[Scene, ...]:
    return (_x1(), _x2(), _x3(), _x4(), _x5(), _x6(), _x7(), _x8())
