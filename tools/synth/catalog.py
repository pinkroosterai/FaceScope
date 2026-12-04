"""The `synth_v1` scene catalogue.

Screen units: canvas height = 1, width = 4/3. A full-width 16:9 crop keeps 0.75 of the
height, so the scenes are built around vertical framing problems.
"""

from __future__ import annotations

from dataclasses import replace

from tools.synth.scene import (
    PAL_ANAMORPHIC,
    Camera,
    Figure,
    Occluder,
    Scene,
    Shot,
    Track,
    const,
    keys,
)

# Eye line as a fraction of figure height from the top (both sprites, see assets/index.md).
EYE_FRACTION = 0.083
_BOB = 0.012


def feet_for_eye(eye_y: float, height: float) -> float:
    """Feet y that puts the eye line at `eye_y` for a figure of `height` (same units)."""
    return eye_y + height * (1.0 - EYE_FRACTION)


def _zoo() -> Camera:
    """Paved plaza in front of the zoo queue (queue faces near 0.4 of the canvas)."""
    return Camera("zoo", center_y=const(0.6), view_height=const(0.85))


def _zoo_low() -> Camera:
    """Camera aimed low at the plaza: the queue stands along the top of the frame."""
    return Camera("zoo", center_y=const(0.75), view_height=const(0.5))


def _street(center_x: Track | None = None) -> Camera:
    """Crossing with the waiting crowd (tiny faces) at about 0.7 of the canvas."""
    return Camera(
        "street",
        center_x=center_x or const(0.42),
        center_y=const(0.55),
        view_height=const(0.75),
    )


def _still(sprite: str, x: float, eye_y: float, height: float, *, mirror: bool = False) -> Figure:
    return Figure(
        sprite,
        x=const(x),
        y=const(feet_for_eye(eye_y, height)),
        height=const(height),
        mirror=mirror,
        subject=sprite,
    )


def _s01() -> Scene:
    return Scene(
        "01-office-single-still",
        "Office, one person centred, still",
        "Control: a single static subject on a clean background.",
        (Shot(8.0, Camera("office"), (_still("woman", 2 / 3, 0.42, 1.6),)),),
    )


def _s02() -> Scene:
    return Scene(
        "02-office-high-face",
        "Office, face very high in frame",
        "Headroom: only crops pinned near the top keep the head whole.",
        (
            Shot(
                8.0,
                Camera("office"),
                (
                    Figure(
                        "man",
                        x=const(0.62),
                        y=const(feet_for_eye(0.15, 1.8)),
                        height=const(1.8),
                        rotation=keys((0, -1.0), (4, 1.0), (8, -1.0)),
                        subject="man",
                    ),
                ),
            ),
        ),
    )


def _s03() -> Scene:
    return Scene(
        "03-office-extreme-closeup",
        "Office, extreme close-up with the head cut off by the source frame",
        "Source-clipped face: the head top is already outside the 4:3 frame.",
        (
            Shot(
                8.0,
                Camera("office", blur=0.012),
                (
                    Figure(
                        "woman",
                        x=const(0.68),
                        y=keys((0, feet_for_eye(0.24, 4.0)), (8, feet_for_eye(0.22, 4.8))),
                        height=keys((0, 4.0), (8, 4.8)),
                        subject="woman",
                    ),
                ),
            ),
        ),
    )


def _s04_shot() -> Shot:
    return Shot(
        8.0,
        _zoo_low(),
        (
            _still("man", 0.95, 0.055, 0.3, mirror=True),
            Figure(
                "woman",
                x=const(0.45),
                y=const(feet_for_eye(0.84, 1.5)),
                height=const(1.5),
                rotation=keys((0, -1.5), (4, 1.5), (8, -1.5)),
                subject="woman",
            ),
        ),
    )


def _s04() -> Scene:
    return Scene(
        "04-zoo-two-heights",
        "Man in the zoo queue at the top of the frame, woman's face low in the foreground",
        "Infeasible: no 16:9 crop keeps both heads; the planner must choose.",
        (_s04_shot(),),
    )


def _s05() -> Scene:
    h = 1.5
    return Scene(
        "05-office-stand-up",
        "Person rises from behind a desk",
        "Smooth vertical move of the face within one shot.",
        (
            Shot(
                8.0,
                Camera("office"),
                (
                    Figure(
                        "man",
                        x=const(0.7),
                        y=keys(
                            (0, feet_for_eye(0.56, h)),
                            (3, feet_for_eye(0.56, h)),
                            (4.2, feet_for_eye(0.2, h)),
                        ),
                        height=const(h),
                        shadow=False,
                        subject="man",
                    ),
                ),
                occluders=(Occluder(0.0, 0.8, 4 / 3, 1.0, (0.86, 0.86, 0.84), 0.002),),
            ),
        ),
    )


def _s06() -> Scene:
    return Scene(
        "06-zoo-walk-away",
        "Walking diagonally up the frame and away from the camera",
        "Steady upward travel of the face with a step bob while the figure shrinks.",
        (
            Shot(
                8.0,
                _zoo(),
                (
                    Figure(
                        "woman",
                        x=keys((0, 0.35), (8, 0.95), easing="linear"),
                        y=keys((0, 1.12), (8, 0.68), easing="linear"),
                        height=keys((0, 0.95), (8, 0.6), easing="linear"),
                        bob_amplitude=_BOB,
                        bob_rate=1.8,
                        subject="woman",
                    ),
                ),
            ),
        ),
    )


def _s07_shot() -> Shot:
    return Shot(
        8.0,
        _street(),
        (
            Figure(
                "man",
                x=keys((0, 0.55), (7.5, 0.7), easing="linear"),
                y=keys((0, 0.92), (7.5, feet_for_eye(0.3, 2.2))),
                height=keys((0, 0.3), (7.5, 2.2)),
                bob_amplitude=_BOB,
                bob_rate=1.8,
                subject="man",
            ),
        ),
    )


def _s07() -> Scene:
    return Scene(
        "07-street-walk-to-camera",
        "Walking towards the camera from far to close-up",
        "Scale change with a face that rises in frame as it grows.",
        (_s07_shot(),),
    )


def _s08() -> Scene:
    return Scene(
        "08-restaurant-tilt-down",
        "Camera tilts down from the ceiling to two diners standing",
        "Camera-driven vertical motion: subjects are fixed in the world.",
        (
            Shot(
                8.0,
                Camera(
                    "restaurant",
                    center_y=keys((0, 0.3), (1, 0.3), (6.5, 0.62)),
                    view_height=const(0.55),
                ),
                (
                    Figure(
                        "woman",
                        x=const(0.5),
                        y=const(0.97),
                        height=const(0.5),
                        attach="world",
                        subject="woman",
                    ),
                    Figure(
                        "man",
                        x=const(0.82),
                        y=const(0.99),
                        height=const(0.52),
                        attach="world",
                        mirror=True,
                        subject="man",
                    ),
                ),
            ),
        ),
    )


def _s09() -> Scene:
    def cu(sprite: str, bg: str, eye: float, height: float, *, mirror: bool = False) -> Shot:
        return Shot(
            2.0,
            Camera(bg, blur=0.012),
            (_still(sprite, 0.62 if mirror else 0.72, eye, height, mirror=mirror),),
        )

    return Scene(
        "09-cuts-shot-reverse-shot",
        "Alternating close-ups with cuts and background swaps",
        "Cut detection and a fresh crop decision after every cut.",
        (
            cu("man", "restaurant", 0.33, 3.2),
            cu("woman", "party", 0.47, 3.0, mirror=True),
            cu("man", "restaurant", 0.28, 3.4),
            cu("woman", "office", 0.25, 1.6, mirror=True),
        ),
    )


def _s10() -> Scene:
    return Scene(
        "10-party-background-faces",
        "Subject low in the frame below a row of laughing party guests",
        "Background faces of similar size sit above the composited subject.",
        (
            Shot(
                8.0,
                Camera("party"),
                (
                    Figure(
                        "woman",
                        x=const(0.8),
                        y=const(feet_for_eye(0.72, 1.3)),
                        height=const(1.3),
                        rotation=keys((0, 1.0), (4, -1.0), (8, 1.0)),
                        subject="woman",
                    ),
                ),
            ),
        ),
    )


def _s11() -> Scene:
    return Scene(
        "11-restaurant-crowd-two",
        "Two people among many diners, one walking across",
        "Many mid-size background faces around two moving subjects.",
        (
            Shot(
                8.0,
                Camera("restaurant", center_y=const(0.55), view_height=const(0.8)),
                (
                    _still("man", 0.38, 0.35, 1.2),
                    Figure(
                        "woman",
                        x=keys((0, 1.2), (8, 0.8), easing="linear"),
                        y=const(feet_for_eye(0.5, 1.0)),
                        height=const(1.0),
                        mirror=True,
                        bob_amplitude=_BOB,
                        bob_rate=1.8,
                        subject="woman",
                    ),
                ),
            ),
        ),
    )


def _s12() -> Scene:
    return Scene(
        "12-street-tiny-faces",
        "Medium shot on a busy crossing with a slow pan",
        "Tiny distant faces must not steer the crop.",
        (
            Shot(
                8.0,
                _street(keys((0, 0.38), (8, 0.44))),
                (_still("woman", 0.62, 0.4, 1.4),),
            ),
        ),
    )


def _s13() -> Scene:
    h = 1.5
    return Scene(
        "13-office-exit-reenter",
        "Person walks out of frame and comes back from the other side",
        "No visible subject for a while: fallback and recovery.",
        (
            Shot(
                8.0,
                Camera("office"),
                (
                    Figure(
                        "man",
                        x=keys(
                            (0, 0.67),
                            (1, 0.67),
                            (3.5, 1.9),
                            (4.0, 1.9),
                            (4.04, -0.6),
                            (5.0, -0.6),
                            (7.5, 0.6),
                            easing="linear",
                        ),
                        y=const(feet_for_eye(0.33, h)),
                        height=const(h),
                        bob_amplitude=_BOB,
                        bob_rate=1.8,
                        subject="man",
                    ),
                ),
            ),
        ),
    )


def _s14() -> Scene:
    def member(
        sprite: str, x0: float, x1: float, feet: float, h: float, *, mirror: bool, sid: str
    ) -> Figure:
        return Figure(
            sprite,
            x=keys((0, x0), (8, x1)),
            y=const(feet),
            height=const(h),
            mirror=mirror,
            subject=sid,
        )

    return Scene(
        "14-zoo-group-of-four",
        "Four people (mirrored copies) at staggered depths",
        "Multiple subjects whose faces span most of the frame height.",
        (
            Shot(
                8.0,
                _zoo(),
                (
                    member("woman", 0.95, 1.0, 0.64, 0.3, mirror=True, sid="woman-back"),
                    member("man", 0.55, 0.6, 0.78, 0.5, mirror=True, sid="man-mid"),
                    member("woman", 0.25, 0.3, 0.95, 0.7, mirror=False, sid="woman-mid"),
                    member("man", 1.12, 1.05, 1.12, 0.85, mirror=False, sid="man-front"),
                ),
            ),
        ),
    )


def _anamorphic(scene: Scene, new_id: str, title: str) -> Scene:
    return replace(
        scene,
        id=new_id,
        title=title,
        challenge=scene.challenge + " Stored as 720x576 with SAR 16:15 (non-square pixels).",
        raster=PAL_ANAMORPHIC,
    )


# --- Hard scenes: chosen to expose known FaceScope weaknesses (baseline targets). ---


def _h1() -> Scene:
    h = 3.0
    return Scene(
        "h1-office-big-hair",
        "Close-up with the face high and a lot of hair above the face box",
        "Only the face box is protected: the most central feasible crop cuts the hair.",
        (
            Shot(
                8.0,
                Camera("office", blur=0.006),
                (
                    Figure(
                        "woman",
                        x=const(0.67),
                        y=const(feet_for_eye(0.30, h)),
                        height=const(h),
                        rotation=keys((0, -1.0), (4, 1.0), (8, -1.0)),
                        subject="woman",
                    ),
                ),
            ),
        ),
    )


def _h2() -> Scene:
    h = 1.4
    return Scene(
        "h2-canteen-crowd-outvotes",
        "Diners' faces along the top, the subject's face near the bottom",
        "Infeasible: persistent background faces outweigh the single subject.",
        (
            Shot(
                8.0,
                Camera("restaurant", center_y=const(0.63), view_height=const(0.5)),
                (
                    Figure(
                        "woman",
                        x=const(0.85),
                        y=const(feet_for_eye(0.86, h)),
                        height=const(h),
                        rotation=keys((0, 1.0), (4, -1.0), (8, 1.0)),
                        subject="woman",
                    ),
                ),
            ),
        ),
    )


def _h3() -> Scene:
    h = 1.8
    sit, stand = feet_for_eye(0.75, h), feet_for_eye(0.15, h)
    return Scene(
        "h3-office-fast-stand",
        "Rises fast from behind a desk, stands, then sits down again",
        "Face moves ~0.6 of the frame in 0.4 s, far beyond the AUTO speed limit.",
        (
            Shot(
                8.0,
                Camera("office"),
                (
                    Figure(
                        "man",
                        x=const(0.7),
                        y=keys((0, sit), (2.0, sit), (2.4, stand), (5.4, stand), (5.8, sit)),
                        height=const(h),
                        shadow=False,
                        subject="man",
                    ),
                ),
                occluders=(Occluder(0.0, 0.9, 4 / 3, 1.0, (0.86, 0.86, 0.84), 0.002),),
            ),
        ),
    )


def _h4() -> Scene:
    return Scene(
        "h4-dissolve-high-to-low",
        "Cross-fade from a high close-up to a low close-up",
        "A 0.5 s dissolve the cut detector may miss, merging two incompatible framings.",
        (
            Shot(
                4.0,
                Camera("party", blur=0.012),
                (_still("woman", 0.7, 0.25, 3.0),),
            ),
            Shot(
                4.0,
                Camera("street", blur=0.012),
                (_still("man", 0.62, 0.72, 2.6),),
                dissolve_in=0.5,
            ),
        ),
    )


def _h5() -> Scene:
    return Scene(
        "h5-party-dim-tilted",
        "Dimly lit subject leaning in sideways for three seconds below the guests",
        "Detector blind spot (60 deg roll, 35% brightness, brief) plus persistent distractors.",
        (
            Shot(
                8.0,
                Camera("party"),
                (
                    Figure(
                        "woman",
                        x=keys(
                            (0, 3.2),
                            (2.48, 3.2),
                            (2.52, 1.6),
                            (5.48, 1.6),
                            (5.52, 3.2),
                            easing="linear",
                        ),
                        y=const(1.52),
                        height=const(1.4),
                        rotation=const(-60.0),
                        brightness=const(0.35),
                        shadow=False,
                        subject="woman",
                    ),
                ),
            ),
        ),
    )


def hard_scenes() -> tuple[Scene, ...]:
    return (_h1(), _h2(), _h3(), _h4(), _h5())


def catalog() -> tuple[Scene, ...]:
    base = (_s01(), _s02(), _s03(), _s04(), _s05(), _s06(), _s07(), _s08(), _s09(), _s10(),
            _s11(), _s12(), _s13(), _s14())  # fmt: skip
    return (
        *base,
        _anamorphic(base[3], "15-zoo-two-heights-anamorphic", "Scene 04 with non-square pixels"),
        _anamorphic(
            base[6], "16-street-walk-to-camera-anamorphic", "Scene 07 with non-square pixels"
        ),
        *hard_scenes(),
    )
