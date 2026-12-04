"""Code-generated evaluation clips with exact per-frame ground truth.

Composites cut-out people over background images, animates them with keyframed 2D
transforms, encodes 4:3 source clips with ffmpeg, and writes a `truth.json` that
records where every composited face is on every frame.
"""
