"""GlyphStream: FrameStream's six questions about same-colour, rotated letters on a noisy background - code can follow
the letters but not read them - with image memory capped at one frame's worth of pixels. Synthetic: no download."""
from ..api import Task, load_task


def init_task() -> Task:
    return load_task("glyphstream")
