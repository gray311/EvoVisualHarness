"""FrameStream: 8-frame scenes of coloured shapes; the frames reach the harness one at a time (``on_frame``) and the
executor sees only the last one. Synthetic and generated on the fly: no download."""
from ..api import Task, load_task


def init_task() -> Task:
    return load_task("framestream")
