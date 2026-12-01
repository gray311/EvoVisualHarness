"""FrameStream: questions about a sequence of frames that the HARNESS receives one at a time and the model does not.

Why it exists: on one-image questions there is no earlier frame to keep, so memory and context-management parts
have little to do. Here they are the whole game. Frames 1..T-1 are streamed to the harness's `on_frame` hooks with
no model call; the model is called after the last frame and, by default, sees only that last frame and the
question. What a harness keeps from the stream - frames, crops, montages, measured positions - and how it brings
it back (a recall tool, a context hook, a note) decides whether the question can be answered. Image memory is
capped (MEMORY_IMAGES frames), so keeping everything is not an option.

A scene: 3-4 coloured shapes (red circle, blue square, green triangle, yellow star) moving at constant velocity and
bouncing off the walls of a 320x240 grey canvas, 8 frames; in some scenes one shape leaves through an edge and does
not come back. Frames carry their index ("t=3") in a corner. Six question types, each needing earlier frames:

  position_at     which quadrant was the {shape} in, in frame k (k < T)
  first_top       which shape was closest to the top edge in frame 1
  extreme_frame   in which frame was the {shape} closest to the left edge
  count_frames    in how many frames was the {shape} in the top half
  net_motion      between frame 1 and frame T, did the {shape} move left or right overall
  disappeared     one shape left the picture before the last frame: what colour was it

Scenes whose answer would be ambiguous (a shape within a few pixels of a boundary, a tie) are re-drawn from the next
random state, so every answer is exact. Scoring is exact match after normalisation; no judge model.
"""
from __future__ import annotations

import io
import random
import re
from dataclasses import dataclass
from functools import lru_cache

from PIL import Image, ImageDraw

W, H, T = 320, 240, 8
R = 13                                  # shape radius
MEMORY_IMAGES = 3                       # a harness may keep at most this many images in visual memory
PASS_STRIDE = 10000
SHAPES = [("red", "circle", (220, 40, 40)), ("blue", "square", (40, 80, 220)),
          ("green", "triangle", (30, 160, 60)), ("yellow", "star", (230, 190, 20))]
TYPES = ["position_at", "first_top", "extreme_frame", "count_frames", "net_motion", "disappeared"]
SPLITS = {"fs_feedback": range(0, 36), "fs_gate": range(1000, 1120), "fs_test": range(2000, 2240)}


# Facts only: what the harness and the executor receive, and the limits - never a way of solving the task.
PROPOSER_NOTE = (
    f"Each question is about a sequence of {T} frames (coloured shapes moving on a grey canvas; the frame index is "
    "printed in a corner). The frames are passed to the harness one at a time through the on_frame(ctx, t, n) hook, "
    "with no model call; during the stream ctx.observation() is frame t. After the stream, the executor is called "
    "with the question and the last frame only. The example images below show whole sequences. Limit for this task: "
    f"at most {MEMORY_IMAGES} images in visual memory.")


def split(name: str) -> tuple[int, ...]:
    if name not in SPLITS:
        raise ValueError(f"unknown split {name!r}")
    return tuple(SPLITS[name])


def seeds_for(name: str, passes: int = 1) -> list[int]:
    return [p * PASS_STRIDE + t for p in range(passes) for t in split(name)]


def task_id_of(seed: int) -> int:
    return int(seed) % PASS_STRIDE


def _quadrant(x: float, y: float) -> str:
    return ("top" if y < H / 2 else "bottom") + "-" + ("left" if x < W / 2 else "right")


@dataclass
class _Question:
    question: str
    category: str
    subtype: str
    answer_type: str = "blank"


@lru_cache(maxsize=4096)
def _scene(task_id: int):
    """Deterministic scene and question for a task id: (tracks, kind, question text, answer)."""
    qtype = TYPES[task_id % len(TYPES)]
    rng = random.Random(7919 * task_id + 17)
    for _ in range(500):
        k = rng.choice([3, 4])
        shapes = rng.sample(SHAPES, k)
        leaver = rng.randrange(k) if qtype == "disappeared" else None
        tracks = []
        for i, (colour, kind, rgb) in enumerate(shapes):
            x, y = rng.uniform(30, W - 30), rng.uniform(30, H - 30)
            vx, vy = rng.choice([-1, 1]) * rng.uniform(9, 26), rng.choice([-1, 1]) * rng.uniform(7, 20)
            pos, gone = [], None
            for t in range(T):
                pos.append((x, y))
                nx, ny = x + vx, y + vy
                if leaver == i:
                    # the leaver runs straight out through an edge between frame 3 and frame T-1
                    nx, ny = x + vx * 1.6, y + vy * 0.2
                else:
                    if nx < R or nx > W - R:
                        vx = -vx
                        nx = x + vx
                    if ny < R or ny > H - R:
                        vy = -vy
                        ny = y + vy
                x, y = nx, ny
            if leaver == i:
                visible = [(-R < px < W + R) and (-R < py < H + R) for px, py in pos]
                gone = next((t for t, v in enumerate(visible) if not v), None)
            tracks.append({"colour": colour, "kind": kind, "rgb": rgb, "pos": pos, "gone": gone})
        q = _question(qtype, tracks, rng)
        if q is not None:
            return tracks, qtype, q[0], q[1]
    raise RuntimeError(f"no unambiguous scene for task {task_id}")


def _name(tr) -> str:
    return f"{tr['colour']} {tr['kind']}"


def _question(qtype, tracks, rng):
    stay = [tr for tr in tracks if tr["gone"] is None]
    if not stay:
        return None
    if qtype == "position_at":
        tr, k = rng.choice(stay), rng.randrange(1, T - 1)          # frames 2..T-1 (1-based), never the last
        x, y = tr["pos"][k]
        if abs(x - W / 2) < 18 or abs(y - H / 2) < 18:
            return None
        return (f"In frame {k + 1}, which quadrant of the picture was the {_name(tr)} in? Answer with one of: "
                "top-left, top-right, bottom-left, bottom-right.", _quadrant(x, y))
    if qtype == "first_top":
        ys = sorted((tr["pos"][0][1], tr["kind"]) for tr in tracks)
        if len(ys) > 1 and ys[1][0] - ys[0][0] < 15:
            return None
        return ("In frame 1, which shape was closest to the top edge of the picture? Answer with one word: circle, "
                "square, triangle or star.", ys[0][1])
    if qtype == "extreme_frame":
        tr = rng.choice(stay)
        xs = [p[0] for p in tr["pos"]]
        best = min(range(T), key=lambda t: xs[t])
        if best in (0, T - 1) or sorted(xs)[1] - sorted(xs)[0] < 6:
            return None                                # an interior frame: the answer needs the whole sequence
        return (f"In which frame (1-{T}) was the {_name(tr)} closest to the left edge of the picture? Answer with the "
                "frame number.", str(best + 1))
    if qtype == "count_frames":
        tr = rng.choice(stay)
        ys = [p[1] for p in tr["pos"]]
        if any(abs(y - H / 2) < 5 for y in ys):
            return None
        n = sum(1 for y in ys if y < H / 2)
        if n in (0, T):
            return None
        return (f"In how many of the {T} frames was the {_name(tr)} in the top half of the picture? Answer with a "
                "number.", str(n))
    if qtype == "net_motion":
        tr = rng.choice(stay)
        dx = tr["pos"][-1][0] - tr["pos"][0][0]
        if abs(dx) < 30:
            return None
        return (f"Between frame 1 and frame {T}, did the {_name(tr)} move overall to the left or to the right? Answer "
                "with one word: left or right.", "left" if dx < 0 else "right")
    if qtype == "disappeared":
        out = [tr for tr in tracks if tr["gone"] is not None]
        if len(out) != 1 or not (2 <= out[0]["gone"] <= T - 1):
            return None
        return ("One shape left the picture before the last frame and did not come back. What colour was it? Answer "
                "with one word.", out[0]["colour"])
    return None


def _draw(tracks, t: int) -> Image.Image:
    im = Image.new("RGB", (W, H), (200, 200, 200))
    d = ImageDraw.Draw(im)
    for tr in tracks:
        x, y = tr["pos"][t]
        if not ((-R < x < W + R) and (-R < y < H + R)):
            continue
        c = tr["rgb"]
        if tr["kind"] == "circle":
            d.ellipse([x - R, y - R, x + R, y + R], fill=c)
        elif tr["kind"] == "square":
            d.rectangle([x - R, y - R, x + R, y + R], fill=c)
        elif tr["kind"] == "triangle":
            d.polygon([(x, y - R), (x - R, y + R), (x + R, y + R)], fill=c)
        else:
            import math
            pts = [(x + (R if i % 2 == 0 else R * 0.45) * math.cos(math.pi / 2 + i * math.pi / 5),
                    y - (R if i % 2 == 0 else R * 0.45) * math.sin(math.pi / 2 + i * math.pi / 5)) for i in range(10)]
            d.polygon(pts, fill=c)
    d.text((4, 3), f"t={t + 1}", fill=(60, 60, 60))
    return im


class FrameStreamTask:
    """One question about one frame sequence. Same interface as BabyVisionTask, plus frames()."""

    name = "framestream"
    memory_images = MEMORY_IMAGES

    def __init__(self, task_id: int):
        self.task_id = int(task_id)
        self._tracks, self.subtype, text, self._truth = _scene(self.task_id)
        self.question = _Question(text, "Frame stream", self.subtype)

    @property
    def text(self) -> str:
        return (f"{self.question.question}\n\nThe frames of this sequence (1 to {T}) were streamed to your harness one at "
                f"a time; the image attached here is the LAST frame ({T}). Give your final answer in \\boxed{{}}.")

    def frames(self) -> list[Image.Image]:
        return [_draw(self._tracks, t) for t in range(T)]

    def image(self) -> Image.Image:
        return _draw(self._tracks, T - 1)

    def image_bytes(self) -> tuple[bytes, str]:
        buf = io.BytesIO()
        self.image().save(buf, format="PNG")
        return buf.getvalue(), "image/png"

    @staticmethod
    def extract(final_text):
        if not final_text:
            return None
        m = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", final_text)
        return m[-1].replace("\\text{", "").replace("}", "").strip() if m else None

    def exact(self, extracted) -> bool:
        norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
        return extracted is not None and norm(extracted) == norm(self._truth)

    def judge(self, extracted, api_key=None, retries: int = 0) -> dict:
        """Exact answers: the verdict is the exact match; no judge model is called."""
        return {"judged": True, "llm_judge_result": self.exact(extracted)}
