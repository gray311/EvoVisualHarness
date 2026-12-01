"""GlyphStream: FrameStream's six questions, asked about letters that code alone cannot tell apart.

Why it exists: on FrameStream (coloured shapes on flat grey) every evolved harness compressed the stream to numbers -
colour masks give each shape's position exactly - and scored 100% without keeping a single frame as an image. Here
3-4 capital letters share ONE colour, are rotated, and move over a noisy textured background: code can find and track
the blobs, but not say which blob is the "K". Telling letters apart takes a model looking at pixels, so what a harness
keeps of the stream - crops, key frames, a montage, a sub-agent's reading - and how it brings that back decides the
answer. Image memory is capped by PIXELS (all kept images together at most one frame's worth), so keeping every frame
is not possible: a harness must choose.

A scene: 3-4 distinct letters (one colour per scene, a fixed rotation each) moving at constant velocity and bouncing
off the walls of a 384x288 canvas, 8 frames; in some scenes one letter leaves through an edge and does not come back.
Frames carry their index ("t=3") in a corner. Questions (as FrameStream, about "the letter X"):

  position_at     which quadrant was the letter X in, in frame k (k < T)
  first_top       which letter was closest to the top edge in frame 1
  extreme_frame   in which frame was the letter X closest to the left edge
  count_frames    in how many frames was the letter X in the top half
  net_motion      between frame 1 and frame T, did the letter X move left or right overall
  disappeared     one letter left the picture before the last frame: which letter was it (it is not in the last frame)

Scenes whose answer would be ambiguous (a letter within a few pixels of a boundary, a tie, letters overlapping) are
re-drawn from the next random state. Scoring is exact match after normalisation; no judge model.
"""
from __future__ import annotations

import io
import math
import random
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, T = 384, 288, 8
SIZE = 40                               # font size: a glyph is about 28-40 px tall
MEMORY_PIXELS = W * H                   # all images kept in memory together: at most one frame's worth of pixels
PASS_STRIDE = 10000
LETTERS = "ABEFHKMNPRTWXYZ"             # distinct shapes that a +-25 degree rotation does not turn into each other
INKS = [(35, 35, 40), (40, 45, 120), (120, 35, 35), (30, 95, 45)]
TYPES = ["position_at", "first_top", "extreme_frame", "count_frames", "net_motion", "disappeared"]
SPLITS = {"gs_feedback": range(0, 24), "gs_gate": range(1000, 1060), "gs_test": range(2000, 2120)}

# Facts only: what the harness and the executor receive, and the limits. Never a way of solving it - what to keep
# of the stream and how to bring it back must be the proposer's own idea.
PROPOSER_NOTE = (
    f"Each question is about a sequence of {T} frames (3-4 capital letters of one colour, each rotated, moving over a "
    "noisy textured background; the frame index is printed in a corner). The frames are passed to the harness one at "
    "a time through the on_frame(ctx, t, n) hook, with no model call; during the stream ctx.observation() is frame t. "
    "After the stream, the executor is called with the question and the last frame only. The example images below "
    f"show whole sequences. Limit for this task: the images in visual memory may total at most {MEMORY_PIXELS} pixels.")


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


@lru_cache(maxsize=1)
def _font():
    return ImageFont.load_default(size=SIZE)


@lru_cache(maxsize=256)
def _glyph(letter: str, angle: float, ink: tuple) -> Image.Image:
    """The letter as an RGBA tile, rotated (fixed per letter in a scene)."""
    tile = Image.new("RGBA", (SIZE + 20, SIZE + 20), (0, 0, 0, 0))
    d = ImageDraw.Draw(tile)
    d.text(((SIZE + 20) / 2, (SIZE + 20) / 2), letter, font=_font(), fill=ink + (255,), anchor="mm")
    tile = tile.rotate(angle, resample=Image.BICUBIC, expand=True)
    return tile.crop(tile.getbbox())


@lru_cache(maxsize=4096)
def _background(task_id: int) -> np.ndarray:
    rng = np.random.default_rng(7907 * task_id + 3)
    bg = np.full((H, W), 205.0) + rng.normal(0, 11, (H, W))
    im = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)).convert("RGB")
    d = ImageDraw.Draw(im)
    r = random.Random(task_id * 31 + 5)
    for _ in range(r.randint(7, 11)):                       # faint blobs and strokes, static over the sequence
        g = r.randint(165, 235)
        x, y, a, b = r.uniform(0, W), r.uniform(0, H), r.uniform(15, 60), r.uniform(10, 45)
        d.ellipse([x - a, y - b, x + a, y + b], fill=(g, g, g))
    for _ in range(r.randint(3, 6)):
        g = r.randint(150, 190)
        d.line([(r.uniform(0, W), r.uniform(0, H)), (r.uniform(0, W), r.uniform(0, H))], fill=(g, g, g), width=2)
    return np.array(im)


@lru_cache(maxsize=4096)
def _scene(task_id: int):
    """Deterministic scene and question for a task id: (tracks, ink, kind, question text, answer)."""
    qtype = TYPES[task_id % len(TYPES)]
    rng = random.Random(7919 * task_id + 29)
    R = 22                                                   # half a glyph: bounce margin and visibility test
    for _ in range(800):
        k = rng.choice([3, 4])
        letters = rng.sample(LETTERS, k)
        ink = rng.choice(INKS)
        leaver = rng.randrange(k) if qtype == "disappeared" else None
        tracks = []
        for i, letter in enumerate(letters):
            x, y = rng.uniform(40, W - 40), rng.uniform(40, H - 40)
            vx, vy = rng.choice([-1, 1]) * rng.uniform(10, 30), rng.choice([-1, 1]) * rng.uniform(8, 22)
            pos = []
            for t in range(T):
                pos.append((x, y))
                nx, ny = x + vx, y + vy
                if leaver == i:
                    nx, ny = x + vx * 1.6, y + vy * 0.2
                else:
                    if nx < R or nx > W - R:
                        vx = -vx
                        nx = x + vx
                    if ny < R or ny > H - R:
                        vy = -vy
                        ny = y + vy
                x, y = nx, ny
            visible = [(-R < px < W + R) and (-R < py < H + R) for px, py in pos]
            gone = next((t for t, v in enumerate(visible) if not v), None) if leaver == i else None
            tracks.append({"letter": letter, "angle": rng.uniform(-25, 25), "pos": pos, "gone": gone})
        # letters must not overlap while visible: a model must be able to read each one in every frame
        if any(math.dist(a["pos"][t], b["pos"][t]) < 2.2 * R for t in range(T)
               for i, a in enumerate(tracks) for b in tracks[i + 1:]
               if (a["gone"] is None or t < a["gone"]) and (b["gone"] is None or t < b["gone"])):
            continue
        q = _question(qtype, tracks, rng)
        if q is not None:
            return tracks, ink, qtype, q[0], q[1]
    raise RuntimeError(f"no unambiguous scene for task {task_id}")


def _question(qtype, tracks, rng):
    stay = [tr for tr in tracks if tr["gone"] is None]
    if not stay:
        return None
    if qtype == "position_at":
        tr, k = rng.choice(stay), rng.randrange(1, T - 1)
        x, y = tr["pos"][k]
        if abs(x - W / 2) < 22 or abs(y - H / 2) < 22:
            return None
        return (f"In frame {k + 1}, which quadrant of the picture was the letter {tr['letter']} in? Answer with one of: "
                "top-left, top-right, bottom-left, bottom-right.", _quadrant(x, y))
    if qtype == "first_top":
        ys = sorted((tr["pos"][0][1], tr["letter"]) for tr in tracks)
        if len(ys) > 1 and ys[1][0] - ys[0][0] < 18:
            return None
        return ("In frame 1, which letter was closest to the top edge of the picture? Answer with the letter.", ys[0][1])
    if qtype == "extreme_frame":
        tr = rng.choice(stay)
        xs = [p[0] for p in tr["pos"]]
        best = min(range(T), key=lambda t: xs[t])
        if best in (0, T - 1) or sorted(xs)[1] - sorted(xs)[0] < 7:
            return None
        return (f"In which frame (1-{T}) was the letter {tr['letter']} closest to the left edge of the picture? Answer "
                "with the frame number.", str(best + 1))
    if qtype == "count_frames":
        tr = rng.choice(stay)
        ys = [p[1] for p in tr["pos"]]
        if any(abs(y - H / 2) < 7 for y in ys):
            return None
        n = sum(1 for y in ys if y < H / 2)
        if n in (0, T):
            return None
        return (f"In how many of the {T} frames was the letter {tr['letter']} in the top half of the picture? Answer "
                "with a number.", str(n))
    if qtype == "net_motion":
        tr = rng.choice(stay)
        dx = tr["pos"][-1][0] - tr["pos"][0][0]
        if abs(dx) < 35:
            return None
        return (f"Between frame 1 and frame {T}, did the letter {tr['letter']} move overall to the left or to the "
                "right? Answer with one word: left or right.", "left" if dx < 0 else "right")
    if qtype == "disappeared":
        out = [tr for tr in tracks if tr["gone"] is not None]
        if len(out) != 1 or not (2 <= out[0]["gone"] <= T - 1):
            return None
        return ("One letter left the picture before the last frame and did not come back. Which letter was it? Answer "
                "with the letter.", out[0]["letter"])
    return None


def _draw(task_id: int, tracks, ink, t: int) -> Image.Image:
    im = Image.fromarray(_background(task_id).copy())
    for tr in tracks:
        x, y = tr["pos"][t]
        g = _glyph(tr["letter"], round(tr["angle"], 1), ink)
        px, py = int(round(x - g.size[0] / 2)), int(round(y - g.size[1] / 2))
        if px + g.size[0] <= 0 or py + g.size[1] <= 0 or px >= W or py >= H:
            continue
        im.paste(g, (px, py), g)
    ImageDraw.Draw(im).text((4, 3), f"t={t + 1}", fill=(60, 60, 60))
    return im


class GlyphStreamTask:
    """One question about one letter sequence. Same interface as FrameStreamTask."""

    name = "glyphstream"
    memory_images = None
    memory_pixels = MEMORY_PIXELS

    def __init__(self, task_id: int):
        self.task_id = int(task_id)
        self._tracks, self._ink, self.subtype, text, self._truth = _scene(self.task_id)
        self.question = _Question(text, "Glyph stream", self.subtype)

    @property
    def text(self) -> str:
        return (f"{self.question.question}\n\nThe frames of this sequence (1 to {T}) were streamed to your harness one at "
                f"a time; the image attached here is the LAST frame ({T}). Give your final answer in \\boxed{{}}.")

    def frames(self) -> list[Image.Image]:
        return [_draw(self.task_id, self._tracks, self._ink, t) for t in range(T)]

    def image(self) -> Image.Image:
        return _draw(self.task_id, self._tracks, self._ink, T - 1)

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
