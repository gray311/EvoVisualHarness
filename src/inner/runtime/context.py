"""The session behind one rollout, and the ToolContext every tool - built-in or generated - sees.

This mirrors HarnessTTT's `ToolContext` (inner/runtime/harness_sdk.py: get_program, stage_edit,
evaluate, budget_left, log, ...) and adds the one thing a VISUAL harness needs and HarnessTTT does
not have: tools can produce images, and the executor sees them.

Visual surface, available to generated tools:

    ctx.state() / ctx.best_state()     the evaluated numeric state (e.g. circle centres and radii)
    ctx.render_default(which)          the task's own renderer, as an Img
    ctx.canvas(w, h, xlim, ylim)       a drawing surface in DATA coordinates (y up)
    ctx.show(img, caption)             attach an image to this tool's result
    ctx.pixels(img) / crop / zoom      compute on pixels

Images are the only thing the evidence check touches. With `blank_visual` set, every image a
tool shows is replaced by an all-black image of the same size and the protocol is otherwise
unchanged (a crop-black control). Text, scores and diagnostics are never blanked: the text
channel is the baseline, so blanking removes the visual content and nothing else.
"""
from __future__ import annotations

import io
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inner.tasks.discovery import DiscoveryTask, EvalResult


# ---- images -----------------------------------------------------------------------------------
def clip(text: Any, n: int) -> str:
    """Text cut to n characters WITH a visible marker, so neither the model nor the trajectory analysis mistakes a
    truncated text for a whole one."""
    text = str(text)
    return text if len(text) <= n else text[:n] + f" ...[truncated: {len(text) - n} more characters]"


class Img:
    """An image a tool can show. Wraps a PIL image; generated code never touches PIL directly."""

    __slots__ = ("_im",)

    def __init__(self, im: Image.Image):
        self._im = im.convert("RGB")

    @property
    def size(self) -> tuple[int, int]:
        return self._im.size

    def png(self) -> bytes:
        buf = io.BytesIO()
        self._im.save(buf, format="PNG")
        return buf.getvalue()

    @staticmethod
    def from_png(data: bytes) -> "Img":
        return Img(Image.open(io.BytesIO(data)))


class Canvas:
    """A drawing surface in data coordinates with y pointing up, so a state in [0,1]^2 draws as is."""

    def __init__(self, width: int = 640, height: int = 640, xlim=(0.0, 1.0), ylim=(0.0, 1.0),
                 bg: str = "white", margin: int = 24):
        width, height = int(min(max(width, 64), 1600)), int(min(max(height, 64), 1600))
        self._im = Image.new("RGB", (width, height), bg)
        self._d = ImageDraw.Draw(self._im)
        self._xlim, self._ylim, self._m = (float(xlim[0]), float(xlim[1])), (float(ylim[0]), float(ylim[1])), margin
        try:
            self._font = ImageFont.truetype("DejaVuSans.ttf", 12)
        except OSError:
            self._font = ImageFont.load_default()

    def _px(self, x: float, y: float) -> tuple[float, float]:
        w, h = self._im.size
        (x0, x1), (y0, y1), m = self._xlim, self._ylim, self._m
        return (m + (x - x0) / (x1 - x0 or 1) * (w - 2 * m),
                h - m - (y - y0) / (y1 - y0 or 1) * (h - 2 * m))

    def _len(self, r: float) -> float:
        w, _ = self._im.size
        return r / (self._xlim[1] - self._xlim[0] or 1) * (w - 2 * self._m)

    def circle(self, x, y, r, fill=None, outline="black", width=1):
        cx, cy = self._px(x, y)
        rr = self._len(r)
        self._d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=fill, outline=outline, width=int(width))

    def point(self, x, y, size=4, fill="black"):
        cx, cy = self._px(x, y)
        self._d.ellipse((cx - size, cy - size, cx + size, cy + size), fill=fill)

    def line(self, x0, y0, x1, y1, fill="black", width=1):
        self._d.line((*self._px(x0, y0), *self._px(x1, y1)), fill=fill, width=int(width))

    def rect(self, x0, y0, x1, y1, fill=None, outline="black", width=1):
        (a, b), (c, d) = self._px(x0, y1), self._px(x1, y0)
        self._d.rectangle((a, b, c, d), fill=fill, outline=outline, width=int(width))

    def polygon(self, points, fill=None, outline="black", width=1):
        self._d.polygon([self._px(float(x), float(y)) for x, y in points], fill=fill,
                        outline=outline, width=int(width))

    def text(self, x, y, s, fill="black"):
        self._d.text(self._px(x, y), str(s)[:80], fill=fill, font=self._font)

    def label(self, s, fill="black"):
        """A caption in the top-left corner, in pixel space."""
        self._d.text((6, 4), str(s)[:120], fill=fill, font=self._font)

    def img(self) -> Img:
        return Img(self._im.copy())


# ---- session ----------------------------------------------------------------------------------
@dataclass
class Session:
    task: DiscoveryTask
    eval_budget: int = 20
    blank_visual: bool = False
    program: str = ""
    best_program: str = ""
    best: float | None = None      # best VALID score so far; None until a valid program exists, so that a task
                                   # whose scores go negative (znaa: 0 matches the baseline) is not floored at 0
    floor: float = 0.0             # what the rollout scores while that is so: the seed program's own score
    last: EvalResult | None = None
    best_result: EvalResult | None = None
    evals_used: int = 0
    shown: list[tuple[Img, str]] = field(default_factory=list)     # images queued by the current call
    images_shown_total: int = 0
    log_lines: list[str] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)              # (evals) score trajectory
    finished: bool = False
    progress: str = ""                                             # label for progress lines; "" = silent
    lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.program = self.program or self.task.seed_program
        self.best_program = self.program
        seed = self.task.evaluate(self.program)    # free: the seed's state is part of the task
        self.last = self.best_result = seed
        self.best = seed.score if seed.valid else None
        self.floor = seed.score

    def score(self) -> float:
        """The rollout's score: the best valid program's, or the seed's own if no valid program was produced."""
        return float(self.best if self.best is not None else self.floor)

    def budget_left(self) -> int:
        return max(0, self.eval_budget - self.evals_used)


EDIT_BLOCK = re.compile(r"<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE", re.S)


class ToolContext:
    """The audited capability surface. Generated tools receive one of these and nothing else."""

    def __init__(self, session: Session):
        self._s = session

    # ---- program (HarnessTTT parity) -----------------------------------------------------------
    def get_program(self) -> str:
        return self._s.program

    def get_best_program(self) -> str:
        return self._s.best_program

    def best_score(self) -> float:
        return self._s.score()

    def task_description(self) -> str:
        return self._s.task.description

    def stage_edit(self, code: str) -> str:
        """Apply SEARCH/REPLACE blocks to the current program, or replace it outright."""
        blocks = EDIT_BLOCK.findall(code or "")
        if blocks:
            new = self._s.program
            for search, replace in blocks:
                if search not in new:
                    return "edit rejected: a SEARCH block does not match the current program exactly"
                new = new.replace(search, replace, 1)
            self._s.program = new
            return f"applied {len(blocks)} SEARCH/REPLACE block(s); program is {len(new)} chars"
        if not (code or "").strip():
            return "edit rejected: empty program"
        self._s.program = code
        return f"program replaced ({len(code)} chars)"

    def evaluate(self) -> dict:
        s = self._s
        if s.budget_left() <= 0:
            return {"error": "evaluation budget exhausted; call finish", "best_score": round(s.score(), 6)}
        s.evals_used += 1
        t0 = time.time()
        res = s.task.evaluate(s.program)
        if s.progress:
            print(f"    [{s.progress}] eval {s.evals_used}/{s.eval_budget}: score {res.score:.4f} "
                  f"valid={int(res.valid)} cpu {res.cpu_s:.1f}s wall {time.time() - t0:.1f}s"
                  + (f" err={res.error[:60]}" if res.error else ""), flush=True)
        s.last = res
        improved = res.valid and (s.best is None or res.score > s.best)
        if improved:
            s.best, s.best_program, s.best_result = res.score, s.program, res
        s.history.append({"eval": s.evals_used, "score": res.score, "valid": res.valid})
        out = res.public()
        out.update({"best_score": round(s.score(), 6), "improved": bool(improved),
                    "evaluations_left": s.budget_left()})
        return out

    def budget_left(self) -> dict:
        return {"evaluations": self._s.budget_left()}

    # ---- state ---------------------------------------------------------------------------------
    def state(self) -> dict:
        """The most recently evaluated program's state (empty if it failed)."""
        last = self._s.last
        return DiscoveryTask.state_of(last.payload if last and last.payload else None)

    def best_state(self) -> dict:
        r = self._s.best_result
        return DiscoveryTask.state_of(r.payload if r and r.payload else None)

    def diagnostics(self) -> dict:
        last = self._s.last
        return last.public()["diagnostics"] if last else {}

    # ---- visual --------------------------------------------------------------------------------
    def render_default(self, which: str = "current") -> Img | None:
        r = self._s.best_result if which == "best" else self._s.last
        if not r or not r.payload:
            return None
        return Img.from_png(self._s.task.render(r.payload))

    def canvas(self, width: int = 640, height: int = 640, xlim=(0.0, 1.0), ylim=(0.0, 1.0),
               bg: str = "white", w: int | None = None, h: int | None = None) -> Canvas:
        # `w`/`h` are accepted because the proposer's documentation used them: the first generated
        # tool (an adjoint sensitivity map) called canvas(w=660, h=660) as documented and was
        # rejected for it. A documented spelling must work.
        return Canvas(int(w or width), int(h or height), xlim, ylim, bg)

    def show(self, image: Any, caption: str = "") -> str:
        """Attach an image to this tool's result. Under the evidence check it arrives blanked."""
        img = self._as_img(image)
        if img is None:
            return "show: nothing to show"
        if self._s.blank_visual:
            img = Img(Image.new("RGB", img.size, "black"))
        self._s.shown.append((img, clip(caption, 200)))
        return f"image attached ({img.size[0]}x{img.size[1]})"

    def pixels(self, image: Any) -> np.ndarray:
        """A WRITABLE copy (np.asarray of a PIL image is read-only: generated code that drew into it failed)."""
        img = self._as_img(image)
        return np.array(img._im) if img else np.zeros((1, 1, 3), dtype=np.uint8)

    def crop(self, image: Any, box) -> Img | None:
        """box = (x0, y0, x1, y1) as fractions of width/height, origin top-left."""
        img = self._as_img(image)
        if img is None:
            return None
        w, h = img.size
        x0, y0, x1, y1 = [min(max(float(v), 0.0), 1.0) for v in box]
        if x1 <= x0 or y1 <= y0:
            return None
        return Img(img._im.crop((int(x0 * w), int(y0 * h), max(int(x1 * w), int(x0 * w) + 1),
                                 max(int(y1 * h), int(y0 * h) + 1))))

    def zoom(self, image: Any, box, scale: float = 3.0) -> Img | None:
        c = self.crop(image, box)
        if c is None:
            return None
        w, h = c.size
        f = float(min(max(scale, 1.0), 8.0))
        return Img(c._im.resize((max(1, int(w * f)), max(1, int(h * f))), Image.LANCZOS))

    def blanked(self) -> bool:
        """True while the evidence check has replaced the visual channel with black images."""
        return bool(self._s.blank_visual)

    def log(self, message: str) -> None:
        self._s.log_lines.append(str(message)[:500])

    @staticmethod
    def _as_img(image: Any) -> Img | None:
        if image is None:
            return None
        if isinstance(image, Img):
            return image
        if isinstance(image, Canvas):
            return image.img()
        if isinstance(image, np.ndarray):
            arr = np.clip(image, 0, 255).astype(np.uint8)
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            return Img(Image.fromarray(arr[..., :3]))
        return None
