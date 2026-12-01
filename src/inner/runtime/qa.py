"""The inner loop for question-answering task families (one image - or a frame stream - and one question): the QA
counterpart of runner.run.

Same harness package format and the same loader (runner.load_harness), the same generated-tool
sandbox, the same image transport (a tool's images reach the executor as a user message of image
parts after the tool results, with the oldest evicted beyond `keep_images`). What differs is the
task interface:

* the question image is in the first user message - it is the task's input, not harness output;
* the episode ends when the executor replies WITHOUT a tool call; that reply's last \\boxed{} is
  the answer. On the last allowed turn the tools are withdrawn and the executor is asked to answer, so an executor
  that keeps inspecting still answers;
* the score is the family's verdict (BabyVision: the official LLM judge), with the exact match beside it;
* frame-stream families pass every frame to the on_frame hooks with no model call before the executor's first turn.

The evidence check (blank_visual) removes every piece of visual information the HARNESS adds:
tools see a black image of the question's size instead of the question image, and every image a
tool shows arrives black. The question image in the prompt is never blanked - it is the task.
"""
from __future__ import annotations

import base64
import json
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageDraw, ImageFont

from inner.runtime import custom_tool
from inner.runtime.context import Img, ToolContext, clip
from inner.runtime.llm import EXECUTOR, LLMError, Usage, api_key, chat
from inner.runtime.runner import Harness, _evict, _image_message

if TYPE_CHECKING:
    from inner.tasks.babyvision import BabyVisionTask

# EVH_TWIN_MODE=swap: the evidence twin's tools (and hooks, and frame streams) see ANOTHER question's input of the same
# type instead of a black image, and its shown images are not blacked out. A harness can detect a black image and change
# course; it cannot tell a plausible wrong image from the right one.
TWIN_MODE = __import__("os").environ.get("EVH_TWIN_MODE", "black")


def swap_task(task):
    """The twin's other task: the task's own ``swap()`` when it has one (custom families), else the next one by id."""
    if hasattr(task, "swap"):
        return task.swap()
    for k in range(1, 20):
        try:
            return type(task)(task.task_id + k)
        except RuntimeError:
            continue
    raise RuntimeError("no other scene for the twin")


def swap_image(task):
    """A fixed other question of the same subtype (the next one by id, wrapping around)."""
    if hasattr(task, "frames") or hasattr(task, "swap"):
        return swap_task(task).image()
    from inner.tasks.babyvision import BabyVisionTask, dataset
    same = sorted(q.task_id for q in dataset().questions if q.subtype == task.subtype and q.task_id != task.task_id)
    if not same:
        same = sorted(q.task_id for q in dataset().questions if q.task_id != task.task_id)
    other = next((t for t in same if t > task.task_id), same[0])
    return BabyVisionTask(other).image()


# A sub-agent call that hangs is retried once, then reported to its caller as failed. Executor turns keep
# the full retries: a failed executor turn ends the rollout.
SUBAGENT_HANG_RETRIES = 1
IMAGES_PER_TURN = 12
ANSWER_NUDGE = ("Stop using tools and answer now, using the evidence you already have. "
                "Give your final answer in \\boxed{} format.")


@dataclass
class QASession:
    task: BabyVisionTask
    blank_visual: bool = False
    max_turns: int = 12
    turn: int = 0
    shown: list = field(default_factory=list)
    log_lines: list[str] = field(default_factory=list)
    finished: bool = False
    progress: str = ""
    reads: int = 0                          # tool reads of the question image (visual input, even if no image is shown)
    calls_used: int = 0                     # model calls so far: executor turns AND sub-agent calls share one budget
    subagents: dict = field(default_factory=dict)
    subagent_log: list = field(default_factory=list)
    calls_log: list = field(default_factory=list)   # the rollout's tool calls, for middleware (ctx.history())
    in_tool: bool = False                   # a generated tool is running (sub-agents are not callable from tools)
    question_png: tuple | None = None       # (bytes, mime) of the question image, for sub-agents
    executor: str = ""
    usage: object = None
    stub_subagents: bool = False            # validation: answer sub-agent calls without the API
    _obs: Img | None = None
    # sub-agent calls may run concurrently (ctx.call_subagents): the budget is taken under a lock, and the
    # time during which at least one sub-agent call is in flight is accumulated, so a hook's time limit
    # can count only its own computation, not the minutes a model call takes at high effort
    frame_index: int = 0                             # frame-stream tasks: the frame being streamed (0 = none)
    frames_total: int = 0
    memory: dict = field(default_factory=dict)       # visual memory: key -> {"image": Img|None, "note", "turn"}
    memory_ops: dict = field(default_factory=lambda: {"saves": 0, "loads": 0})
    lock: Any = field(default_factory=threading.Lock)
    sub_inflight: int = 0
    sub_busy_s: float = 0.0
    sub_busy_since: float = 0.0

    def observation(self) -> Img:
        self.reads += 1
        if self._obs is None:
            im = self.task.image()
            if self.blank_visual and TWIN_MODE == "swap":
                self._obs = Img(swap_image(self.task).resize(im.size))
            else:
                self._obs = Img(Image.new("RGB", im.size, "black") if self.blank_visual else im)
        return self._obs

    def turns_left(self) -> int:
        return max(0, self.max_turns - self.calls_used)

    def take_call(self) -> bool:
        """Spend one model call of the budget on a sub-agent, keeping the last one for the answer."""
        with self.lock:
            if self.max_turns - self.calls_used <= 1:
                return False
            self.calls_used += 1
            return True

    def sub_started(self) -> None:
        with self.lock:
            if self.sub_inflight == 0:
                self.sub_busy_since = time.time()
            self.sub_inflight += 1

    def sub_finished(self) -> None:
        with self.lock:
            self.sub_inflight -= 1
            if self.sub_inflight == 0:
                self.sub_busy_s += time.time() - self.sub_busy_since

    def subagent_busy(self) -> float:
        """Seconds so far during which at least one sub-agent call was in flight."""
        with self.lock:
            return self.sub_busy_s + (time.time() - self.sub_busy_since if self.sub_inflight else 0.0)


class Overlay:
    """Draw on a copy of an image in its own PIXEL coordinates (origin top-left, y down)."""

    def __init__(self, img: Img):
        self._im = img._im.copy()
        self._d = ImageDraw.Draw(self._im)
        try:
            self._font = ImageFont.truetype("DejaVuSans.ttf", 14)
        except OSError:
            self._font = ImageFont.load_default()

    @property
    def size(self) -> tuple[int, int]:
        return self._im.size

    def line(self, x0, y0, x1, y1, fill="red", width=2):
        self._d.line((float(x0), float(y0), float(x1), float(y1)), fill=fill, width=int(width))

    def rect(self, x0, y0, x1, y1, fill=None, outline="red", width=2):
        self._d.rectangle((float(x0), float(y0), float(x1), float(y1)), fill=fill, outline=outline, width=int(width))

    def circle(self, x, y, r, fill=None, outline="red", width=2):
        x, y, r = float(x), float(y), float(r)
        self._d.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline=outline, width=int(width))

    def point(self, x, y, size=3, fill="red"):
        self.circle(x, y, size, fill=fill, outline=fill, width=1)

    def polygon(self, points, fill=None, outline="red", width=2):
        self._d.polygon([(float(x), float(y)) for x, y in points], fill=fill, outline=outline, width=int(width))

    def text(self, x, y, s, fill="red"):
        self._d.text((float(x), float(y)), str(s)[:80], fill=fill, font=self._font)

    def img(self) -> Img:
        return Img(self._im.copy())


class QAToolContext(ToolContext):
    """The audited surface for QA tools: the question image, the question, and the visual surface.

    Program/state methods of the discovery context exist only so a mis-targeted call fails soft.
    """

    def __init__(self, session: QASession, cancel: dict | None = None):
        self._s = session
        # a middleware hook gets its own context; once the hook is abandoned (timed out) the flag is set
        # and the still-running hook can no longer spend budget or queue images
        self._cancel = cancel

    def cancelled(self) -> bool:
        return bool(self._cancel and self._cancel.get("cancelled"))

    # ---- visual memory: frames and notes kept across turns of this question, shared by tools and middleware
    MEMORY_MAX = 40
    # Memory never changes what a harness stores without saying so: images are kept pixel for pixel up to this side
    # (a montage built frame by frame reads back exactly as written; a larger image is shrunk and the returned text
    # says so), and notes are kept whole up to NOTE_MAX characters (a longer one raises rather than being cut, which
    # would break a JSON ledger kept in a note).
    MEMORY_MAX_SIDE = 4096
    NOTE_MAX = 100_000

    def memory_save(self, key: str, image: Any = None, note: str = "") -> str:
        """Keep an image (a view, a crop, a rendered state) and/or a note under `key` for later turns."""
        s = self._s
        key = str(key)[:60]
        if key not in s.memory and len(s.memory) >= self.MEMORY_MAX:
            return f"memory full ({self.MEMORY_MAX} entries); overwrite an existing key"
        if len(str(note)) > self.NOTE_MAX:
            raise ValueError(f"memory_save: note of {len(str(note))} characters is over the {self.NOTE_MAX}-character limit")
        img = self._as_img(image) if image is not None else None
        cap = getattr(s.task, "memory_images", None)
        if img is not None and cap is not None and \
                sum(1 for k, v in s.memory.items() if v["image"] is not None and k != key) >= cap:
            return f"image memory full ({cap} images): overwrite one of its keys or memory_delete one first"
        cap_px = getattr(s.task, "memory_pixels", None)       # a task may cap memory by total pixels instead
        if img is not None and cap_px is not None:
            used = sum(v["image"].size[0] * v["image"].size[1] for k, v in s.memory.items()
                       if v["image"] is not None and k != key)
            need = img.size[0] * img.size[1]
            if used + need > cap_px:
                return (f"image memory full: {used} of {cap_px} pixels in use and this {img.size[0]}x{img.size[1]} image "
                        f"needs {need}; NOT saved - crop or shrink it, or memory_delete something first")
        shrunk = ""
        if img is not None and max(img.size) > self.MEMORY_MAX_SIDE:
            im = img._im.copy()
            im.thumbnail((self.MEMORY_MAX_SIDE, self.MEMORY_MAX_SIDE))
            shrunk = f" - DOWNSCALED from {img.size[0]}x{img.size[1]}: images over {self.MEMORY_MAX_SIDE} px are shrunk"
            img = Img(im)
        s.memory[key] = {"image": img, "note": str(note), "turn": s.turn, "frame": s.frame_index}
        s.memory_ops["saves"] += 1
        return f"saved {key!r}" + (f" ({img.size[0]}x{img.size[1]} image{shrunk})" if img is not None else "")

    def memory_load(self, key: str):
        """(image or None, note) saved under `key`; (None, "") if there is none."""
        e = self._s.memory.get(str(key))
        self._s.memory_ops["loads"] += 1
        return (e["image"], e["note"]) if e else (None, "")

    def memory_delete(self, key: str) -> str:
        return "deleted" if self._s.memory.pop(str(key), None) is not None else "no such key"

    def frame_index(self) -> int:
        """Frame-stream tasks: the index (1-based) of the frame being streamed now, or 0 after the stream."""
        return self._s.frame_index

    def frames_total(self) -> int:
        return self._s.frames_total

    def memory_keys(self) -> list:
        """[{"key", "note", "has_image", "turn"}] for everything in memory, oldest first."""
        return [{"key": k, "note": v["note"][:200], "has_image": v["image"] is not None, "turn": v["turn"],
                 "frame": v.get("frame", 0)}
                for k, v in self._s.memory.items()]

    def subagent_busy(self) -> float:
        return self._s.subagent_busy()

    def show(self, image: Any, caption: str = "") -> str:
        if self.cancelled():
            return "show: this hook was stopped"
        if self._s.blank_visual and TWIN_MODE == "swap":
            # the twin's views are computed from the swapped image: shown as they are, not blacked out
            img = self._as_img(image)
            if img is None:
                return "show: nothing to show"
            self._s.shown.append((img, clip(caption, 200)))
            return f"image attached ({img.size[0]}x{img.size[1]})"
        return super().show(image, caption)

    def blanked(self) -> bool:
        """Always False here: a harness must not be able to tell that it is the evidence check's twin."""
        return False

    # ---- task ----------------------------------------------------------------------------------
    def observation(self) -> Img:
        """The question image (under the evidence check: a black image of the same size)."""
        return self._s.observation()

    def question(self) -> str:
        return self._s.task.text

    def image_size(self) -> tuple[int, int]:
        """The question image's size - not a read of its content (the evidence check keeps the size)."""
        s = self._s
        if s._obs is None:
            reads = s.reads
            s.observation()
            s.reads = reads
        return s._obs.size

    def turns_left(self) -> int:
        return self._s.turns_left()

    def history(self) -> list:
        """The rollout so far: one entry per tool call (turn, tool, head of its result)."""
        return [dict(c) for c in self._s.calls_log]

    def call_subagent(self, name: str, request: str, attach_image: bool = True, images=None) -> str:
        """Consult a sub-agent declared by this harness: one model call of the rollout's budget, with the
        sub-agent's own system prompt; the question image (the task's input) is attached if asked and the
        sub-agent may see it; extra images (e.g. a tool's view) are blacked out under the evidence check.
        Not available inside generated tools (their 20 s limit); use it from middleware, or let the
        executor call ask_subagent."""
        s = self._s
        sub = s.subagents.get(str(name))
        if sub is None:
            return f"no sub-agent named {name!r}; available: {sorted(s.subagents)}"
        if s.in_tool:
            return "sub-agents cannot be called from inside a tool; use the ask_subagent tool or a middleware"
        if self.cancelled():
            return "sub-agent not called: this hook was stopped (time limit)"
        if not s.take_call():
            return "sub-agent not called: the model-call budget is used up (one call is reserved for the answer)"
        if s.stub_subagents:
            s.subagent_log.append({"turn": s.turn, "name": str(name), "images": 0, "request": str(request)[:200],
                                   "reply": "(validation stub)"})
            return "(validation stub: a sub-agent's reply would appear here)"
        content = [{"type": "text", "text": clip(request, 6000)}]
        n_img = 0
        if attach_image and sub.get("see_image", True) and s.question_png:
            data, mime = s.question_png
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(data).decode()}})
            n_img += 1
        for im in list(images or [])[:4]:
            img = self._as_img(im)
            if img is None:
                continue
            if s.blank_visual and TWIN_MODE != "swap":
                img = Img(Image.new("RGB", img.size, "black"))
            content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(img.png()).decode()}})
            n_img += 1
        t0 = time.time()
        s.sub_started()
        try:
            msg = chat(s.executor or EXECUTOR, [{"role": "system", "content": sub["system"]},
                                                {"role": "user", "content": content}],
                       usage=s.usage, label=f"{s.progress} sub:{name}", hang_retries=SUBAGENT_HANG_RETRIES)
            reply = (msg.get("content") or "").strip()
        except LLMError as exc:
            reply = (f"sub-agent call failed: {exc}"[:200] + (" (the request ran past the endpoint's time limit; "
                     "a narrower request reasons for less time)" if "Timeout" in str(exc) else ""))
        finally:
            s.sub_finished()
        s.subagent_log.append({"turn": s.turn, "name": str(name), "images": n_img, "seconds": round(time.time() - t0, 1),
                               "request": str(request)[:200], "reply": reply[:300]})
        return clip(reply, 4000)

    def call_subagents(self, jobs, attach_image: bool = True) -> list:
        """Consult several sub-agents CONCURRENTLY. `jobs` is a list of (name, request) pairs or of dicts
        {"name", "request", "images"}; replies come back in the same order. Each job spends one model call
        of the budget; jobs the budget cannot cover are not run (their reply says so)."""
        norm = []
        for j in list(jobs or [])[:11]:
            if isinstance(j, dict):
                norm.append((str(j.get("name", "")), str(j.get("request", "")), j.get("images")))
            elif isinstance(j, (list, tuple)) and len(j) >= 2:
                norm.append((str(j[0]), str(j[1]), j[2] if len(j) > 2 else None))
            else:
                norm.append(("", "", None))
        if not norm:
            return []
        with ThreadPoolExecutor(max_workers=min(8, len(norm))) as pool:
            return list(pool.map(lambda j: self.call_subagent(j[0], j[1], attach_image, j[2]), norm))

    def render_default(self, which: str = "current") -> Img | None:
        return self._s.observation()

    def draw_on(self, image: Any) -> Overlay | None:
        img = self._as_img(image)
        return Overlay(img) if img is not None else None

    def to_image(self, array: Any) -> Img | None:
        return self._as_img(array)

    @staticmethod
    def _as_img(image: Any) -> Img | None:
        if isinstance(image, Overlay):
            return image.img()
        return ToolContext._as_img(image)

    # ---- discovery surface: not part of this task -----------------------------------------------
    def get_program(self) -> str:
        return ""

    def get_best_program(self) -> str:
        return ""

    def best_score(self) -> float:
        return 0.0

    def task_description(self) -> str:
        return self._s.task.text

    def stage_edit(self, code: str) -> str:
        return "not available on this task"

    def evaluate(self) -> dict:
        return {"error": "not available on this task"}

    def budget_left(self) -> dict:
        return {"turns": self._s.turns_left()}

    def state(self) -> dict:
        return {}

    def best_state(self) -> dict:
        return {}

    def diagnostics(self) -> dict:
        return {}


class ContextView:
    """What a before_model hook may see and change in the executor's context: the IMAGE messages a harness added
    (never the question image, never the text of the conversation). Actions take effect before this model call."""

    def __init__(self, messages: list[dict], turn: int, turns_left: int):
        self._m = messages
        self.turn = turn
        self.turns_left = turns_left
        self._idx = [i for i, m in enumerate(messages) if m.get("_evh_images") or m.get("_evh_was_images")]
        self.notes: list[str] = []
        self.dropped = self.pinned = 0          # recorded in the hook's event: what it did to the context

    def images(self) -> list:
        """[{"id", "source", "captions", "n_images", "evicted", "pinned"}] oldest first."""
        out = []
        for k, i in enumerate(self._idx):
            m = self._m[i]
            texts = [p.get("text", "") for p in m.get("content") or [] if isinstance(p, dict) and p.get("type") == "text"]
            src = texts[0].replace("[images returned by ", "").rstrip("]") if texts else "?"
            out.append({"id": k, "source": src[:80], "captions": [t[:120] for t in texts[1:] if not t.startswith("[")][:6],
                        "n_images": m.get("_evh_images", 0), "evicted": not m.get("_evh_images"),
                        "pinned": bool(m.get("_evh_pinned"))})
        return out

    def drop(self, image_id: int) -> str:
        if not 0 <= int(image_id) < len(self._idx):
            return "no such image"
        m = self._m[self._idx[int(image_id)]]
        n = m.get("_evh_images", 0)
        if n:
            m["content"] = [p for p in m["content"] if p.get("type") != "image_url"] + [
                {"type": "text", "text": f"[{n} image(s) removed from context by a context-management middleware]"}]
            m["_evh_images"], m["_evh_was_images"], m["_evh_pinned"] = 0, n, False
            self.dropped += n
        return f"dropped {n} image(s)"

    def pin(self, image_id: int) -> str:
        if not 0 <= int(image_id) < len(self._idx):
            return "no such image"
        self._m[self._idx[int(image_id)]]["_evh_pinned"] = True
        self.pinned += 1
        return "pinned"

    def add_note(self, text: str) -> str:
        self.notes.append(clip(text, 2000))
        return "noted"


def _contract(h: Harness, session: QASession) -> str:
    tools = [t["function"]["name"] for t in h.tools]
    w, hh = session.task.image().size
    lines = ["Authoritative runtime component contract (generated from the mounted agent.yaml):",
             f"- image: {w} x {hh} pixels (origin top-left)",
             f"- tools: {', '.join(tools) if tools else 'none'}",
             f"- model-call budget: {session.max_turns} calls for this question, shared by your turns and any "
             "sub-agent calls (a reply without a tool call ends the task; its last \\boxed{} is your answer)"]
    if session.frames_total:
        lines.append(f"- frames: {session.frames_total} frames were streamed to the harness (not to you); the image here is "
                     "the last one, and anything else from the stream reaches you only if the harness kept and shows it")
    if h.skills:
        lines.append("- skills (load with LoadSkill): " + "; ".join(
            f"{k} - {v['description'][:160]}" for k, v in h.skills.items()))
    return "\n".join(lines)


def run_qa(harness: Harness, task: BabyVisionTask, *, seed: int, blank_visual: bool = False,
           model: str = EXECUTOR, max_tokens: int = 8192, temperature: float = 0.7) -> dict:
    """One question through a harness. The rollout has a budget of `max_iterations` MODEL CALLS shared by
    executor turns and sub-agent calls; on the last call the tools are withdrawn and an answer is due."""
    t0 = time.time()
    max_iter = int(harness.spec.get("max_iterations", 12))
    usage = Usage()
    session = QASession(task, blank_visual=blank_visual, max_turns=max_iter, subagents=dict(harness.subagents),
                        progress=f"{harness.name} q{task.task_id} p{seed // 10000}{' blank' if blank_visual else ''}",
                        executor=model, usage=usage)
    ctx = QAToolContext(session)
    keep = int(harness.spec.get("keep_images", 24))
    data, mime = task.image_bytes()
    session.question_png = (data, mime)
    tools = harness.tools
    if any(getattr(fn, "__module__", "") == "inner.tools.vista_bv" for fn in harness.bindings.values()):
        from inner.tools import vista_bv
        per_q = vista_bv.question_schemas(ctx)
        tools = [{**t, "function": {**t["function"], "parameters": per_q.get(t["function"]["name"],
                                                                              t["function"]["parameters"])}}
                 for t in tools]
    stream = None
    if hasattr(task, "frames"):        # frame-stream task: the frames the hooks will see (the twin's: another scene's)
        stream = (swap_task(task) if blank_visual and TWIN_MODE == "swap" else task).frames()
        session.frames_total = len(stream)
    messages: list[dict] = [
        {"role": "system", "content": harness.system},
        {"role": "user", "content": [
            {"type": "text", "text": f"{task.text}\n\n{_contract(harness, session)}"},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(data).decode()}},
        ]},
    ]
    rec: dict[str, Any] = {"harness": harness.name, "task": task.name, "seed": seed, "task_id": task.task_id,
                           "subtype": task.subtype, "pass": seed // 10000, "blank_visual": blank_visual,
                           "best_score": 0.0, "seed_score": 0.0, "evals_used": 0, "turns": 0,
                           "images_shown": 0, "finished": False, "crashed": False, "error": None,
                           "calls": [], "history": [], "best_program": "", "final_text": None,
                           "middleware_events": []}
    generated_mw = [m for m in harness.middlewares if getattr(m, "generated", False)]

    def run_generated_tool(name, fn_, args):
        session.in_tool = True
        try:
            return custom_tool.run_guarded(fn_, ctx, args)
        finally:
            session.in_tool = False

    def hook(mw, name, *args):
        """Run a generated middleware hook in its own (cancellable) context; queue its images and record
        what it did."""
        if name not in mw.hooks:
            return None, []
        session.shown = []
        reads0, sub0, h0 = session.reads, len(session.subagent_log), time.time()
        res = mw.call(name, QAToolContext(session, cancel={"cancelled": False}), *args)
        imgs = list(session.shown)
        session.shown = []
        rec["middleware_events"].append({"turn": session.turn, "middleware": mw.name, "hook": name,
                                         "said": clip(res["out"] or "", 400), "error": res["error"],
                                         "images": len(imgs), "read_image": session.reads > reads0,
                                         "subagent_calls": len(session.subagent_log) - sub0,
                                         "seconds": round(time.time() - h0, 1)})
        rec["images_shown"] += len(imgs)
        return res["out"], imgs

    final_text = None
    challenges = 0
    try:
        # frame-stream tasks: every frame goes to the on_frame hooks, with no model call; what they keep is all that
        # survives of frames 1..n-1 (the executor's own input is the last frame)
        if stream is not None:
            frames = stream
            rec["frames_streamed"] = len(frames)
            for t, fr in enumerate(frames, 1):
                black = blank_visual and TWIN_MODE != "swap"
                session._obs = Img(Image.new("RGB", fr.size, "black") if black else fr)
                session.frame_index = t
                for mw in generated_mw:
                    if "on_frame" in mw.hooks:
                        hook(mw, "on_frame", t, len(frames))
                session.shown = []           # nothing shown during the stream reaches anyone: no model is listening
            session._obs, session.frame_index = None, 0
        # auto_tool middleware: a harness tool run before the first turn, its output shown with the question
        for mw in harness.middlewares:
            on_start = getattr(mw, "on_start", None)
            if on_start is None or getattr(mw, "generated", False):
                continue

            def run_tool(name: str, args: dict):
                if name not in harness.bindings:
                    return None
                session.shown = []
                session.__dict__["_auto_reads0"] = session.reads
                fn_ = harness.bindings[name]
                result = run_generated_tool(name, fn_, args) if name in harness.generated else fn_(ctx, args)
                return name, str(result), list(session.shown)

            got = on_start(run_tool)
            if not got:
                continue
            name, text, imgs = got
            rec["calls"].append({"turn": 0, "tool": name, "generated": name in harness.generated, "auto": True,
                                 "n_images": len(imgs), "read_image": session.reads > session.__dict__.get("_auto_reads0", 0),
                                 "head": text[:200]})
            session.calls_log.append({"turn": 0, "tool": name, "head": text[:300]})
            rec["images_shown"] += len(imgs)
            messages.append({"role": "user", "content": [{"type": "text", "text": (
                f"[framework] {name} was run automatically before your first turn:\n{clip(text, 4000)}")}]})
            if imgs:
                messages.append(_image_message(imgs[:12], [name]))
        # generated middleware: on_start
        for mw in generated_mw:
            said, imgs = hook(mw, "on_start")
            if said:
                messages.append({"role": "user", "content": f"[{mw.name}] {said}"})
            if imgs:
                messages.append(_image_message(imgs[:12], [mw.name]))
        while session.calls_used < max_iter:
            session.turn += 1
            last = session.calls_used == max_iter - 1
            if last and tools:
                messages.append({"role": "user", "content": ANSWER_NUDGE})
            for mw in harness.middlewares:
                if getattr(mw, "generated", False):
                    continue
                new = mw.before_model(session, messages)
                if new is not None:
                    messages = new
            # generated middleware: before_model - context management before every executor call
            for mw in generated_mw:
                if "before_model" not in mw.hooks:
                    continue
                view = ContextView(messages, session.turn, session.turns_left())
                said, imgs = hook(mw, "before_model", view)
                notes = view.notes + ([said] if said else [])
                # notes, drops and pins are what this hook does; record them (they were invisible to the trajectory
                # analysis, which counted a hook that wrote the answer into the context as idle)
                ev = rec["middleware_events"][-1]
                ev.update(notes=len(view.notes), dropped=view.dropped, pinned=view.pinned)
                if view.notes and not ev.get("said"):
                    ev["said"] = clip("\n".join(view.notes), 400)
                if notes:
                    messages.append({"role": "user", "content": f"[{mw.name}] " + clip("\n".join(notes), 4000)})
                if imgs:
                    messages.append(_image_message(imgs[:12], [mw.name]))
            _evict(messages, keep)
            wire = [{k: v for k, v in m.items() if not k.startswith("_evh")} for m in messages]
            session.calls_used += 1
            msg = chat(model, wire, tools=None if (last or not tools) else tools,
                       max_tokens=max_tokens, temperature=temperature, usage=usage,
                       label=f"{session.progress} t{session.turn}")
            rec["turns"] = session.turn
            tool_calls = msg.get("tool_calls") or []
            assistant = {"role": "assistant", "content": msg.get("content") or ""}
            if tool_calls:
                assistant["tool_calls"] = tool_calls
            messages.append(assistant)
            if not tool_calls:
                answer_text = msg.get("content") or ""
                # generated middleware: before_answer may challenge the answer, if the budget allows
                challenge = None
                if challenges < 2 and session.calls_used < max_iter:
                    for mw in generated_mw:
                        said, imgs = hook(mw, "before_answer", answer_text)
                        if said:
                            challenge, cimgs = said, imgs
                            break
                if challenge and session.calls_used < max_iter:
                    challenges += 1
                    messages.append({"role": "user", "content": f"[check before your answer is accepted] {challenge}"})
                    if cimgs:
                        messages.append(_image_message(cimgs[:12], ["check"]))
                    continue
                final_text = answer_text
                break
            shown_all, shown_by, notes = [], [], []
            for tc in tool_calls:
                fn = tc.get("function", {})
                name = fn.get("name", "")
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                session.shown = []
                reads0, sub0 = session.reads, len(session.subagent_log)
                if name == "LoadSkill":
                    sk = harness.skills.get(str(args.get("name", "")))
                    result = sk["content"] if sk else f"unknown skill; available: {list(harness.skills)}"
                elif name == "ask_subagent" and harness.subagents:
                    result = ctx.call_subagent(str(args.get("name", "")), str(args.get("request", "")),
                                               bool(args.get("attach_image", True)))
                elif name in harness.bindings:
                    fn_ = harness.bindings[name]
                    if name in harness.generated:
                        result = run_generated_tool(name, fn_, args)
                    else:
                        try:
                            result = fn_(ctx, args)
                        except Exception:
                            result = "tool error: " + traceback.format_exc(limit=2)[-600:]
                    for mw in harness.middlewares:
                        if not getattr(mw, "generated", False):
                            mw.after_tool(ctx, name, result)
                else:
                    result = f"unknown tool {name!r}"
                n_img = len(session.shown)
                rec["calls"].append({"turn": session.turn, "tool": name, "generated": name in harness.generated,
                                     "n_images": n_img, "read_image": session.reads > reads0,
                                     "subagent_calls": len(session.subagent_log) - sub0, "head": str(result)[:200],
                                     "args": clip(json.dumps(args), 2000)})
                session.calls_log.append({"turn": session.turn, "tool": name, "head": str(result)[:300]})
                messages.append({"role": "tool", "tool_call_id": tc.get("id", f"call_{session.turn}"),
                                 "content": clip(result, 12000)})
                if n_img:
                    shown_all.extend(session.shown)
                    shown_by.append(name)
                    rec["images_shown"] += n_img
                for mw in generated_mw:
                    said, imgs = hook(mw, "after_tool", name, clip(result, 4000))
                    if said:
                        notes.append(f"[{mw.name}] {said}")
                    if imgs:
                        shown_all.extend(imgs)
                        shown_by.append(mw.name)
            if shown_all:
                # at most IMAGES_PER_TURN images reach the model per turn; when a turn's calls produce more, the
                # LATEST are kept (with several calls in one turn the last ones hold the most complete state - an
                # accumulating trace, a final overlay) and the model is told how many were left out.
                kept = shown_all[-IMAGES_PER_TURN:]
                msg_img = _image_message(kept, shown_by)
                if len(shown_all) > IMAGES_PER_TURN:
                    msg_img["content"].insert(1, {"type": "text", "text": (
                        f"[{len(shown_all) - IMAGES_PER_TURN} earlier image(s) from this turn's tool calls were not "
                        f"attached: at most {IMAGES_PER_TURN} images per turn, the latest are shown]")})
                    rec["images_dropped_cap"] = rec.get("images_dropped_cap", 0) + len(shown_all) - IMAGES_PER_TURN
                rec["images_delivered"] = rec.get("images_delivered", 0) + len(kept)
                messages.append(msg_img)
            if notes:
                messages.append({"role": "user", "content": clip("\n".join(notes), 6000)})
        else:
            rec["error"] = f"no final answer within {max_iter} model calls"
    except LLMError as exc:
        rec["crashed"], rec["error"] = True, f"LLMError: {exc}"[:400]
    except Exception:
        rec["crashed"], rec["error"] = True, traceback.format_exc(limit=3)[-600:]
    rec["final_text"] = (final_text or "")[-2000:] if final_text is not None else None
    try:   # the trajectory, text only (images omitted): what the executor read and wrote, turn by turn
        def _text(m):
            c = m.get("content")
            return c if isinstance(c, str) else " ".join(p.get("text", "") for p in c or [] if isinstance(p, dict) and p.get("type") == "text")
        rec["transcript"] = [{"role": m.get("role"), "text": _text(m)[:900],
                              "tools": [tc.get("function", {}).get("name") for tc in m.get("tool_calls") or []]}
                             for m in messages[1:]][:40]
    except Exception:
        pass
    if not rec["crashed"]:
        answer = task.extract(final_text)
        rec["answer"] = answer
        rec["exact"] = bool(task.exact(answer))
        rec["finished"] = final_text is not None
        if answer is None:
            verdict = {"judged": True, "llm_judge_result": False, "judge_note": "no extractable answer"}
        else:
            verdict = task.judge(answer, api_key())
        rec.update({k: v for k, v in verdict.items() if k != "judge_reply"})
        rec["judge_reply"] = str(verdict.get("judge_reply", ""))[:80]
        # The score is the judge's verdict, except that an answer which EXACTLY matches the ground truth is correct
        # whatever the judge says: a judge disagreeing with an exact match is wrong.
        judged_ok = bool(verdict.get("judged") and verdict.get("llm_judge_result"))
        ok = rec["exact"] or judged_ok
        rec["judge_fallback"] = not verdict.get("judged", False)
        rec["judge_overruled"] = bool(rec["exact"] and verdict.get("judged") and not verdict.get("llm_judge_result"))
        rec["best_score"] = 1.0 if ok else 0.0
    rec["usage"], rec["wall_s"] = usage.summary(), round(time.time() - t0, 1)
    rec["model_calls"] = session.calls_used
    rec["memory_ops"] = dict(session.memory_ops) | {"entries": len(session.memory)}
    rec["subagent_calls"] = list(session.subagent_log)
    rec["challenges"] = challenges
    counts: dict[str, int] = {}
    for c in rec["calls"]:
        counts[c["tool"]] = counts.get(c["tool"], 0) + 1
    rec["tool_counts"] = counts
    rec["visual_calls"] = sum(1 for c in rec["calls"] if c.get("n_images", 0) > 0)
    # tool calls that READ the question image: visual input even when the output is text (a pixel
    # count, a traced path). The evidence check must cover these too, not only shown images.
    rec["visual_reads"] = sum(1 for c in rec["calls"] if c.get("read_image")) + \
        sum(1 for e in rec["middleware_events"] if e.get("read_image"))
    if session.progress:
        print(f"    [{session.progress}] answer {str(rec.get('answer'))[:40]!r} -> "
              f"{'RIGHT' if rec['best_score'] else 'wrong'} (exact {int(bool(rec.get('exact')))})", flush=True)
    return rec
