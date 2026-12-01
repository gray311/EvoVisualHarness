"""A task family built from a task description and a batch of examples - what ``evovisualharness.optimize`` evolves on.

On disk, one directory (``write_family`` creates it):

    task.json       {"name", "description", "answer": "exact" | "judge", "judge_instructions": "...",
                     "memory_images": int | null, "memory_pixels": int | null}
    examples.jsonl  one example per line:
                    {"question": str, "answer": str, "image": path} - one image per question, or
                    {"question": str, "answer": str, "frames": [path, ...]} - a frame stream: the frames reach the
                    harness one at a time through on_frame, and the executor sees only the last one;
                    optional "type" (question type; splits are stratified by it) and "split": "test"
    images/         the files the examples point at (paths are relative to the directory)

Splits: ``train`` (every example not marked test), its two stratified halves ``feedback`` (the questions the proposer
studies) and ``gate`` (the questions acceptance is decided on, which the proposer never sees one by one), and ``test``
(examples marked "split": "test"; the loop never uses them). The registry name is ``custom:<directory>``.

Scoring: ``exact`` compares the ``\\boxed{}`` answer with the reference after normalisation (lower case, letters and
digits only); ``judge`` asks the judge model (``EVH_JUDGE``) whether the answer is correct, and an exact match is
correct whatever the judge says.
"""
from __future__ import annotations

import hashlib
import io
import json
import random
import re
import shutil
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

PASS_STRIDE = 10000
BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
JUDGE_PROMPT = (
    "You grade one answer to a question about an image.\n\nQuestion:\n{question}\n\nReference answer:\n{reference}\n\n"
    "Answer to grade:\n{answer}\n\n{instructions}Reply with exactly one word: correct or incorrect.")


@dataclass
class _Question:
    question: str
    category: str
    subtype: str
    answer_type: str = "blank"


def _norm(text: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


class Family:
    """The family read back from its directory; behaves like a task module (split, seeds_for, task_id_of, ...)."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.name = "custom:" + str(self.root)
        meta = json.loads((self.root / "task.json").read_text())
        self.title = meta.get("name") or self.root.name
        self.description = str(meta.get("description") or "")
        self.answer_mode = meta.get("answer", "exact")
        self.judge_instructions = str(meta.get("judge_instructions") or "")
        self.memory_images = meta.get("memory_images")
        self.memory_pixels = meta.get("memory_pixels")
        self.examples = [json.loads(line) for line in (self.root / "examples.jsonl").read_text().splitlines() if line.strip()]
        if not self.examples:
            raise ValueError(f"{self.root}: examples.jsonl is empty")
        if len(self.examples) >= PASS_STRIDE:
            raise ValueError(f"{self.root}: at most {PASS_STRIDE - 1} examples per family")
        # facts about the task for the proposer: the user's description, nothing about how to solve it
        self.PROPOSER_NOTE = self.description
        self.SPLITS = {name: self.split(name) for name in ("train", "feedback", "gate", "test", "all")}

    # ---- the module interface the loop uses -------------------------------------------------------------------------
    def split(self, name: str) -> tuple[int, ...]:
        test = [i for i, e in enumerate(self.examples) if e.get("split") == "test"]
        train = [i for i, e in enumerate(self.examples) if e.get("split") != "test"]
        if name == "all":
            return tuple(range(len(self.examples)))
        if name == "train":
            return tuple(train)
        if name == "test":
            return tuple(test)
        if name in ("feedback", "gate"):
            # stratified halves of the training examples, fixed by the family's name
            rng = random.Random(int(hashlib.sha256(self.title.encode()).hexdigest()[:8], 16))
            by: dict[str, list[int]] = {}
            for i in train:
                by.setdefault(str(self.examples[i].get("type") or "default"), []).append(i)
            feedback, gate = [], []
            for kind in sorted(by):
                ids = sorted(by[kind])
                rng.shuffle(ids)
                half = len(ids) // 2 if len(ids) > 1 else 0          # a lone example goes to the gate
                feedback += ids[:half]
                gate += ids[half:]
            return tuple(sorted(feedback if name == "feedback" else gate))
        raise ValueError(f"unknown split {name!r}; this family has train, feedback, gate, test, all")

    def seeds_for(self, name: str, passes: int = 1) -> list[int]:
        return [p * PASS_STRIDE + t for p in range(passes) for t in self.split(name)]

    @staticmethod
    def task_id_of(seed: int) -> int:
        return int(seed) % PASS_STRIDE

    def make(self, task_id: int) -> "CustomTask":
        e = self.examples[int(task_id)]
        return (CustomStreamTask if e.get("frames") else CustomTask)(self, int(task_id))


@lru_cache(maxsize=64)
def _family(root: str) -> Family:
    return Family(Path(root))


def family(name: str) -> Family:
    """The family behind a registry name ``custom:<directory>`` (read once per process)."""
    return _family(str(Path(str(name).split(":", 1)[1]).resolve()))


class CustomTask:
    """One example: one image (or frame stream), one question, one reference answer. Same interface as BabyVisionTask."""

    def __init__(self, fam: Family, task_id: int):
        self.family = fam
        self.name = fam.name
        self.task_id = int(task_id)
        self._e = fam.examples[self.task_id]
        self.subtype = str(self._e.get("type") or "default")
        self.question = _Question(str(self._e["question"]), fam.title, self.subtype)
        self._truth = str(self._e["answer"])                       # host-side only; never sent anywhere
        self.memory_images = fam.memory_images
        self.memory_pixels = fam.memory_pixels

    @property
    def text(self) -> str:
        return f"{self.question.question}\n\nGive your final answer in \\boxed{{}}."

    def _path(self, rel: str) -> Path:
        return (self.family.root / rel).resolve()

    def image(self):
        from PIL import Image
        return Image.open(self._path(self._e["image"])).convert("RGB")

    def image_bytes(self) -> tuple[bytes, str]:
        buf = io.BytesIO()
        self.image().save(buf, format="PNG")
        return buf.getvalue(), "image/png"

    def swap(self) -> "CustomTask":
        """The evidence twin's other example: the next one of the same type (by id, wrapping), else the next one."""
        same = [i for i, e in enumerate(self.family.examples)
                if str(e.get("type") or "default") == self.subtype and i != self.task_id
                and bool(e.get("frames")) == bool(self._e.get("frames"))]
        pool = same or [i for i in range(len(self.family.examples)) if i != self.task_id] or [self.task_id]
        other = next((i for i in pool if i > self.task_id), pool[0])
        return self.family.make(other)

    @staticmethod
    def extract(final_text: str | None) -> str | None:
        if not final_text:
            return None
        m = BOXED.findall(final_text)
        return m[-1].replace("\\text{", "").replace("}", "").strip() if m else None

    def exact(self, extracted: str | None) -> bool:
        return extracted is not None and _norm(extracted) == _norm(self._truth)

    def judge(self, extracted: str | None, api_key: str | None = None, retries: int = 2) -> dict:
        """``exact`` families: the verdict is the exact match. ``judge`` families: the judge model's verdict; a judge
        that cannot be reached (or is not configured) is recorded as such, never as wrong."""
        if self.family.answer_mode != "judge":
            return {"judged": True, "llm_judge_result": self.exact(extracted)}
        import os
        from inner.runtime.llm import LLMError, chat
        model = os.environ.get("EVH_JUDGE", "")
        if not model:
            return {"judged": False, "judge_error": "no judge model (EVH_JUDGE)", "llm_judge_result": False}
        extra = f"Grading notes: {self.family.judge_instructions}\n\n" if self.family.judge_instructions else ""
        prompt = JUDGE_PROMPT.format(question=self.question.question, reference=self._truth, answer=extracted,
                                     instructions=extra)
        try:
            reply = chat(model, [{"role": "user", "content": prompt}], max_tokens=16, retries=retries, label="judge")
        except LLMError as exc:
            return {"judged": False, "judge_error": str(exc)[:200], "llm_judge_result": False}
        word = (reply.get("content") or "").strip().lower()
        return {"judged": True, "llm_judge_result": word.startswith("correct"), "judge_reply": word[:40]}


class CustomStreamTask(CustomTask):
    """An example whose input is a frame stream: ``frames()`` go to the harness, the executor sees the last frame."""

    def frames(self) -> list:
        from PIL import Image
        return [Image.open(self._path(p)).convert("RGB") for p in self._e["frames"]]

    def image(self):
        return self.frames()[-1]

    @property
    def text(self) -> str:
        n = len(self._e["frames"])
        return (f"{self.question.question}\n\nThe frames of this sequence (1 to {n}) were streamed to your harness one at "
                f"a time; the image attached here is the LAST frame ({n}). Give your final answer in \\boxed{{}}.")


def write_family(root: str | Path, *, name: str, description: str, examples: Iterable[dict], answer: str = "exact",
                 judge_instructions: str = "", memory_images: int | None = None,
                 memory_pixels: int | None = None) -> str:
    """Create a family directory from a task description and examples; returns its registry name.

    Each example is a dict with "question" and "answer", and either "image" (a path or a PIL image) or "frames" (a list
    of paths or PIL images); optional "type" and "split" ("test" keeps it out of the loop). Images are copied into
    ``<root>/images`` so the family is self-contained."""
    from PIL import Image
    root = Path(root).resolve()
    (root / "images").mkdir(parents=True, exist_ok=True)
    if answer not in ("exact", "judge"):
        raise ValueError("answer must be 'exact' or 'judge'")

    def keep(img: Any, stem: str) -> str:
        dest = root / "images" / f"{stem}.png"
        if isinstance(img, Image.Image):
            img.convert("RGB").save(dest)
        else:
            src = Path(img)
            if not src.is_file():
                raise FileNotFoundError(src)
            dest = root / "images" / f"{stem}{src.suffix.lower() or '.png'}"
            shutil.copyfile(src, dest)
        return str(dest.relative_to(root))

    lines = []
    for i, e in enumerate(examples):
        if "question" not in e or "answer" not in e or not ("image" in e or "frames" in e):
            raise ValueError(f"example {i}: needs 'question', 'answer' and 'image' or 'frames'")
        rec = {"question": str(e["question"]), "answer": str(e["answer"])}
        if e.get("frames"):
            rec["frames"] = [keep(f, f"q{i:04d}_f{k:02d}") for k, f in enumerate(e["frames"])]
        else:
            rec["image"] = keep(e["image"], f"q{i:04d}")
        for key in ("type", "split"):
            if e.get(key):
                rec[key] = str(e[key])
        lines.append(json.dumps(rec))
    (root / "examples.jsonl").write_text("\n".join(lines) + "\n")
    (root / "task.json").write_text(json.dumps({"name": name, "description": description, "answer": answer,
                                                "judge_instructions": judge_instructions,
                                                "memory_images": memory_images, "memory_pixels": memory_pixels}, indent=1))
    _family.cache_clear()
    return "custom:" + str(root)
