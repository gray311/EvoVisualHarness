"""BabyVision: one image, one question, one final answer.

The dataset, the official question text, the answer extraction (``\\boxed{}``), the exact match and the official LLM
judge are BabyVision's own, through VISTA's pinned copy of the benchmark (``config/dataset/sources.json``; built by
``scripts/setup/setup_dataset.py``), unchanged.

Splits (``split(name)``):
    paper_selection / paper_heldout / paper_all   VISTA's 39 Visual Tracking questions (Maze, Connect the lines), split
                                                  14 / 25 - the paper's protocol
    selection / heldout / all                     all 83 Visual Tracking questions, split once, stratified by subtype
    full_selection / full_heldout / full_all      the whole benchmark (388 questions, 22 subtypes)
    dev_feedback / dev_gate / dev_test            a development pool: questions the proposer studies (feedback), questions
                                                  the gate decides on and the proposer never sees one by one (gate), and
                                                  everything else (test)

Rollout labels ("seeds") encode the question and the pass: seed = pass * 10000 + task_id.
"""
from __future__ import annotations

import io
import os
import random
import sys
import time
from functools import lru_cache
from pathlib import Path

REPO = Path(os.environ.get("EVH_ROOT") or Path(__file__).resolve().parents[3])
VISTA_ROOT = Path(os.environ.get("EVH_VISTA_ROOT") or REPO / ".deps" / "VISTA")        # pinned VISTA checkout
sys.path.insert(0, str(VISTA_ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", os.environ.get("TMPDIR", "/tmp") + "/mpl")
try:
    from vista.benchmarks.babyvision.dataset import TASK_SETS, load_dataset
    from vista.benchmarks.babyvision.official import extract_boxed_answer, question_text
    from vista.benchmarks.babyvision.scoring import exact_match, judge_answer, openai_chat
except ImportError as exc:                                  # pragma: no cover - depends on the site setup
    raise ImportError(f"BabyVision needs the pinned VISTA checkout at {VISTA_ROOT} (run "
                      "`python3 scripts/setup/setup_dataset.py --babyvision`, or set EVH_VISTA_ROOT)") from exc

ROOT = Path(os.environ.get("EVH_BABYVISION_ROOT") or VISTA_ROOT / "local" / "BabyVision")   # the benchmark checkout
SUBTYPES = TASK_SETS["visual-tracking"]
PAPER_SUBTYPES = ("Maze", "Connect the lines")
SELECTION_FRACTION = 0.36            # 30 of 83 questions
SPLIT_SEED = 20261105
# the official LLM judge (BabyVision's run_inference.sh names it); served at EVH_JUDGE_BASE, else EVH_API_BASE
JUDGE_MODEL = os.environ.get("EVH_JUDGE", "")
JUDGE_URL = (os.environ.get("EVH_JUDGE_BASE") or os.environ.get("EVH_API_BASE") or "https://api.openai.com/v1").rstrip("/")
PASS_STRIDE = 10000


@lru_cache(maxsize=1)
def dataset():
    return load_dataset(ROOT)


FULL_PER_SUBTYPE = 3                 # full benchmark: 3 selection questions per subtype, 66 in all


@lru_cache(maxsize=16)
def split(name: str) -> tuple[int, ...]:
    """Deterministic stratified split of the Visual Tracking questions; `full_*` - of the whole benchmark."""
    ds = dataset()
    if name.startswith("full_"):
        return _full_split(name)
    if name.startswith("dev_"):
        return _dev_split(name)
    by: dict[str, list[int]] = {}
    for q in ds.questions:
        if q.subtype in SUBTYPES:
            by.setdefault(q.subtype, []).append(q.task_id)
    rng = random.Random(SPLIT_SEED)
    selection, heldout = [], []
    for subtype in sorted(by):
        ids = sorted(by[subtype])
        rng.shuffle(ids)
        k = max(1, round(SELECTION_FRACTION * len(ids)))
        selection += ids[:k]
        heldout += ids[k:]
    # "paper_*": the same split restricted to the VISTA paper's 39 questions (Maze, Connect the lines)
    if name.startswith("paper_"):
        ds_sub = {q.task_id: q.subtype for q in ds.questions}
        return tuple(t for t in split(name[len("paper_"):]) if ds_sub[t] in PAPER_SUBTYPES)
    if name == "selection":
        return tuple(sorted(selection))
    if name == "heldout":
        return tuple(sorted(heldout))
    if name == "all":
        return tuple(sorted(selection + heldout))
    raise ValueError(f"unknown split {name!r}")


def _full_split(name: str) -> tuple[int, ...]:
    """The whole benchmark (388 questions, 22 subtypes in 4 categories). Selection: FULL_PER_SUBTYPE questions
    per subtype; for the Visual Tracking subtypes they are drawn from the Visual Tracking selection split, so that
    no Visual Tracking held-out question becomes a selection question. Held-out: everything outside both selections."""
    ds = dataset()
    vt_sel = set(split("selection"))
    by: dict[str, list[int]] = {}
    for q in ds.questions:
        by.setdefault(q.subtype, []).append(q.task_id)
    rng = random.Random(SPLIT_SEED + 1)
    selection = []
    for subtype in sorted(by):
        pool = sorted(t for t in by[subtype] if (t in vt_sel) or subtype not in SUBTYPES)
        rng.shuffle(pool)
        selection += pool[:FULL_PER_SUBTYPE]
    seen = set(selection) | vt_sel
    if name == "full_selection":
        return tuple(sorted(selection))
    if name == "full_heldout":
        return tuple(sorted(q.task_id for q in ds.questions if q.task_id not in seen))
    if name == "full_all":
        return tuple(sorted(q.task_id for q in ds.questions))
    raise ValueError(f"unknown split {name!r}")


def _dev_split(name: str) -> tuple[int, ...]:
    """A development pool across all question types, kept apart from the test set.

    feedback - what the proposer may study question by question: 2 per type outside VISTA's 39, plus 3 of the 14
               paper selection questions of each paper subtype (Maze, Connect the lines);
    gate     - what acceptance is decided on, never shown question by question: min(8, n - 4) per type outside VISTA's
               39 (large enough to judge a component that acts on one type), plus the other 4 paper selection questions
               of each paper subtype;
    test     - everything no loop has used: the rest outside VISTA's 39, and VISTA's 25 held-out questions."""
    ds = dataset()
    paper, psel = set(split("paper_all")), sorted(split("paper_selection"))
    sub = {q.task_id: q.subtype for q in ds.questions}
    rng = random.Random(SPLIT_SEED + 8)
    by: dict[str, list[int]] = {}
    for q in ds.questions:
        if q.task_id not in paper:
            by.setdefault(q.subtype, []).append(q.task_id)
    feedback, gate = [], []
    for subtype in sorted(by):
        ids = sorted(by[subtype])
        rng.shuffle(ids)
        feedback += ids[:2]
        gate += ids[2:2 + min(8, len(ids) - 4)]
    for subtype in PAPER_SUBTYPES:
        ids = sorted(t for t in psel if sub[t] == subtype)
        rng.shuffle(ids)
        feedback += ids[:3]
        gate += ids[3:]
    used = set(feedback) | set(gate) | set(psel)
    if name == "dev_feedback":
        return tuple(sorted(feedback))
    if name == "dev_gate":
        return tuple(sorted(gate))
    if name == "dev_test":
        return tuple(sorted(t for t in sub if t not in used))
    raise ValueError(f"unknown split {name!r}")


def seeds_for(name: str, passes: int = 1) -> list[int]:
    return [p * PASS_STRIDE + t for p in range(passes) for t in split(name)]


def task_id_of(seed: int) -> int:
    return int(seed) % PASS_STRIDE


class BabyVisionTask:
    """One question (any of the benchmark's 388). `name` is the family name, so result files group by benchmark."""

    name = "babyvision"

    def __init__(self, task_id: int):
        ds = dataset()
        self.question = ds.question(int(task_id))
        self.task_id = int(task_id)
        self.subtype = self.question.subtype
        self._truth = ds.answers[self.question.task_id]       # host-side only; never sent anywhere

    # ---- what the executor sees ----------------------------------------------------------------
    @property
    def text(self) -> str:
        """The official question text, with the official \\boxed{} instruction."""
        return question_text(self.question)

    def image_bytes(self) -> tuple[bytes, str]:
        from PIL import Image
        data = self.question.image.read_bytes()
        with Image.open(io.BytesIO(data)) as im:
            mime = Image.MIME.get(im.format or "", "image/png")
        return data, mime

    def image(self):
        from PIL import Image
        return Image.open(self.question.image).convert("RGB")

    # ---- scoring (host side) -------------------------------------------------------------------
    @staticmethod
    def extract(final_text: str | None) -> str | None:
        return extract_boxed_answer(final_text)

    def exact(self, extracted: str | None) -> bool:
        return exact_match(extracted, self._truth, answer_type=self.question.answer_type)

    def judge(self, extracted: str | None, api_key: str, retries: int = 4) -> dict:
        """The official verdict. A judge that cannot be reached (or is not configured: EVH_JUDGE) is recorded as such,
        never as wrong; the score then rests on the exact match."""
        if not JUDGE_MODEL:
            return {"judged": False, "judge_error": "no judge model (EVH_JUDGE)", "llm_judge_result": False}
        complete = openai_chat(JUDGE_URL, api_key, JUDGE_MODEL, timeout=300.0)
        last = ""
        for attempt in range(retries + 1):
            try:
                v = judge_answer(complete, question=self.text, ground_truth=self._truth, extracted=extracted)
                return {"judged": True, **v}
            except Exception as exc:          # transport / HTTP errors: retry, then report
                last = f"{type(exc).__name__}: {exc}"[:200]
                time.sleep(min(60.0, 5.0 * 2 ** attempt))
        return {"judged": False, "judge_error": last, "llm_judge_result": False}
