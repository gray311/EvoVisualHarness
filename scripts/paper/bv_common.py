"""What every Table 4 row shares, whatever system produced its answers: the questions, the scoring, the record format.

An external baseline (PyVision, GEPA, Meta-Harness, ViewCraft, VisualEvolve, Claude Code, OpenCode) is run by its own
code; its adapter only has to produce, for each (question, pass), the final reply text. ``score`` turns that text into
a verdict exactly as our runtime does (BabyVision's answer extraction, exact match, and the official LLM judge; an exact
match is correct whatever the judge says), and ``write_measurement`` writes a file in the format of
``inner.cli.run_harness`` so that ``babyvision_table4.py summary`` reads every row the same way.

    from bv_common import questions, score, write_measurement
    for q in questions("paper_heldout", passes=3):
        text = my_system(q["image_path"], q["text"])          # the baseline's final reply
        records.append(score(q, text, calls=n_model_calls))
    write_measurement("pyvision_heldout", records, system="PyVision", split="paper_heldout", passes=3)

A baseline that runs in its own environment (and, when it executes code its model writes, without access to this
repository, the answers or the keys) goes through a stage directory instead: ``export`` writes the questions and images
there, the baseline writes its replies to ``<stage>/out.jsonl`` (seed, final_text, model_calls, error, extra), and
``collect`` scores them and writes the measurement.
"""
from __future__ import annotations

import json
import os
import shutil
import statistics as st
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(os.environ.get("EVH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(Path(os.environ.get("EVH_SRC") or REPO / "src")))
OUT = Path(os.environ.get("RUN_ROOT") or REPO / "runs") / os.environ.get("EVH_CAMPAIGN", "paper_bv") / "measurements"


def questions(split: str, passes: int = 1) -> list[dict]:
    """One entry per (question, pass): seed (pass * 10000 + task_id), task_id, subtype, the official question text (with
    the \\boxed{} instruction) and the image file. Selection: paper_selection (14); held-out: paper_heldout (25)."""
    from inner.tasks import babyvision
    out = []
    for seed in babyvision.seeds_for(split, passes):
        t = babyvision.BabyVisionTask(babyvision.task_id_of(seed))
        out.append({"seed": seed, "pass": seed // babyvision.PASS_STRIDE, "task_id": t.task_id, "subtype": t.subtype,
                    "text": t.text, "image_path": str(t.question.image)})
    return out


def score(q: dict, final_text: str | None, *, calls: int = 0, error: str | None = None, extra: dict | None = None) -> dict:
    """The verdict on one reply, as our runtime gives it. ``error`` marks a rollout that failed on transport: it is kept,
    marked crashed, and never scored."""
    from inner.runtime.llm import api_key
    from inner.tasks import babyvision
    t = babyvision.BabyVisionTask(q["task_id"])
    rec = {**(extra or {}), "seed": q["seed"], "pass": q["pass"], "task_id": q["task_id"], "subtype": q["subtype"],
           "task": "babyvision", "final_text": final_text, "model_calls": calls, "crashed": bool(error), "error": error}
    if error:
        rec["best_score"] = 0.0
        return rec
    answer = t.extract(final_text)
    rec["answer"], rec["exact"] = answer, bool(t.exact(answer))
    verdict = ({"judged": True, "llm_judge_result": False, "judge_note": "no extractable answer"} if answer is None
               else t.judge(answer, api_key()))
    rec.update({k: v for k, v in verdict.items() if k != "judge_reply"})
    rec["best_score"] = 1.0 if (rec["exact"] or (verdict.get("judged") and verdict.get("llm_judge_result"))) else 0.0
    return rec


def write_measurement(tag: str, records: list[dict], *, system: str, split: str, passes: int,
                      blank_visual: bool = False, meta: dict | None = None) -> Path:
    """Write ``<campaign>/measurements/<tag>.json`` in run_harness's format (``rollouts`` + summary fields)."""
    from inner.runtime.llm import EXECUTOR, effort_for
    ok = [r for r in records if not r.get("crashed")]
    scores = [r["best_score"] for r in ok]
    summary = {"harness": system, "task": "babyvision", "split": split, "passes": passes, "executor": EXECUTOR,
               "effort": effort_for(EXECUTOR), "blank_visual": blank_visual, "n": len(records), "n_ok": len(ok),
               "mean": st.mean(scores) if scores else None, "written": time.strftime("%F %T"), **(meta or {}),
               "rollouts": records}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{tag}.json"
    path.write_text(json.dumps(summary, indent=1))
    return path


def export(split: str, passes: int, stage: Path, *, twin: str | None = None) -> list[dict]:
    """The questions of a split for a baseline run elsewhere: ``<stage>/questions.jsonl`` (seed, pass, task_id, subtype,
    the official text, ``image``: a file under ``<stage>/images``) and ``<stage>/stage.json``. Under the evidence twin
    "swap" each entry also names ``swap_image``: the other question's image that EVH's twin shows (``qa.swap_image``),
    resized to this one's. No answer is written."""
    from PIL import Image
    stage = Path(stage)
    (stage / "images").mkdir(parents=True, exist_ok=True)
    out = []
    for q in questions(split, passes):
        src = Path(q["image_path"])
        image = f"images/{q['task_id']}{src.suffix}"
        if not (stage / image).exists():
            shutil.copyfile(src, stage / image)
        row = {k: q[k] for k in ("seed", "pass", "task_id", "subtype", "text")} | {"image": image}
        if twin == "swap":
            from inner.runtime.qa import swap_image
            from inner.tasks.babyvision import BabyVisionTask
            row["swap_image"] = f"images/swap_{q['task_id']}.png"
            if not (stage / row["swap_image"]).exists():
                size = Image.open(src).size
                swap_image(BabyVisionTask(q["task_id"])).convert("RGB").resize(size).save(stage / row["swap_image"])
        out.append(row)
    (stage / "questions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    (stage / "stage.json").write_text(json.dumps({"split": split, "passes": passes, "twin": twin}, indent=1))
    return out


def collect(stage: Path, tag: str, *, system: str, meta: dict | None = None, parallel: int = 8) -> Path:
    """Score the replies in ``<stage>/out.jsonl`` (the last line of a seed wins) and write the measurement ``tag``. A
    question without a reply is kept as crashed, like a transport failure."""
    stage = Path(stage)
    spec = json.loads((stage / "stage.json").read_text())
    qs = [json.loads(line) for line in (stage / "questions.jsonl").read_text().splitlines()]
    replies = {}
    if (stage / "out.jsonl").exists():
        for line in (stage / "out.jsonl").read_text().splitlines():
            if line.strip():
                o = json.loads(line)
                replies[o["seed"]] = o

    def one(q: dict) -> dict:
        o = replies.get(q["seed"])
        if o is None:
            return score(q, None, error="no reply")
        return score(q, o.get("final_text"), calls=o.get("model_calls", 0), error=o.get("error"),
                     extra=o.get("extra"))

    with ThreadPoolExecutor(parallel) as pool:
        records = list(pool.map(one, qs))
    return write_measurement(tag, records, system=system, split=spec["split"], passes=spec["passes"],
                             blank_visual=bool(spec.get("twin")), meta={"twin_mode": spec.get("twin"), **(meta or {})})
