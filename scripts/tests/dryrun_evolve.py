"""End-to-end dry run of the evolve loop with no API: a scripted proposer, novelty judge and executor; rollouts run
in-process. It drives one full round of the newest configuration on a task family - brainstorm, MMR / exploit /
lineage picks, proposals, validation, the code audit, evaluation, the targeted gate with confirmation passes, the
crossover, the archive, structure cards - so that integration bugs surface before any budget is spent.

    python scripts/tests/dryrun_evolve.py custom        # a synthetic 8-question family (what the tests run)
    python scripts/tests/dryrun_evolve.py framestream   # also glyphstream; babyvision with its dataset set up
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("EVH_GATE_UNIT", "question")
os.environ.setdefault("EVH_TWIN_MODE", "swap")
# scripted models: distinct names, so the fakes can tell the proposer's calls from the executor's
os.environ.setdefault("EVH_EXECUTOR", "fake-executor")
os.environ.setdefault("EVH_PROPOSER", "fake-proposer")

import inner.runtime.llm as llm  # noqa: E402
from inner.runtime import qa  # noqa: E402
from inner.runtime.pool import rollout_job  # noqa: E402
from inner.tasks import custom  # noqa: E402
from outer.proposing import propose  # noqa: E402
from outer.rounds import evolve as rounds  # noqa: E402

SPLITS = {"framestream": ("fs_gate", "fs_feedback"), "glyphstream": ("gs_gate", "gs_feedback"),
          "babyvision": ("dev_gate", "dev_feedback"), "custom": ("gate", "feedback")}
KEEP = '''
def on_frame(ctx, t, n):
    if t in (1, 4, 7):
        ctx.memory_save("f" + str(t), ctx.observation(), "frame " + str(t))
    return None

def on_start(ctx):
    for k in ctx.memory_keys():
        img, note = ctx.memory_load(k["key"])
        if img is not None:
            ctx.show(img, caption=note)
    return "kept: " + ", ".join(k["key"] for k in ctx.memory_keys())
'''
CTX = '''
def before_model(ctx, view):
    imgs = [i for i in view.images() if not i["evicted"]]
    if len(imgs) > 2:
        view.drop(imgs[0]["id"])
    view.add_note("context: " + str(len(imgs)) + " image messages")
    return None
'''
counter = {"proposal": 0}


def fake_chat(model, messages, tools=None, **kw):
    text = json.dumps(messages)[-6000:]
    label = kw.get("label", "")
    if "For this call only, do NOT write a harness" in json.dumps(messages):
        dims = [{"dimension": f"dimension {i}", "weakness": "w", "mechanism": "m", "difference": "d", "parent": "incumbent",
                 "parts": [["on_frame", "memory"], ["before_model"], ["prompt"], ["skill"], ["invoked-tool"], ["sub-agent"],
                           ["on_start"], ["memory"]][i]} for i in range(8)]
        return {"content": "```json\n" + json.dumps({"dimensions": dims}) + "\n```"}
    if "You judge a candidate harness" in text or "You judge a candidate harness" in json.dumps(messages)[:3000]:
        return {"content": '```json\n{"judgements": [{"id": "x", "mechanism": "keeps key frames", "closest_known": "none", '
                           '"novelty": 2, "hardcoded": false, "hardcoded_reason": ""}]}\n```'}
    if model == llm.PROPOSER and " t" not in label:
        counter["proposal"] += 1
        k = counter["proposal"]
        spec = {"name": f"dry_candidate_{k}", "rationale": "dry run candidate " * 5,
                "system_prompt": "You answer one question about a sequence of frames; frames kept by the harness are shown. " * 2,
                "middlewares": [{"name": "keep", "description": "keeps frames", "code": KEEP}]
                + ([{"name": "ctxm", "description": "context manager", "code": CTX}] if k % 2 else []),
                "params": {"max_iterations": 3}}
        return {"content": "```json\n" + json.dumps(spec) + "\n```"}
    return {"content": "\\boxed{left}"}


def synthetic_family(root: Path) -> str:
    """Eight left/right questions over two pictures each: enough for a gate, a feedback half and a swap twin."""
    from PIL import Image, ImageDraw
    examples = []
    for i in range(8):
        im = Image.new("RGB", (200, 120), (230, 230, 230))
        x = 30 if i % 2 else 150
        ImageDraw.Draw(im).rectangle([x, 40, x + 20, 60], fill=(40, 40, 200))
        examples.append({"question": "Is the blue square on the left or on the right? Answer left or right.",
                         "answer": "left" if i % 2 else "right", "image": im, "type": "side" if i < 6 else "other"})
    return custom.write_family(root, name="synthetic-sides", description="Say on which side a square is.",
                               examples=examples)


def install_fakes() -> None:
    """The scripted models, and rollouts run in this process (so the fakes reach them)."""
    for mod in (llm, qa, propose):
        mod.chat = fake_chat
    qa.api_key = lambda: "x"
    rounds._pool_run_rollouts = lambda jobs, parallel: [rollout_job(j) for j in jobs]


def dry_run(task: str, out: Path, rounds_n: int = 1, proposals: int = 5) -> dict:
    """One round of the full loop on ``task`` (a family name, or "custom" for the synthetic family) with fakes."""
    install_fakes()
    kind = "custom" if task == "custom" else task
    if task == "custom":
        task = synthetic_family(out / "family")
    if kind == "babyvision":
        # BabyVision scores with an LLM judge over the network; the dry run judges by exact match instead
        from inner.tasks.babyvision import BabyVisionTask
        BabyVisionTask.judge = lambda self, extracted, api_key=None, retries=0: {"judged": True,
                                                                                 "llm_judge_result": self.exact(extracted)}
    gate, feedback = SPLITS[kind]
    return rounds.evolve(task, out=out / "run", seed_pkg=ROOT / "src/inner/harness", rounds=rounds_n,
                         proposals=proposals, evals=20, parallel=4, library_root=out / "library", qa_split=gate,
                         qa_passes=1, dimensions_mode=True, mmr=0.7, crossover=True, exploit=2, examples_per_type=1,
                         other_parents=2, feedback_split=feedback, feedback_passes=1, novelty=True, targeted=True,
                         log=lambda m: None)


def main():
    task = sys.argv[1] if len(sys.argv) > 1 else "custom"
    out = Path(tempfile.mkdtemp(prefix=f"evh_dryrun_{task}_"))
    try:
        state = dry_run(task, out)
        arch = state.get("archive", [])
        print(f"dry run on {task}: round {state['round']} done; archive {len(arch)} entries; "
              f"accepted {[a['name'] for a in state['accepted']]}")
        for a in arch:
            print(f"  {a['id']} {a['name']}: types {a['types']} | novelty {a.get('novelty')} | {str(a.get('usage'))[:150]}")
        print("structure cards:", len(list((out / "run").glob("r1_*/STRUCTURE.md"))))
    finally:
        shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    main()
