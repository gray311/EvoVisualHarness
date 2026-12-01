"""What does the executor actually receive from a harness? Runs real harness code on real questions with a fake model
(no API): the generated hooks, tools, memory and frame stream all run for real; the model's replies are canned. Prints
every message of the first executor request - role, text, images with their sizes - plus the hook events, memory
operations and sub-agent requests, and saves the images the executor receives to runs/inspect/<harness>/.

    python scripts/tools/inspect_harness.py <package> <task> <task_id> [<task_id> ...]
    python scripts/tools/inspect_harness.py --run runs/<campaign>/<run> <task> <task_id> [...]   one line per candidate:
        hook errors, extra images the executor receives, sub-agent calls, memory operations
"""
import base64
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image  # noqa: E402

from inner.runtime import qa  # noqa: E402
from inner.runtime.runner import load_harness  # noqa: E402
from inner.tasks import registry  # noqa: E402

REQUESTS: list = []


def fake_chat(model, messages, tools=None, **kw):
    REQUESTS.append({"label": kw.get("label", ""), "messages": json.loads(json.dumps(messages)),
                     "tools": [t["function"]["name"] for t in tools or []]})
    if " sub:" in kw.get("label", ""):
        return {"content": "SUBAGENT-REPLY (canned)"}
    return {"content": "canned answer \\boxed{1}"}


def parts(m):
    c = m.get("content")
    if isinstance(c, str):
        return c, []
    text = " ".join(p.get("text", "") for p in c or [] if isinstance(p, dict) and p.get("type") == "text")
    imgs = []
    for p in c or []:
        if isinstance(p, dict) and p.get("type") == "image_url":
            url = p["image_url"]["url"]
            imgs.append(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))))
    return text, imgs


def run_table(run: Path, task_name: str, ids: list[int]):
    qa.chat = fake_chat
    qa.api_key = lambda: "x"
    for d in sorted(p for p in run.glob("r*_*") if (p / "agent.yaml").exists()):
        try:
            h = load_harness(d)
        except Exception as exc:          # a package validation rejected (e.g. it fails the static gate)
            print(f"{d.name[:52]:52s} does not load (rejected at validation): {type(exc).__name__}: {str(exc)[:80]}")
            continue
        errs, n, imgs, subs, mem, first, dark = 0, 0, [], 0, [0, 0], "", 0
        for tid in ids:
            REQUESTS.clear()
            task = registry.make(task_name, tid)
            task.judge = lambda extracted, api_key=None, retries=0: {"judged": True, "llm_judge_result": False}
            rec = qa.run_qa(h, task, seed=tid)
            bad = [e for e in rec["middleware_events"] if e.get("error")]
            errs += len(bad)
            first = first or (f"{bad[0]['hook']}: {str(bad[0]['error']).strip().splitlines()[-1][:120]}" if bad else "")
            n += len(rec["middleware_events"])
            ex = [r for r in REQUESTS if " sub:" not in r["label"]]
            subs += len(REQUESTS) - len(ex)
            imgs.append(sum(len(parts(m)[1]) for m in ex[0]["messages"]) - 1 if ex else -1)
            # an image that is (almost) all black: e.g. a bool mask or a 0-1 float array passed to ctx.to_image
            dark += sum(1 for m in (ex[0]["messages"][2:] if ex else []) for im in parts(m)[1]
                        if max(im.convert("L").getextrema()) < 8)
            mo = rec.get("memory_ops") or {}
            mem[0] += mo.get("saves", 0)
            mem[1] += mo.get("loads", 0)
        print(f"{d.name[:52]:52s} hook errors {errs:3d}/{n:<4d} extra images/q {imgs} sub-agent calls {subs:3d} "
              f"memory saves/loads {mem[0]}/{mem[1]} near-black images {dark}"
              + (f"\n{'':52s} first error - {first}" if first else ""), flush=True)


def main():
    if sys.argv[1] == "--run":
        return run_table(Path(sys.argv[2]), sys.argv[3], [int(x) for x in sys.argv[4:]])
    pkg, task_name, ids = Path(sys.argv[1]), sys.argv[2], [int(x) for x in sys.argv[3:]]
    qa.chat = fake_chat
    qa.api_key = lambda: "x"
    h = load_harness(pkg)
    out = ROOT / "runs" / "inspect" / pkg.name
    out.mkdir(parents=True, exist_ok=True)
    for tid in ids:
        REQUESTS.clear()
        task = registry.make(task_name, tid)
        task.judge = lambda extracted, api_key=None, retries=0: {"judged": True, "llm_judge_result": False}
        rec = qa.run_qa(h, task, seed=tid)
        ex = [r for r in REQUESTS if " sub:" not in r["label"]]
        subs = [r for r in REQUESTS if " sub:" in r["label"]]
        print(f"\n===== {pkg.name} | {task_name} q{tid} ({task.subtype}) | executor requests {len(ex)}, sub-agent requests "
              f"{len(subs)} | memory {rec.get('memory_ops')} | frames streamed {rec.get('frames_streamed')}")
        print("question:", task.question.question[:200])
        for e in rec.get("middleware_events") or []:
            print(f"  hook {e.get('hook')}: said {str(e.get('said') or '')[:160]!r} images {e.get('images')} "
                  f"sub-agents {e.get('subagent_calls', 0)}{' ERROR ' + str(e.get('error'))[:200] if e.get('error') else ''}")
        if not ex:
            continue
        for i, m in enumerate(ex[0]["messages"]):
            text, imgs = parts(m)
            sizes = [f"{im.size[0]}x{im.size[1]}" for im in imgs]
            print(f"  [{i}] {m.get('role')}: {len(text)} chars, {len(imgs)} image(s) {sizes}")
            if m.get("role") != "system":
                print("       " + text[:900].replace("\n", "\n       "))
            for j, im in enumerate(imgs):
                im.save(out / f"q{tid}_msg{i}_img{j}.png")
        for s in subs[:3]:
            text, imgs = parts(s["messages"][-1])
            print(f"  sub-agent request ({s['label']}): {len(imgs)} image(s); {text[:300]!r}")
    print(f"\nimages saved under {out}")


if __name__ == "__main__":
    main()
