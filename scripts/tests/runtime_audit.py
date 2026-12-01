"""Runtime audit: does every kind of harness part actually reach the model, in the right place?

A synthetic harness uses every part - an auto-run tool showing images, an executor-invoked tool, a skill, a
generated middleware with on_start / after_tool / before_answer, a sub-agent called by middleware and by the
executor, context hooks and visual memory when the runtime has them. A fake model records every request it
receives and plays a fixed script. Each check is PASS / FAIL; the script exits 1 on any failure.

The question-answering checks run on a small synthetic family (``inner.tasks.custom``) and the frame-stream checks on
FrameStream and GlyphStream, so the audit needs no dataset and no API.

    python scripts/tests/runtime_audit.py
"""
import base64
import io
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("EVH_SRC") or str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_audit")

from inner.runtime import qa  # noqa: E402
from inner.runtime.runner import load_harness  # noqa: E402
from inner.tasks import custom  # noqa: E402
from outer.compiling.materialize import materialize  # noqa: E402
from outer.genome.harness_spec import HarnessSpec  # noqa: E402

MW = '''
def on_start(ctx):
    reply = ctx.call_subagent("helper", "describe the image", attach_image=True)
    return "ONSTART-NOTE " + reply[:20]

def after_tool(ctx, name, result):
    return "AFTERTOOL-NOTE " + name

def before_answer(ctx, answer):
    if "VERIFIED" in answer:
        return None
    return "CHALLENGE-NOTE"
'''
SPEC = {
    "name": "audit_harness", "rationale": "runtime audit",
    "system_prompt": "AUDIT SYSTEM PROMPT",
    "custom_tools": [
        {"name": "auto_view", "description": "audit auto view", "input_schema": {"type": "object", "properties": {}},
         "code": "def run(ctx, args):\n    img = ctx.observation()\n    ctx.memory_save('overview', ctx.crop(img, (0, 0, 0.5, 0.5)), 'first view')\n"
                 "    ctx.show(ctx.crop(img, (0, 0, 0.5, 0.5)), caption='AUTOVIEW-CAPTION')\n"
                 "    ctx.show(img, caption='AUTOVIEW-2')\n    return 'AUTOVIEW-TEXT ' + str(ctx.image_size())\n"},
        {"name": "probe", "description": "audit probe", "selftest_args": {"x": 1},
         "input_schema": {"type": "object", "properties": {"x": {"type": "number"}}, "required": ["x"]},
         "code": "def run(ctx, args):\n    ctx.show(ctx.crop(ctx.observation(), (0, 0, 1, 1)), caption='PROBE-CAPTION')\n"
                 "    return 'PROBE-TEXT x=' + str(args.get('x'))\n"}],
    "skills": [{"name": "audit-skill", "description": "audit skill", "content": "SKILL-CONTENT-XYZ"}],
    "subagents": [{"name": "helper", "description": "audit helper", "system_prompt": "HELPER-SYS", "see_image": True}],
    "middlewares": [{"name": "auto_tool", "params": {"tool": "auto_view", "args": {}}},
                    {"name": "audit_mw", "description": "audit middleware", "code": MW}],
    "params": {"max_iterations": 8, "keep_images": 2},
}
CTX = '''
def before_model(ctx, view):
    if view.turn < 2:
        return None
    imgs = [i for i in view.images() if not i["evicted"]]
    if len(imgs) >= 2:
        view.drop(imgs[0]["id"])
        view.pin(imgs[-1]["id"])
    img, note = ctx.memory_load("overview")
    if img is not None:
        ctx.show(img, caption="RECALLED-FRAME " + note)
    view.add_note("CTXNOTE turn " + str(view.turn))
    return None
'''
SPEC["middlewares"].append({"name": "ctx_mw", "description": "audit context management", "code": CTX})
REQUESTS: list = []


def text_of(m) -> str:
    c = m.get("content")
    return c if isinstance(c, str) else " ".join(p.get("text", "") for p in c or [] if isinstance(p, dict))


def n_images(m) -> int:
    c = m.get("content")
    return 0 if isinstance(c, str) else sum(1 for p in c or [] if isinstance(p, dict) and p.get("type") == "image_url")


def fake_chat(model, messages, tools=None, **kw):
    label = kw.get("label", "")
    REQUESTS.append({"label": label, "messages": json.loads(json.dumps(messages)), "tools": [t["function"]["name"] for t in tools or []]})
    if " sub:" in label:
        return {"content": "HELPER-REPLY"}
    turn = sum(1 for r in REQUESTS if " sub:" not in r["label"])
    if turn == 1:
        return {"content": "looking", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "probe", "arguments": json.dumps({"x": 3})}},
            {"id": "c2", "type": "function", "function": {"name": "LoadSkill", "arguments": json.dumps({"name": "audit-skill"})}},
            {"id": "c3", "type": "function", "function": {"name": "ask_subagent", "arguments": json.dumps({"name": "helper", "request": "R"})}}]}
    if turn == 2:
        return {"content": "answer \\boxed{A}"}
    return {"content": "VERIFIED \\boxed{A}"}


_FAMILY = []


def audit_family() -> str:
    """A two-question synthetic family (same type, different pictures) for the question-answering checks."""
    if not _FAMILY:
        from PIL import Image, ImageDraw
        pics = []
        for k, colour in enumerate(((200, 40, 40), (40, 80, 200))):
            im = Image.new("RGB", (240, 180), (235, 235, 235))
            ImageDraw.Draw(im).ellipse([40 + 60 * k, 40, 120 + 60 * k, 120], fill=colour)
            pics.append(im)
        root = Path(tempfile.mkdtemp(prefix="evh_audit_"))
        _FAMILY.append(custom.write_family(root, name="audit", description="Which option is right?", examples=[
            {"question": "Which option is right? (A) or (B)", "answer": "A", "image": pics[0], "type": "t"},
            {"question": "Which option is right? (A) or (B)", "answer": "A", "image": pics[1], "type": "t"}]))
    return _FAMILY[0]


def run(blank=False, keep=2):
    REQUESTS.clear()
    spec = dict(SPEC, params={"max_iterations": 8, "keep_images": keep})
    with tempfile.TemporaryDirectory(dir="/tmp") as d:
        materialize(HarnessSpec.from_json(spec, family="qa"), Path(d) / "h", family="qa")
        h = load_harness(Path(d) / "h")
        t = custom.family(audit_family()).make(0)
        rec = qa.run_qa(h, t, seed=t.task_id, blank_visual=blank)
    return rec, list(REQUESTS)


def main():
    qa.chat = fake_chat
    qa.api_key = lambda: "x"
    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    rec, reqs = run()
    ex = [r for r in reqs if " sub:" not in r["label"]]
    subs = [r for r in reqs if " sub:" in r["label"]]
    first = ex[0]["messages"]
    check("system prompt is the harness's", first[0]["content"].strip() == "AUDIT SYSTEM PROMPT")
    check("question image in the first user message", n_images(first[1]) == 1)
    check("contract lists the tools and the skill", "probe" in text_of(first[1]) and "audit-skill" in text_of(first[1]))
    check("auto-run tool's text reaches turn 1", any("AUTOVIEW-TEXT" in text_of(m) for m in first))
    auto_imgs = [m for m in first if "[images returned by auto_view]" in text_of(m)]
    check("auto-run tool's 2 images reach turn 1, with captions", auto_imgs and n_images(auto_imgs[0]) == 2
          and "AUTOVIEW-CAPTION" in text_of(auto_imgs[0]))
    check("on_start note reaches turn 1", any("ONSTART-NOTE HELPER-REPLY" in text_of(m) for m in first))
    check("middleware's sub-agent got its own system prompt and the question image",
          subs and subs[0]["messages"][0]["content"].strip() == "HELPER-SYS" and n_images(subs[0]["messages"][1]) == 1)
    check("turn 1 offers probe, LoadSkill and ask_subagent", {"probe", "LoadSkill", "ask_subagent"} <= set(ex[0]["tools"]))
    second = ex[1]["messages"]
    tool_msgs = [m for m in second if m.get("role") == "tool"]
    check("invoked tool's result reaches turn 2", any("PROBE-TEXT x=3" in text_of(m) for m in tool_msgs))
    check("skill content reaches turn 2", any("SKILL-CONTENT-XYZ" in text_of(m) for m in tool_msgs))
    check("executor's sub-agent reply reaches turn 2", any("HELPER-REPLY" in text_of(m) for m in tool_msgs))
    probe_imgs = [m for m in second if "[images returned by" in text_of(m) and "probe" in text_of(m)]
    check("invoked tool's image reaches turn 2", probe_imgs and n_images(probe_imgs[-1]) >= 1 and "PROBE-CAPTION" in text_of(probe_imgs[-1]))
    check("after_tool note reaches turn 2", any("AFTERTOOL-NOTE probe" in text_of(m) for m in second))
    auto_in_2 = [m for m in second if "[images returned by auto_view]" in text_of(m)]
    check("keep_images 2: the older auto_view images are evicted at turn 2, the question image kept",
          auto_in_2 and n_images(auto_in_2[0]) == 0 and n_images(second[1]) == 1)
    check("before_answer challenge reaches turn 3", len(ex) >= 3 and any("CHALLENGE-NOTE" in text_of(m) for m in ex[2]["messages"]))
    check("the challenged answer is followed by the verified one", rec.get("answer") == "A" and rec.get("challenges") == 1)
    check("budget counts executor turns and sub-agent calls", rec.get("model_calls") == len(ex) + len(subs),
          f"{rec.get('model_calls')} vs {len(ex)} + {len(subs)}")
    check("rollout record keeps tool args and a transcript", any(c.get("args") for c in rec["calls"]) and rec.get("transcript"))
    check("before_model note reaches turn 2", any("CTXNOTE turn 2" in text_of(m) for m in second))
    rec_imgs = [m for m in second if "[images returned by ctx_mw]" in text_of(m)]
    check("a frame recalled from visual memory reaches turn 2", rec_imgs and n_images(rec_imgs[0]) == 1
          and "RECALLED-FRAME first view" in text_of(rec_imgs[0]))
    check("view.drop removed an image message before turn 2",
          any("removed from context by a context-management middleware" in text_of(m) for m in second))
    check("memory saves and loads are recorded", (rec.get("memory_ops") or {}).get("saves", 0) >= 1
          and (rec.get("memory_ops") or {}).get("loads", 0) >= 1, str(rec.get("memory_ops")))
    check("before_model events are recorded", any(e["hook"] == "before_model" for e in rec["middleware_events"]))
    check("the skill load is recorded with its name", any(c["tool"] == "LoadSkill" and "audit-skill" in str(c.get("args")) for c in rec["calls"]))

    # more than 12 images in one turn: the latest are delivered and the model is told
    def many_calls(model, messages, tools=None, **kw):
        REQUESTS.append({"label": kw.get("label", ""), "messages": json.loads(json.dumps(messages)), "tools": []})
        if " sub:" in kw.get("label", ""):
            return {"content": "HELPER-REPLY"}
        turn = sum(1 for r in REQUESTS if " sub:" not in r["label"])
        if turn == 1:
            return {"content": "", "tool_calls": [{"id": f"p{i}", "type": "function", "function": {
                "name": "probe", "arguments": json.dumps({"x": i})}} for i in range(15)]}
        return {"content": "VERIFIED \\boxed{A}"}
    qa.chat = many_calls
    recm, reqsm = run()
    qa.chat = fake_chat
    exm = [r for r in reqsm if " sub:" not in r["label"]]
    pm = [m for m in exm[1]["messages"] if "[images returned by" in text_of(m) and "probe" in text_of(m)]
    check("15 probe images in one turn: the latest 12 are delivered, with a note",
          pm and n_images(pm[-1]) == 12 and "were not attached" in text_of(pm[-1]) and recm.get("images_dropped_cap") == 3,
          str(recm.get("images_dropped_cap")))

    # keep_images 0: the newest images are still delivered
    rec0, reqs0 = run(keep=0)
    ex0 = [r for r in reqs0 if " sub:" not in r["label"]]
    a0 = [m for m in ex0[0]["messages"] if "[images returned by auto_view]" in text_of(m)]
    check("keep_images 0 still delivers the newest tool images", a0 and n_images(a0[0]) == 2)

    # evidence twin with swapped images: same question image to the executor, other pixels to the tools
    os.environ["EVH_TWIN_MODE"] = "swap"
    qa.TWIN_MODE = "swap"
    recb, reqsb = run(blank=True)
    exb = [r for r in reqsb if " sub:" not in r["label"]]
    qimg = lambda req: [p for p in req["messages"][1]["content"] if p.get("type") == "image_url"][0]["image_url"]["url"]
    timg = lambda req: [p for m in req["messages"] if "[images returned by auto_view]" in text_of(m)
                        for p in m["content"] if p.get("type") == "image_url"][1]["image_url"]["url"]
    check("twin: the executor still sees the true question image", qimg(exb[0]) == qimg(ex[0]))
    check("twin: the tools see a different image", timg(exb[0]) != timg(ex[0]))
    from PIL import Image
    im = Image.open(io.BytesIO(base64.b64decode(timg(exb[0]).split(",", 1)[1]))).convert("L")
    check("twin: the tool image is not black (undetectable)", sum(im.get_flattened_data()) if hasattr(im, 'get_flattened_data') else sum(im.getdata()) / (im.size[0] * im.size[1]) > 20)

    # frame-stream task: frames go to on_frame hooks with no model call; what they keep is what the model gets
    os.environ["EVH_TWIN_MODE"] = "black"
    qa.TWIN_MODE = "black"
    from inner.tasks.framestream import FrameStreamTask, split as fs_split
    STREAM_MW = """
import json
import numpy as np
def on_frame(ctx, t, n):
    arr = ctx.pixels(ctx.observation())[::2, ::2]
    h, w = arr.shape[0], arr.shape[1]
    img, note = ctx.memory_load("montage")
    grid = ctx.pixels(img) if img is not None else np.full((2 * h, 4 * w, 3), 255, dtype=np.uint8)
    r, c = (t - 1) // 4, (t - 1) % 4
    grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = arr
    ctx.memory_save("montage", ctx.to_image(grid), "frames so far: " + str(t))
    # full resolution, read back and size-checked every frame, as an evolved harness did (1280x480 > 1024 px)
    full = ctx.pixels(ctx.observation())
    fh, fw = full.shape[0], full.shape[1]
    big, ledger = ctx.memory_load("fullmontage")
    big = ctx.pixels(big) if big is not None else None
    if big is None or big.shape[0] != 2 * fh or big.shape[1] != 4 * fw:
        big = np.zeros((2 * fh, 4 * fw, 3), dtype=np.uint8)
    big[r * fh:(r + 1) * fh, c * fw:(c + 1) * fw] = full
    # a JSON ledger in the note, well over 1,000 characters by the end: it must survive every save and load whole
    led = json.loads(ledger) if ledger else {}
    led[str(t)] = {"t": t, "mean": float(full.mean()), "pad": "x" * 400}
    ctx.memory_save("fullmontage", ctx.to_image(big), json.dumps(led))
    if t <= 4:
        ctx.memory_save("frame" + str(t), ctx.observation(), "frame " + str(t))
    return None

def on_start(ctx):
    img, note = ctx.memory_load("montage")
    if img is not None:
        ctx.show(img, caption="STREAM-MONTAGE " + note)
    big, note2 = ctx.memory_load("fullmontage")
    led = json.loads(note2) if note2 else {}
    if big is not None:
        ctx.show(big, caption="FULL-MONTAGE full frames so far: " + str(len(led)))
    return ("STREAM-NOTE kept " + str(len(ctx.memory_keys())) + " entries; LEDGER-FRAMES " + str(sorted(int(k) for k in led))
            + " LONG-TAIL " + "z" * 5000)
"""
    fs_spec = {"name": "stream_audit", "rationale": "audit", "system_prompt": "AUDIT SYSTEM PROMPT",
               "middlewares": [{"name": "stream_mw", "description": "keeps a montage", "code": STREAM_MW}],
               "params": {"max_iterations": 4, "keep_images": 4}}
    def run_stream(blank=False):
        REQUESTS.clear()
        with tempfile.TemporaryDirectory(dir="/tmp") as d:
            materialize(HarnessSpec.from_json(fs_spec, family="qa"), Path(d) / "h", family="qa")
            h = load_harness(Path(d) / "h")
            t = FrameStreamTask(fs_split("fs_gate")[0])
            rec = qa.run_qa(h, t, seed=t.task_id, blank_visual=blank)
        return rec, list(REQUESTS), t
    def answer_only(model, messages, tools=None, **kw):
        REQUESTS.append({"label": kw.get("label", ""), "messages": json.loads(json.dumps(messages)), "tools": []})
        return {"content": "\\boxed{left}"}
    qa.chat = answer_only
    recs, reqs, ft = run_stream()
    ev_frames = [e for e in recs["middleware_events"] if e["hook"] == "on_frame"]
    check("stream: on_frame fired once per frame", len(ev_frames) == 8 and recs.get("frames_streamed") == 8, str(len(ev_frames)))
    check("stream: no model call during the stream (one executor call in all)", len(reqs) == 1, str(len(reqs)))
    m0 = reqs[0]["messages"]
    check("stream: the executor's own image is the LAST frame only", n_images(m0[1]) == 1 and "LAST frame" in text_of(m0[1]))
    check("stream: the contract says frames were streamed to the harness", "streamed to the harness" in text_of(m0[1]))
    mont = [m for m in m0 if "STREAM-MONTAGE frames so far: 8" in text_of(m)]
    check("stream: the montage kept from all 8 frames reaches the model", mont and n_images(mont[0]) >= 1)
    check("stream: on_start note reaches the model", any("STREAM-NOTE kept" in text_of(m) for m in m0))
    check("stream: a JSON ledger note of 3,000+ characters survives 8 save/load cycles whole",
          any("LEDGER-FRAMES [1, 2, 3, 4, 5, 6, 7, 8]" in text_of(m) for m in m0))
    check("stream: a hook text over 4,000 characters reaches the model cut WITH a visible marker",
          any("LONG-TAIL" in text_of(m) and "...[truncated:" in text_of(m) for m in m0))
    from PIL import Image
    import numpy as np
    def image_after(caption):        # an image message is [header, caption 1, image 1, caption 2, image 2, ...]
        for m in m0:
            ps = m.get("content") if isinstance(m.get("content"), list) else []
            for i, p in enumerate(ps):
                if p.get("type") == "text" and caption in p.get("text", ""):
                    return [q for q in ps[i + 1:] if q.get("type") == "image_url"][:1]
        return []
    full = image_after("FULL-MONTAGE full frames so far: 8")
    big = np.array(Image.open(io.BytesIO(base64.b64decode(full[0]["image_url"]["url"].split(",", 1)[1]))).convert("RGB")) if full else None
    fr = [np.array(f.convert("RGB")) for f in ft.frames()]
    fh, fw = fr[0].shape[0], fr[0].shape[1]
    same = big is not None and big.shape == (2 * fh, 4 * fw, 3) and all(
        np.array_equal(big[(t // 4) * fh:(t // 4 + 1) * fh, (t % 4) * fw:(t % 4 + 1) * fw], fr[t]) for t in range(8))
    check("stream: a full-resolution montage built frame by frame through memory holds all 8 frames, pixel for pixel",
          same, "" if same else f"got {None if big is None else big.shape}")
    check("stream: image memory is capped (3 images; the 4th save refused)", (recs.get("memory_ops") or {}).get("entries") == 3,
          str(recs.get("memory_ops")))
    os.environ["EVH_TWIN_MODE"] = "swap"
    qa.TWIN_MODE = "swap"
    recw, reqsw, _ = run_stream(blank=True)
    mw_img = lambda req: [p for m in req["messages"] if "STREAM-MONTAGE" in text_of(m) for p in m["content"] if p.get("type") == "image_url"][0]["image_url"]["url"]
    q_img = lambda req: [p for p in req["messages"][1]["content"] if p.get("type") == "image_url"][0]["image_url"]["url"]
    check("stream twin: the hooks saw another scene, the executor the true last frame",
          mw_img(reqsw[0]) != mw_img(reqs[0]) and q_img(reqsw[0]) == q_img(reqs[0]))
    qa.chat = fake_chat

    # a task whose image memory is capped by total PIXELS (GlyphStream: one frame's worth)
    from inner.tasks.glyphstream import GlyphStreamTask, split as gs_split
    from inner.runtime.qa import QASession, QAToolContext
    gs = QAToolContext(QASession(GlyphStreamTask(gs_split("gs_gate")[0])))
    frame = gs.observation()
    w, h = frame.size
    r1 = gs.memory_save("frame", frame, "a whole frame")
    r2 = gs.memory_save("crop", gs.crop(frame, (0, 0, 0.25, 0.25)), "a crop")
    r3 = gs.memory_save("frame", gs.crop(frame, (0, 0, 0.5, 0.5)), "overwrite with a quarter-size view")
    r4 = gs.memory_save("crop", gs.crop(frame, (0, 0, 0.25, 0.25)), "the crop again")
    big = gs.to_image(__import__("numpy").zeros((h, 2 * w, 3), dtype="uint8"))
    r5 = gs.memory_save("montage", big, "two frames side by side")
    check("pixel-capped memory: a whole frame fits, then nothing more; a smaller overwrite frees room; an over-cap "
          "save is refused with a message",
          r1.startswith("saved") and "NOT saved" in r2 and r3.startswith("saved") and r4.startswith("saved") and "NOT saved" in r5,
          f"{r1[:20]} | {r2[:40]} | {r3[:20]} | {r4[:20]} | {r5[:40]}")

    width = max(len(c[0]) for c in checks)
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name.ljust(width)}  {detail}")
    failed = [c for c in checks if not c[1]]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
