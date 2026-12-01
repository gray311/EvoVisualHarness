"""BabyVision's acting agent for hermit (``agent.name: agent/bv_agent.py:BabyVisionAgent``): hermit's ``react`` loop
made into the seed runtime of EvoVisualHarness (``src/inner/runtime/qa.py``), so that GEPA and Meta-Harness start where
our method starts and answer under the same rules:
- the system message is the adapter's ADAPTER.md (``agent.params.prompt: "{context}"``);
- the first user message is the official question text and the runtime contract, then the image;
- at most ``max_turns`` (12) model calls; on the last one the tools are withdrawn and an answer is asked for.
Tools, if the adapter declares any, are the adapter's (``exports.yaml``); their results are text, as react gives them.
The image's base64 is replaced by a placeholder in the returned messages and the log, so the learning material that
GEPA's reflection and the Meta-Harness proposer read stays small.
"""
from __future__ import annotations

import base64
import json
import mimetypes
from pathlib import Path

from hermit.agent.acting.react import ReactAgent

IMAGES = Path(__file__).resolve().parent.parent / "images"
ANSWER_NUDGE = ("Stop using tools and answer now, using the evidence you already have. "
                "Give your final answer in \\boxed{} format.")                      # inner.runtime.qa's, verbatim
TOOLS_SLOT = "{tools}"                                                              # in the row's contract


class BabyVisionAgent(ReactAgent):
    def user_message(self, task: dict):
        text = super().user_message(task)                   # agent.params.user formatted with the row's fields
        path = IMAGES / task["image"]
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        url = f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()
        return [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": url}}]

    def call_model(self, loop, messages, specs):
        if loop.turns == 0:                                 # the contract names the tools actually offered
            names = ", ".join(s["function"]["name"] for s in specs) or "none"
            for part in next(m for m in messages if m["role"] == "user")["content"]:
                if part.get("type") == "text":
                    part["text"] = part["text"].replace(TOOLS_SLOT, names)
        if specs and loop.turns == int(self.params.get("max_turns", 12)) - 1:
            messages.append({"role": "user", "content": ANSWER_NUDGE})     # the last call: no tools, as ours
            specs = []
        return super().call_model(loop, messages, specs)

    def run(self, task: dict, adapter: Path | None, environment=None):
        out = super().run(task, adapter, environment=environment)
        out.messages = [_scrub(m) for m in out.messages or []]
        if out.log and Path(out.log).is_file():
            record = json.loads(Path(out.log).read_text())
            record["messages"] = out.messages
            Path(out.log).write_text(json.dumps(record, ensure_ascii=False, indent=1))
        return out


def _scrub(message: dict) -> dict:
    content = message.get("content")
    if not isinstance(content, list):
        return message
    return {**message, "content": [{"type": "text", "text": "[the question image]"}
                                   if p.get("type") == "image_url" else p for p in content]}
