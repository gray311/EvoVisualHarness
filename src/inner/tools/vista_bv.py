"""VISTA's own `inspect` and `read_pixels` on a BabyVision question - VISTA's code, not a port.

BabyVision is VISTA's home benchmark, so the VISTA baseline here runs VISTA's real tool handlers
(`vista.core.support.TaskContext` and its ToolBindings: crop-and-upscale, centre-pixel sampling,
4-bit quantisation, the 64-symbol palette shared across calls). The tool schemas in
`inner/baselines/vista_qa/tools/` are written from the same bindings, verbatim.

Under the evidence check VISTA's context is built over a black image of the question's size, so
both tools see nothing - the crops come back black and the readout reads black - while the
question image in the prompt stays real.
"""
from __future__ import annotations

import io
import tempfile
from pathlib import Path

from PIL import Image

import inner.tasks.babyvision  # noqa: F401  (puts the pinned VISTA checkout on sys.path)
from inner.runtime.context import Img
from vista.benchmarks.babyvision.dataset import VIEW  # noqa: E402
from vista.benchmarks.babyvision.session import BabyVisionSession  # noqa: E402
from vista.core.artifacts import ArtifactStore  # noqa: E402
from vista.core.contracts import Observation, ObservationBundle, Visual  # noqa: E402
from vista.core.support import TaskContext  # noqa: E402

TOOLS = ("inspect", "read_pixels")


class _RuntimeStub:
    """TaskContext needs `.terminal` and `.artifacts` from a TaskRuntime (support.py:147, :317)."""

    terminal = False

    def __init__(self, root: Path):
        self.artifacts = ArtifactStore(root)


def _black_bundle(question) -> ObservationBundle:
    w, h = Image.open(question.image).size
    buf = io.BytesIO()
    Image.new("RGB", (w, h), "black").save(buf, format="PNG")
    visual = Visual(VIEW, f"babyvision-{question.task_id}-blank", buf.getvalue(), w, h, "image/png")
    return ObservationBundle((Observation("question", (visual,)),))


def _bindings(ctx) -> dict:
    """VISTA's ToolBindings for this question (built once per rollout)."""
    s = ctx._s
    cached = s.__dict__.get("_vista_bindings")
    if cached is not None:
        return cached
    question = s.task.question
    session = BabyVisionSession(question, observation=_black_bundle(question) if s.blank_visual else None)
    context = TaskContext(session.task, "codex")
    tmp = Path(tempfile.mkdtemp(prefix="vista_bv_"))
    context.bind(_RuntimeStub(tmp / "artifacts"), tmp / "task")
    bindings = {b.spec.name: b for b in context.tools if b.spec.name in TOOLS}
    s.__dict__["_vista_bindings"] = bindings
    return bindings


def question_schemas(ctx) -> dict:
    """VISTA's schemas are per question: region bounds are the image's own pixel size. The runner
    swaps them in for the package's static copies, so the executor sees what VISTA would show it."""
    from vista.core.json import thaw
    return {name: thaw(b.spec.input_schema) for name, b in _bindings(ctx).items()}


def _call(ctx, name: str, args: dict) -> str:
    ctx._s.reads += 1                     # VISTA's tools read the question image through VISTA's context
    reply = _bindings(ctx)[name].handler(args)
    for obs in reply.observation.observations:
        for v in obs.views:
            ctx.show(Img(Image.open(io.BytesIO(v.data))), "")
    return reply.text


def inspect(ctx, args) -> str:
    return _call(ctx, "inspect", args)


def read_pixels(ctx, args) -> str:
    return _call(ctx, "read_pixels", args)


def tool_specs() -> list[dict]:
    """VISTA's own schemas for the two tools, for writing the harness package's tool YAMLs."""
    from vista.core.json import thaw
    from inner.tasks.babyvision import dataset
    q = dataset().questions[0]
    session = BabyVisionSession(q)
    context = TaskContext(session.task, "codex")
    tmp = Path(tempfile.mkdtemp(prefix="vista_bv_spec_"))
    context.bind(_RuntimeStub(tmp / "artifacts"), tmp / "task")
    return [{"name": b.spec.name, "description": b.spec.description, "input_schema": thaw(b.spec.input_schema)}
            for b in context.tools if b.spec.name in TOOLS]
