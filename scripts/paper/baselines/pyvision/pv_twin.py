"""The evidence twin for PyVision's code executor (run_pyvision.py): the code's ``image_clue_k`` are a black image of the
same size (PV_TWIN=black) or another question's image (PV_TWIN=swap, the file PV_TWIN_SWAP), never the question image.
PyVision's worker process unpickles the runtime class by name, so it lives in a module of its own."""
from __future__ import annotations

import base64
import io
import os

from PIL import Image
from inference_engine.safe_persis_shared_vis_python_exe import ImageRuntime


class TwinRuntime(ImageRuntime):
    def __init__(self, messages):
        super().__init__(messages)
        swap = os.environ.get("PV_TWIN_SWAP") if os.environ.get("PV_TWIN") == "swap" else None
        shown = []
        for name, image in list(self._global_vars.items()):
            if name.startswith("image_clue_") and isinstance(image, Image.Image):
                twin = (Image.open(swap).convert("RGB").resize(image.size) if swap
                        else Image.new("RGB", image.size, "black"))
                self._global_vars[name] = twin
                shown.append(base64.b64encode(twin.tobytes()).decode())
        self._global_vars["_captured_figures"] = shown      # the official runtime keeps the image's bytes here too


def black_like(png_b64: str) -> str:
    """A black PNG of a figure's size."""
    size = Image.open(io.BytesIO(base64.b64decode(png_b64))).size
    buf = io.BytesIO()
    Image.new("RGB", size, "black").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()
