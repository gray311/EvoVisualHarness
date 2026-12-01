"""VISTA's visual tools, ported to the discovery setting with VISTA's own limits.

VISTA gives the agent `inspect` (crop regions of the current observation and look again) and `read_pixels` (a symbolic
grid of a region, through a 64-symbol palette shared across calls). On a discovery task there is no given observation,
so the observation is the task's default render of the current program's state; `view_solution` shows it whole. The
contracts and caps are imported from the pinned VISTA checkout, not copied, so they cannot drift.

The caps reproduce VISTA's behaviour off its home ground on purpose: on an anti-aliased render `read_pixels` exhausts
its palette within a call or two and refuses with VISTA's own message. That refusal is part of the comparison.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("EVH_ROOT") or Path(__file__).resolve().parents[3])
VISTA_SRC = Path(os.environ.get("EVH_VISTA_ROOT") or REPO / ".deps" / "VISTA") / "src"     # pinned VISTA checkout
sys.path.insert(0, str(VISTA_SRC))
from vista.core.session import (  # noqa: E402
    MAX_INSPECTION_VIEWS,
    MAX_PIXEL_READOUT_SAMPLES,
    PIXEL_READOUT_SYMBOLS,
)
from vista.core.support import quantize_rgb  # noqa: E402

READOUT_BITS = 4   # VISTA's documented level for non-paletted images (support.py:quantize_rgb)


def _box(v: dict):
    try:
        x0, y0, x1, y1 = (float(v[k]) for k in ("x0", "y0", "x1", "y1"))
    except (KeyError, TypeError, ValueError):
        return None
    return (x0, y0, x1, y1) if 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1 else None


def view_solution(ctx, args) -> str:
    which = "best" if str(args.get("which", "current")) == "best" else "current"
    img = ctx.render_default(which)
    if img is None:
        return json.dumps({"error": f"no evaluated {which} state to view; evaluate a valid program first"})
    ctx.show(img, f"{which} solution, the task's default render")
    return json.dumps({"ok": True, "view": which, "size": list(img.size),
                       "note": "image attached; coordinates for inspect/read_pixels are fractions "
                               "of width and height, origin top-left"})


def inspect(ctx, args) -> str:
    views = args.get("views")
    if not isinstance(views, list) or not 1 <= len(views) <= MAX_INSPECTION_VIEWS:
        return json.dumps({"ok": False, "error": "Invalid arguments."})
    base = ctx.render_default("current")
    if base is None:
        return json.dumps({"ok": False, "error": "Visual observations are unavailable."})
    shown = 0
    for i, v in enumerate(views, start=1):
        box = _box(v)
        if box is None:
            return json.dumps({"ok": False, "error": f"view {i}: box must satisfy 0<=x0<x1<=1, 0<=y0<y1<=1"})
        w, h = base.size
        scale = max(1.0, min(4.0, 512.0 / max(1.0, (box[2] - box[0]) * w, (box[3] - box[1]) * h)))
        crop = ctx.zoom(base, box, scale)
        if crop is not None:
            ctx.show(crop, str(v.get("label", f"view {i}"))[:128])
            shown += 1
    return json.dumps({"ok": True, "view_count": shown})


def read_pixels(ctx, args) -> str:
    views = args.get("views")
    if not isinstance(views, list) or not 1 <= len(views) <= 64:
        return json.dumps({"ok": False, "error": "Invalid arguments."})
    base = ctx.render_default("current")
    if base is None:
        return json.dumps({"ok": False, "error": "Visual observations are unavailable."})
    arr = ctx.pixels(base)
    if ctx.blanked():
        # The readout is visual content delivered as text. Blanking only the images let the first
        # VISTA-blanked baselines read the REAL render through this tool (same refusal count with
        # and without images gave it away), so under the evidence check it samples a black image
        # of the same size, exactly as the images are replaced.
        arr = arr * 0
    h, w = arr.shape[:2]
    sampled, total = [], 0
    for i, v in enumerate(views, start=1):
        box = _box(v)
        rows, cols = int(v.get("rows", 16)), int(v.get("columns", 16))
        if box is None or rows < 1 or cols < 1:
            return json.dumps({"ok": False, "error": f"view {i}: invalid region or grid"})
        total += rows * cols
        if total > MAX_PIXEL_READOUT_SAMPLES:
            return json.dumps({"ok": False,
                               "error": f"At most {MAX_PIXEL_READOUT_SAMPLES} samples may be requested."})
        x0, y0, x1, y1 = box
        grid = []
        for r in range(rows):
            yy = min(h - 1, int((y0 + (r + 0.5) / rows * (y1 - y0)) * h))
            row = []
            for c in range(cols):
                xx = min(w - 1, int((x0 + (c + 0.5) / cols * (x1 - x0)) * w))
                row.append(quantize_rgb(tuple(int(t) for t in arr[yy, xx, :3]), READOUT_BITS))
            grid.append(row)
        sampled.append((i, box, grid))
    # the symbol table persists across calls within a session, as VISTA's does
    table = ctx._s.__dict__.setdefault("_pixel_symbols", {})
    colours = {c for _, _, g in sampled for row in g for c in row}
    unseen = sorted(colours.difference(table))
    if len(table) + len(unseen) > len(PIXEL_READOUT_SYMBOLS):
        return json.dumps({"ok": False, "error": "The pixel readout color limit has been reached."})
    for c in unseen:
        table[c] = PIXEL_READOUT_SYMBOLS[len(table)]
    palette = {table[c]: "#%02X%02X%02X" % c for c in colours}
    out = [{"view": i, "box": list(box), "rows": len(g), "columns": len(g[0]),
            "samples": ["".join(table[c] for c in row) for row in g]} for i, box, g in sampled]
    return json.dumps({"ok": True, "palette": palette, "views": out})
