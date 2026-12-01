"""Five discovery tasks: circle packing (n=26), Heilbronn triangles (n=11), and three EngiBench design problems
(Beams2D, Photonics2D, Thermoelastic2D).

Every task follows the same contract:
  * the candidate is a Python program exposing ``ENTRY`` (no arguments);
  * a deterministic verifier/simulator turns its output into a scalar score (higher is better, 0 if invalid);
  * ``diagnostics`` is the numeric/text feedback;
  * ``render`` draws the evaluated state as a PNG - the task's default view; no task supplies an image of its own.

The circle-packing and Heilbronn seed programs are SkyDiscover's (pinned in config/dataset/sources.json, fetched by
scripts/setup/setup_dataset.py); the EngiBench problems need the ``engibench`` package (``pip install -e ".[discovery]"``).
"""

from __future__ import annotations

import contextlib
import io
import itertools
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
SKYDISCOVER_MATH = os.path.join(os.environ.get("EVH_SKYDISCOVER_ROOT") or os.path.join(REPO, ".deps", "skydiscover"),
                                "benchmarks", "math")

COMMON_RULES = (
    "Program rules (both enforced by the evaluator): only numpy, scipy and the Python standard library may be imported; "
    "the program must finish within 20 seconds of CPU time on a single core (it is killed after 30 CPU-seconds). "
    "Return a complete, self-contained Python program."
)


def _evolve_block(path: str) -> str:
    src = open(path).read()
    start = src.index("# EVOLVE-BLOCK-START") + len("# EVOLVE-BLOCK-START")
    return src[start : src.index("# EVOLVE-BLOCK-END")].strip() + "\n"


def _components(mask: np.ndarray) -> tuple[int, float]:
    from scipy import ndimage

    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return 0, 0.0
    sizes = np.bincount(labels.ravel())[1:]
    return int(n), float(sizes.max() / sizes.sum())


def _round(a, k=4):
    return np.round(np.asarray(a, dtype=float), k).tolist()


class Task:
    name: str
    entry: str
    objective: str
    background: str
    seed_program: str

    def score(self, arrays: list[np.ndarray]) -> tuple[float, dict, dict | None]:
        """Return (score, diagnostics, render_payload)."""
        raise NotImplementedError

    def render(self, payload: dict, path: str) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------------------------------------- CP26


class CirclePacking26(Task):
    name = "cp26"
    entry = "construct_packing"
    target = 2.635  # AlphaEvolve's n=26 result, as used by skydiscover
    objective = "Maximize the sum of radii of 26 non-overlapping circles packed inside the unit square."
    background = (
        "Task: place 26 circles (each with its own radius) strictly inside the unit square [0,1]x[0,1] so that no two "
        "circles overlap and no circle crosses the boundary, maximizing the SUM of the radii (not the covered area).\n"
        "Program contract: define `construct_packing()` returning `(centers, radii, sum_radii)` where centers is a "
        "(26, 2) array and radii a (26,) array.\n"
        "Validity (tolerance 1e-6): every circle inside the square, every pair separated (distance >= r_i + r_j). "
        "Score = sum_radii / 2.635 if valid, else 0. The best known value is about 2.636 (score ~1.0004).\n"
        "Feedback: score, validity details (overlapping pairs, boundary violations), contact statistics, and the full "
        "list of [x, y, r] for every circle.\n" + COMMON_RULES
    )

    def __init__(self):
        self.seed_program = _evolve_block(os.path.join(SKYDISCOVER_MATH, "circle_packing", "initial_program.py"))

    def score(self, arrays):
        if len(arrays) < 2:
            return 0.0, {"valid": False, "error": "construct_packing must return (centers, radii, sum_radii)"}, None
        centers, radii = np.asarray(arrays[0], float), np.asarray(arrays[1], float)
        if centers.shape != (26, 2) or radii.shape != (26,):
            return 0.0, {"valid": False, "error": f"bad shapes centers{centers.shape} radii{radii.shape}"}, None
        if not (np.all(np.isfinite(centers)) and np.all(np.isfinite(radii))):
            return 0.0, {"valid": False, "error": "non-finite values"}, None
        x, y = centers[:, 0], centers[:, 1]
        wall_gap = np.minimum.reduce([x - radii, y - radii, 1 - x - radii, 1 - y - radii])
        boundary_bad = np.where(wall_gap < -1e-6)[0]
        overlaps, contacts = [], 0
        for i, j in itertools.combinations(range(26), 2):
            gap = np.hypot(*(centers[i] - centers[j])) - radii[i] - radii[j]
            if gap < -1e-6:
                overlaps.append((i, j, float(-gap)))
            elif gap < 1e-4:
                contacts += 1
        valid = bool(np.all(radii >= 0) and len(boundary_bad) == 0 and not overlaps)
        total = float(radii.sum())
        score = total / self.target if valid else 0.0
        order = np.argsort(radii)
        diag = {
            "valid": valid,
            "sum_radii": round(total, 6),
            "score": round(score, 6),
            "negative_radii": int(np.sum(radii < 0)),
            "boundary_violations": [[int(i), round(float(-wall_gap[i]), 6)] for i in boundary_bad],
            "overlapping_pairs_[i,j,depth]": [[i, j, round(d, 6)] for i, j, d in sorted(overlaps, key=lambda t: -t[2])[:10]],
            "num_overlapping_pairs": len(overlaps),
            "circle_circle_contacts(gap<1e-4)": contacts,
            "wall_contacts(gap<1e-4)": int(np.sum(np.abs(wall_gap) < 1e-4)),
            "radius_min_mean_max": [round(float(radii.min()), 5), round(float(radii.mean()), 5), round(float(radii.max()), 5)],
            "smallest_5_circles_[idx,x,y,r]": [[int(i), *_round([x[i], y[i], radii[i]])] for i in order[:5]],
            "all_circles_[x,y,r]": [_round([x[i], y[i], radii[i]]) for i in range(26)],
        }
        return score, diag, {"centers": centers, "radii": radii, "overlaps": overlaps, "bad": boundary_bad, "valid": valid}

    def render(self, p, path):
        fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
        cmap = plt.get_cmap("Blues")
        r = p["radii"]
        bad = {i for i, _, _ in p["overlaps"]} | {j for _, j, _ in p["overlaps"]} | set(p["bad"].tolist())
        for i, ((cx, cy), ri) in enumerate(zip(p["centers"], r)):
            shade = 0.3 + 0.6 * (ri - r.min()) / (np.ptp(r) + 1e-12)
            ax.add_patch(Circle((cx, cy), max(ri, 0), facecolor=cmap(shade), edgecolor="#d03b3b" if i in bad else "#0b0b0b", lw=2 if i in bad else 0.8))
            ax.text(cx, cy, str(i), ha="center", va="center", fontsize=7, color="#0b0b0b")
        ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, lw=1.5, color="#52514e"))
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal")
        ax.set_title(f"sum of radii = {r.sum():.5f}  ({'valid' if p['valid'] else 'INVALID: red = overlap/out of bounds'})", fontsize=10)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


# ---------------------------------------------------------------------------------------------- Heilbronn


class Heilbronn11(Task):
    name = "heilbronn11"
    entry = "heilbronn_triangle11"
    benchmark = 0.036529889880030156  # AlphaEvolve construction, normalized by the container area
    tri = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])
    objective = "Place 11 points in an equilateral triangle to maximize the smallest area among all triangles they form."
    background = (
        "Task (Heilbronn problem, n=11): choose 11 points on or inside the equilateral triangle with vertices (0,0), "
        "(1,0), (0.5, sqrt(3)/2). Among all C(11,3)=165 triangles formed by triples of points, the smallest area should "
        "be as LARGE as possible. Areas are normalized by the container's area (so this is equivalent to a unit-area "
        "triangle).\n"
        "Program contract: define `heilbronn_triangle11()` returning an (11, 2) numpy array of point coordinates.\n"
        "Validity: all points inside the triangle (tolerance 1e-6). "
        "Score = min_normalized_area / 0.036529889880030156 (the AlphaEvolve construction scores 1.0); invalid -> 0.\n"
        "Feedback: score, the smallest triangles (point indices and normalized areas), points near the boundary, and all "
        "point coordinates.\n" + COMMON_RULES
    )

    def __init__(self):
        self.seed_program = _evolve_block(os.path.join(SKYDISCOVER_MATH, "heilbronn_triangle", "initial_program.py"))
        self.area0 = self._area(*self.tri)

    @staticmethod
    def _area(a, b, c):
        return abs(a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1])) / 2

    def score(self, arrays):
        pts = np.asarray(arrays[0], float)
        if pts.shape != (11, 2) or not np.all(np.isfinite(pts)):
            return 0.0, {"valid": False, "error": f"expected finite (11,2) array, got {pts.shape}"}, None
        x, y = pts[:, 0], pts[:, 1]
        s3 = np.sqrt(3)
        inside = (y >= -1e-6) & (s3 * x <= s3 - y + 1e-6) & (y <= s3 * x + 1e-6)
        tris = sorted(
            ((self._area(pts[i], pts[j], pts[k]) / self.area0, (i, j, k)) for i, j, k in itertools.combinations(range(11), 3)),
        )
        min_area = tris[0][0]
        valid = bool(inside.all())
        score = min_area / self.benchmark if valid else 0.0
        edge_dist = np.minimum.reduce([y, (s3 - y - s3 * x) / 2, (s3 * x - y) / 2])
        diag = {
            "valid": valid,
            "min_normalized_area": round(float(min_area), 8),
            "score": round(float(score), 6),
            "points_outside_[idx]": [int(i) for i in np.where(~inside)[0]],
            "smallest_8_triangles_[i,j,k,normalized_area]": [[*t, round(float(a), 8)] for a, t in tris[:8]],
            "points_on_boundary(dist<1e-4)": [int(i) for i in np.where(np.abs(edge_dist) < 1e-4)[0]],
            "all_points_[x,y]": [_round(p, 5) for p in pts],
        }
        return score, diag, {"pts": pts, "tris": tris[:5], "inside": inside, "valid": valid, "min": min_area}

    def render(self, p, path):
        fig, ax = plt.subplots(figsize=(6, 5.4), dpi=100)
        ax.add_patch(Polygon(self.tri, closed=True, fill=False, lw=1.5, color="#52514e"))
        pts = p["pts"]
        for rank, (a, (i, j, k)) in enumerate(reversed(p["tris"])):
            smallest = rank == len(p["tris"]) - 1
            ax.add_patch(Polygon(pts[[i, j, k]], closed=True, facecolor="#d03b3b" if smallest else "#eb6834", alpha=0.45 if smallest else 0.15, edgecolor="#d03b3b" if smallest else "#eb6834", lw=1.5 if smallest else 0.8))
        ax.scatter(pts[:, 0], pts[:, 1], s=40, c=np.where(p["inside"], "#2a78d6", "#d03b3b"), zorder=3, edgecolors="#fcfcfb", linewidths=1.5)
        for idx, (px, py) in enumerate(pts):
            ax.annotate(str(idx), (px, py), textcoords="offset points", xytext=(5, 4), fontsize=8, color="#0b0b0b")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 0.92)
        ax.set_aspect("equal")
        ax.set_title(f"min normalized area = {p['min']:.6f}  (red = smallest triangle, orange = next 4)", fontsize=10)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


# ---------------------------------------------------------------------------------------------- Beams2D


class Beams2DTask(Task):
    name = "beams2d"
    entry = "design"
    c_ref = 127.63655801  # EngiBench v1 built-in SIMP optimizer (100 iters) from a uniform start, default conditions
    objective = "Design the material layout of an MBB half-beam that minimizes compliance at 35% volume."
    background = (
        "Task (EngiBench Beams2D v1, default conditions): a 2D MBB half-beam discretized into 50 rows x 100 columns of "
        "elements. Row 0 is the TOP edge, column 0 is the LEFT edge. The left edge is the symmetry plane (horizontal "
        "displacement fixed), there is a roller support at the bottom-right corner (vertical displacement fixed), and a "
        "unit downward point load acts at the top-left corner. Each element has a material density in [0,1]; stiffness "
        "follows SIMP with penalty 3 (intermediate densities are inefficient).\n"
        "Program contract: define `design()` returning a (50, 100) numpy array with values in [0,1].\n"
        "Validity: values in [0,1] and mean density within 0.35 +/- 0.01 (volume fraction constraint). "
        "Score = 127.637 / compliance (127.637 is EngiBench's own SIMP optimizer result, so score 1.0 matches it); "
        "invalid -> 0. The uniform 0.35 design has compliance 1183.6 (score 0.108). "
        "You may NOT import engibench; you must construct the layout yourself (e.g., geometric/truss rules or your own "
        "numerical method with numpy/scipy).\n"
        "Feedback: score, compliance, volume fraction, gray-element fraction, connectivity of the solid phase, and where "
        "the strain energy concentrates.\n" + COMMON_RULES
    )
    seed_program = (
        "import numpy as np\n\n\n"
        "def design():\n"
        '    """Return a (50, 100) density field in [0, 1] with mean 0.35."""\n'
        "    return np.full((50, 100), 0.35)\n"
    )

    def __init__(self):
        from engibench.problems.beams2d.backend import State
        from engibench.problems.beams2d.v1 import Beams2D

        self.problem = Beams2D()
        cfg = self.problem.simulate_config
        self.cfg = {k: getattr(cfg, k) for k in ("penal", "nelx", "nely", "rmin", "forcedist", "volfrac", "overhang_constraint")}
        self.state = State.new(cfg.nelx, cfg.nely, cfg.rmin, cfg.forcedist)

    def score(self, arrays):
        from engibench.problems.beams2d.backend import calc_sensitivity, design_to_image, image_to_design

        d = np.asarray(arrays[0], float)
        if d.shape != (50, 100) or not np.all(np.isfinite(d)):
            return 0.0, {"valid": False, "error": f"expected finite (50,100) array, got {d.shape}"}, None
        if d.min() < -1e-9 or d.max() > 1 + 1e-9:
            return 0.0, {"valid": False, "error": f"values outside [0,1]: min {d.min():.4f} max {d.max():.4f}"}, None
        d = np.clip(d, 0, 1)
        vol = float(d.mean())
        c = float(self.problem.simulate(d)[0])
        flat = image_to_design(d)
        ce = calc_sensitivity(flat, st=self.state, cfg=self.cfg)
        energy = design_to_image((self.state.Emin + flat**3 * (self.state.Emax - self.state.Emin)) * ce)
        valid = abs(vol - 0.35) <= 0.01
        score = self.c_ref / c if valid and c > 0 else 0.0
        n_comp, largest = _components(d > 0.5)
        e = energy.ravel()
        top = np.argsort(e)[::-1][:5]
        diag = {
            "valid": bool(valid),
            "compliance": round(c, 4),
            "score": round(float(score), 6),
            "volume_fraction": round(vol, 5),
            "volume_constraint": "0.35 +/- 0.01",
            "gray_fraction(0.05<x<0.95)": round(float(np.mean((d > 0.05) & (d < 0.95))), 4),
            "solid_components(x>0.5)": n_comp,
            "largest_component_share": round(largest, 4),
            "strain_energy_share_in_top_5pct_elements": round(float(np.sort(e)[::-1][: len(e) // 20].sum() / e.sum()), 4),
            "top_5_strain_energy_elements_[row,col,share]": [[int(i // 100), int(i % 100), round(float(e[i] / e.sum()), 4)] for i in top],
            "mean_density_by_quadrant_[top-left,top-right,bottom-left,bottom-right]": _round(
                [d[:25, :50].mean(), d[:25, 50:].mean(), d[25:, :50].mean(), d[25:, 50:].mean()], 3
            ),
        }
        return score, diag, {"d": d, "energy": energy, "c": c, "vol": vol, "valid": valid}

    def render(self, p, path):
        fig, axes = plt.subplots(2, 1, figsize=(8, 8), dpi=100)
        ax = axes[0]
        ax.imshow(p["d"], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        ax.plot([-0.5, -0.5], [-0.5, 49.5], color="#2a78d6", lw=4)
        ax.plot([99.5], [49.5], marker="^", ms=14, color="#2a78d6")
        ax.annotate("", xy=(0, 0), xytext=(0, -8), arrowprops=dict(arrowstyle="-|>", color="#d03b3b", lw=2.5), annotation_clip=False)
        ax.set_title(f"density (black = solid)   compliance = {p['c']:.2f}   volume = {p['vol']:.3f}   {'valid' if p['valid'] else 'INVALID volume'}", fontsize=10)
        ax.set_xlabel("blue line = symmetry edge (left), blue triangle = roller (bottom-right), red arrow = load", fontsize=8)
        ax.set_xticks([0, 25, 50, 75, 99])
        ax.set_yticks([0, 25, 49])
        ax = axes[1]
        im = ax.imshow(np.log10(p["energy"] + 1e-12), cmap="inferno", interpolation="nearest")
        fig.colorbar(im, ax=ax, fraction=0.025, label="log10 element strain energy")
        ax.set_title("where the structure stores strain energy (bright = highly loaded)", fontsize=10)
        ax.set_xticks([0, 25, 50, 75, 99])
        ax.set_yticks([0, 25, 49])
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


# ---------------------------------------------------------------------------------------------- Photonics2D


class Photonics2DTask(Task):
    name = "photonics2d"
    entry = "design"
    objective = "Design a 2D dielectric demultiplexer routing 1.5 um light to port 1 and 1.3 um light to port 2."
    background = (
        "Task (EngiBench Photonics2D v1, default conditions): a 120x120 grid (40 nm pixels) of relative permittivity "
        "eps = 1 + 11*rho, rho in [0,1]. Index the array as design[x, y]: x is the propagation axis (0..119), y the "
        "transverse axis. An input waveguide enters at x=21 spanning y=46..73. Two output waveguides are read out at x=99: "
        "port 1 spans y=31..58 and port 2 spans y=61..88. Only the central design region x=30..89, y=30..89 changes the "
        "device (outside it the fixed waveguide layout is used), but the material penalty counts the whole array, so "
        "keep rho = 0 outside the design region. Two FDFD simulations are run: wavelength lambda1 = 1.5 um must exit "
        "port 1, lambda2 = 1.3 um must exit port 2.\n"
        "Program contract: define `design()` returning a (120, 120) numpy array rho with values in [0,1].\n"
        "Score = overlap1 * overlap2 - 0.001 * ||rho||_2 (EngiBench's v1 objective, higher is better), where overlapK is "
        "the mode overlap of wavelength K with its target port. The uniform rho=0.5 design scores 0.448. Invalid -> 0. "
        "You may NOT import engibench, ceviche or autograd; construct the layout yourself.\n"
        "Feedback: score, the two overlaps, the material penalty, and density statistics inside/outside the design "
        "region.\n" + COMMON_RULES
    )
    seed_program = (
        "import numpy as np\n\n\n"
        "def design():\n"
        '    """Return a (120, 120) density field rho in [0, 1] (index as rho[x, y])."""\n'
        "    rho = np.zeros((120, 120))\n"
        "    rho[30:90, 30:90] = 0.5\n"
        "    return rho\n"
    )

    def __init__(self):
        from engibench.problems.photonics2d import v1 as ph

        self.ph = ph
        with contextlib.redirect_stdout(io.StringIO()):
            self.problem = ph.Photonics2D()

    def score(self, arrays):
        d = np.asarray(arrays[0], float)
        if d.shape != (120, 120) or not np.all(np.isfinite(d)):
            return 0.0, {"valid": False, "error": f"expected finite (120,120) array, got {d.shape}"}, None
        if d.min() < -1e-9 or d.max() > 1 + 1e-9:
            return 0.0, {"valid": False, "error": f"values outside [0,1]: min {d.min():.4f} max {d.max():.4f}"}, None
        d = np.clip(d, 0, 1)
        p = self.problem
        with contextlib.redirect_stdout(io.StringIO()):
            obj = float(p.simulate(d)[0])
        epsr = p._last_epsr
        probe1 = self.ph.insert_mode(p.omega1, p._dl, p._output_slice1.x, p._output_slice1.y, epsr, m=1)
        probe2 = self.ph.insert_mode(p.omega2, p._dl, p._output_slice2.x, p._output_slice2.y, epsr, m=1)
        o1 = float(self.ph.mode_overlap(p._last_Ez1, probe1))
        o2 = float(self.ph.mode_overlap(p._last_Ez2, probe2))
        region = np.zeros_like(d, dtype=bool)
        region[30:90, 30:90] = True
        inner = d[region]
        diag = {
            "valid": True,
            "score(objective)": round(obj, 6),
            "overlap1(lambda=1.5um->port1)": round(o1, 6),
            "overlap2(lambda=1.3um->port2)": round(o2, 6),
            "material_penalty(0.001*||rho||)": round(0.001 * float(np.linalg.norm(d)), 6),
            "mean_rho_in_design_region": round(float(inner.mean()), 4),
            "mean_rho_outside_design_region": round(float(d[~region].mean()), 4),
            "gray_fraction_in_region(0.05<rho<0.95)": round(float(np.mean((inner > 0.05) & (inner < 0.95))), 4),
            "mean_rho_by_region_half_[y<60, y>=60]": _round([d[30:90, 30:60].mean(), d[30:90, 60:90].mean()], 3),
        }
        payload = {"epsr": np.array(epsr), "e1": np.abs(p._last_Ez1) ** 2, "e2": np.abs(p._last_Ez2) ** 2, "o1": o1, "o2": o2, "obj": obj}
        return obj, diag, payload

    def render(self, p, path):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), dpi=100)
        panels = [
            (p["epsr"], "gray_r", f"permittivity (objective {p['obj']:.4f})"),
            (p["e1"], "magma", f"|Ez|^2 at 1.5 um -> port 1 (overlap {p['o1']:.3f})"),
            (p["e2"], "magma", f"|Ez|^2 at 1.3 um -> port 2 (overlap {p['o2']:.3f})"),
        ]
        for ax, (img, cmap, title) in zip(axes, panels):
            ax.imshow(img.T, origin="lower", cmap=cmap, interpolation="nearest", vmax=None if cmap == "gray_r" else np.percentile(img, 99.5))
            ax.add_patch(Rectangle((29.5, 29.5), 60, 60, fill=False, ls="--", lw=1, color="#2a78d6"))
            ax.plot([21, 21], [46, 73], color="#1baf7a", lw=3)
            ax.plot([99, 99], [31, 58], color="#eda100", lw=3)
            ax.plot([99, 99], [61, 88], color="#e87ba4", lw=3)
            ax.text(101, 44, "port 1", fontsize=8, color="#fcfcfb" if cmap != "gray_r" else "#0b0b0b")
            ax.text(101, 74, "port 2", fontsize=8, color="#fcfcfb" if cmap != "gray_r" else "#0b0b0b")
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("x (propagation)")
            ax.set_ylabel("y")
        fig.suptitle("dashed box = design region; green = input, yellow = port 1 (1.5 um), pink = port 2 (1.3 um)", fontsize=9)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


# ---------------------------------------------------------------------------------------------- Thermoelastic2D


class Thermoelastic2DTask(Task):
    name = "thermoelastic2d"
    entry = "design"
    sc_ref, tc_ref = 29.5179521, 44.7576672  # EngiBench v0 built-in MMA optimizer from a uniform 0.3 start
    objective = "Design a 64x64 material layout that is both stiff and thermally conductive at 30% volume."
    background = (
        "Task (EngiBench Thermoelastic2D v0, default conditions): a 64 x 64 element plate, design[i, j] with i = row "
        "(0 = top), j = column (0 = left). Nodes form a 65 x 65 grid. Clamped supports at the LEFT-edge nodes in rows "
        "21, 32 and 43; a heat sink at the LEFT-edge nodes in rows 31-33; a point load at the BOTTOM-edge node in column "
        "31 (node row 64). The design is heated uniformly, so material must both carry the load to the supports "
        "(structural compliance) and conduct heat to the sink (thermal compliance); both are minimized with equal "
        "weight 0.5.\n"
        "Program contract: define `design()` returning a (64, 64) numpy array with values in [0,1].\n"
        "Validity: values in [0,1] and |mean - 0.30| <= 0.01. Score = 0.5*29.518/structural_compliance + "
        "0.5*44.758/thermal_compliance, where 29.518 and 44.758 are EngiBench's own MMA optimizer results (score 1.0 "
        "matches it); invalid -> 0. You may NOT import engibench; construct the layout yourself.\n"
        "Feedback: score, both compliances, volume fraction, gray fraction, connectivity, and material density next to "
        "the supports, heat sink and load.\n" + COMMON_RULES
    )
    seed_program = (
        "import numpy as np\n\n\n"
        "def design():\n"
        '    """Return a (64, 64) density field in [0, 1] with mean 0.30."""\n'
        "    return np.full((64, 64), 0.3)\n"
    )

    def __init__(self):
        from engibench.problems.thermoelastic2d.v0 import ThermoElastic2D

        self.problem = ThermoElastic2D()
        cond = self.problem.conditions
        # Node masks are (65, 65); transposing aligns them with design[i, j] (verified empirically: the
        # transposed orientation gives ~6e5x lower compliance for a bracket joining supports and load).
        self.fixed = np.argwhere(np.asarray(cond.fixed_elements).T)
        self.sink = np.argwhere(np.asarray(cond.heatsink_elements).T)
        self.load = np.argwhere(np.asarray(cond.force_elements_y).T)

    def _near(self, d, nodes):
        vals = []
        for r, c in nodes:
            rs, cs = slice(max(r - 1, 0), min(r + 1, 64)), slice(max(c - 1, 0), min(c + 1, 64))
            vals.append(float(d[rs, cs].mean()))
        return round(float(np.mean(vals)), 3)

    def score(self, arrays):
        d = np.asarray(arrays[0], float)
        if d.shape != (64, 64) or not np.all(np.isfinite(d)):
            return 0.0, {"valid": False, "error": f"expected finite (64,64) array, got {d.shape}"}, None
        if d.min() < -1e-9 or d.max() > 1 + 1e-9:
            return 0.0, {"valid": False, "error": f"values outside [0,1]: min {d.min():.4f} max {d.max():.4f}"}, None
        d = np.clip(d, 0, 1)
        with contextlib.redirect_stdout(io.StringIO()):
            sc, tc, vfe = (float(v) for v in self.problem.simulate(d))
        valid = vfe <= 0.01 and sc > 0 and tc > 0
        score = 0.5 * self.sc_ref / sc + 0.5 * self.tc_ref / tc if valid else 0.0
        n_comp, largest = _components(d > 0.5)
        diag = {
            "valid": bool(valid),
            "score": round(float(score), 6),
            "structural_compliance": round(sc, 4),
            "thermal_compliance": round(tc, 4),
            "volume_fraction": round(float(d.mean()), 5),
            "volume_constraint": "0.30 +/- 0.01",
            "gray_fraction(0.05<x<0.95)": round(float(np.mean((d > 0.05) & (d < 0.95))), 4),
            "solid_components(x>0.5)": n_comp,
            "largest_component_share": round(largest, 4),
            "mean_density_near_supports": self._near(d, self.fixed),
            "mean_density_near_heat_sink": self._near(d, self.sink),
            "mean_density_near_load": self._near(d, self.load),
        }
        return score, diag, {"d": d, "sc": sc, "tc": tc, "valid": valid}

    def render(self, p, path):
        fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=100)
        ax.imshow(p["d"], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        ax.scatter(self.fixed[:, 1] - 0.5, self.fixed[:, 0] - 0.5, marker=">", s=140, color="#2a78d6", label="clamped support", zorder=3)
        ax.scatter(self.sink[:, 1] - 0.5, self.sink[:, 0] - 0.5, marker="s", s=60, color="#eda100", label="heat sink", zorder=4)
        for r, c in self.load:
            ax.annotate("", xy=(c - 0.5, r - 0.5), xytext=(c - 0.5, r + 6), arrowprops=dict(arrowstyle="-|>", color="#d03b3b", lw=2.5), annotation_clip=False)
        ax.legend(loc="upper right", fontsize=8)
        ax.set_title(f"density (black = solid)  struct. compl. {p['sc']:.2f}  thermal compl. {p['tc']:.2f}  {'valid' if p['valid'] else 'INVALID'}\nred arrow = load", fontsize=9)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


TASKS = {t.name: t for t in (CirclePacking26, Heilbronn11, Beams2DTask, Photonics2DTask, Thermoelastic2DTask)}
