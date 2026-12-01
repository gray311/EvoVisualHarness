"""The evidence check and the paired gate: called? relied on? helped?

Rollouts of the candidate and the incumbent share seeds, so each seed is a pair. On a discovery
task the "instances" a gate pairs over are these seeded rollouts: one task, many independent
searches.

* helped     - candidate vs incumbent, paired by seed. The discordant pairs ARE the fixes
               (candidate better) and the breaks (candidate worse); counted separately, because
               a break costs more than a miss (VisTA's +1 / -0.5 asymmetry).
* relied on  - the candidate rerun on the same seeds with every image it shows blanked
               (VisualNeedle's crop-black control). If blanking does not cost score, the images
               were not doing the work.
* called     - did rollouts actually receive images from the harness? A DIAGNOSTIC only: it can
               explain a rejection, never cause an acceptance. Rewarding use buys theatre
               (Pixel Reasoner).

The gate refuses outright when the seed count cannot reach alpha: with k paired seeds the
smallest one-sided sign-test p is 2^-k.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import comb

TIE = 1e-4   # scores closer than this are a tie; below the verifier's own reporting precision


def sign_p(wins: int, losses: int) -> float:
    n = wins + losses
    return 1.0 if n == 0 else sum(comb(n, i) for i in range(wins, n + 1)) / 2 ** n


def paired(a: dict[int, float], b: dict[int, float]) -> tuple[int, int, int, float, float]:
    """(wins, losses, ties, p, mean diff) of a over b on shared seeds."""
    seeds = sorted(set(a) & set(b))
    w = sum(1 for s in seeds if a[s] - b[s] > TIE)
    l = sum(1 for s in seeds if b[s] - a[s] > TIE)
    d = (sum(a[s] - b[s] for s in seeds) / len(seeds)) if seeds else 0.0
    return w, l, len(seeds) - w - l, sign_p(w, l), d


# EVH_GATE_UNIT=question: on one-question tasks the passes of a question are not independent evidence - a
# candidate that fixes two questions gets six "fixes" from three passes and p ~ 0.016. Averaging the passes of
# each question makes the question the unit of the sign test.
GATE_UNIT = __import__("os").environ.get("EVH_GATE_UNIT", "seed")


def by_seed(rollouts: list[dict]) -> dict[int, float]:
    """Best score per seed (or, with EVH_GATE_UNIT=question, mean score per question), crashed rollouts
    excluded - a transport failure is not a zero."""
    ok = [r for r in rollouts if not r.get("crashed")]
    if GATE_UNIT == "question" and ok and all("task_id" in r for r in ok):
        acc: dict[int, list[float]] = {}
        for r in ok:
            acc.setdefault(int(r["task_id"]), []).append(float(r["best_score"]))
        return {q: sum(v) / len(v) for q, v in acc.items()}
    return {r["seed"]: float(r["best_score"]) for r in ok}


@dataclass
class Evidence:
    k: int
    fixes: int
    breaks: int
    ties: int
    p_helped: float
    mean_gain: float
    helped: bool
    called: bool
    images_per_rollout: float
    relied_on: bool | None          # None when there were no images to blank
    blank_drop: float | None
    p_relied: float | None
    cell: str
    accept: bool
    reason: str

    def as_dict(self) -> dict:
        return asdict(self)


def assess(candidate: list[dict], incumbent: list[dict], blanked: list[dict] | None,
           alpha: float = 0.125) -> Evidence:
    cand, inc = by_seed(candidate), by_seed(incumbent)
    w, l, t, p, gain = paired(cand, inc)
    k = w + l + t
    floor = 2.0 ** -k if k else 1.0
    helped = k > 0 and w > l and gain > 0 and p <= alpha
    ok_rollouts = [r for r in candidate if not r.get("crashed")]
    # visual use = images shown, plus (one-question tasks) tool calls that read the question image and
    # answered in text: a pixel count or a traced path is visual input the blanked rerun must remove too
    imgs = (sum(r["images_shown"] + r.get("visual_reads", 0) for r in ok_rollouts) / len(ok_rollouts)) if ok_rollouts else 0.0
    called = imgs >= 0.5
    relied, drop, p_rel = None, None, None
    if called and blanked is not None:
        bl = by_seed(blanked)
        rw, rl, _, p_rel, drop = paired(cand, bl)
        relied = rw > rl and drop > 0 and p_rel <= max(alpha, 0.25)
    # the five cells of the diagnosis table
    harmful = (called and blanked is not None and drop is not None and drop < 0
               and sign_p(*paired(by_seed(blanked), cand)[:2]) <= max(alpha, 0.25))
    if not called:
        cell = "no visual use" if helped else "reluctance-or-text-only"
    elif harmful:
        cell = "harmful images"   # blanking IMPROVED the score: the images were used and cost score
    elif relied is None:
        cell = "unchecked"
    elif not relied and not helped:
        cell = "decoration"
    elif not relied and helped:
        cell = "gain without the pixels"   # i.e. without DEMONSTRATED dependence on the pixels
    elif relied and not helped:
        cell = "misleading" if gain < 0 else "relied on, not enough"
    else:
        cell = "accept"
    if floor > alpha:
        accept, reason = False, f"gate cannot decide: {k} paired seeds give a floor of p={floor:.3f} > alpha {alpha}"
    elif not helped:
        accept, reason = False, f"not helped: {w} fixes, {l} breaks, {t} ties, p={p:.3f}, mean gain {gain:+.4f}"
    elif harmful:
        accept, reason = False, (f"its images are harmful: blanking them IMPROVED the mean by {-(drop or 0.0):+.4f} "
                                 f"- the executor used the images and did worse for it")
    elif called and relied is False:
        # Worded as "not demonstrated", not "did nothing": at small k a real but inconsistent
        # dependence on the images (a positive mean drop with a large p) fails this test too.
        accept, reason = False, (f"helped, but reliance on its images was not demonstrated: blanking them "
                                 f"changed the mean by {-(drop or 0.0):+.4f} with p={p_rel:.3f} - the gain "
                                 f"cannot be attributed to the visual content")
    else:
        accept = True
        reason = (f"helped: {w} fixes, {l} breaks, p={p:.3f}, mean gain {gain:+.4f}"
                  + ("; relied on its images" if relied else "; non-visual improvement"))
    return Evidence(k, w, l, t, p, gain, helped, called, round(imgs, 2), relied, drop, p_rel, cell,
                    accept, reason)
