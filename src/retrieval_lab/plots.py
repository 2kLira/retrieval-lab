"""README figures, rendered from results/metrics-<backend>.json.

Two figures, each titled with its finding:

* ``retrieval.png``: every system as a dot with its 95% bootstrap interval, top-1 and top-5,
  so differences inside the noise look like what they are.
* ``abstention.png``: the answer/refuse tradeoff of the gate on the test set.

Monochrome on purpose: the shipped system is marked by ink and weight, never by colour.
Uses the object-oriented Figure API, so no GUI backend or global pyplot state is involved.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .config import DEFAULT, Config

__all__ = ["render"]

INK, MID, LIGHT, RULE = "#111111", "#8C8C8C", "#C8C8C8", "#E6E6E6"
FONT_DIR = Path(__file__).parent / "fonts"
WIDTH = 7.2  # inches, about the width of a GitHub README column at 2x


def _setup() -> None:
    for path in FONT_DIR.glob("*.ttf"):
        font_manager.fontManager.addfont(str(path))
    mpl.rcParams.update(
        {
            "font.family": ["IBM Plex Sans", "DejaVu Sans"],
            "font.size": 8.5,
            "text.color": INK,
            "axes.linewidth": 0.6,
            "axes.edgecolor": INK,
            "axes.labelcolor": MID,
            "xtick.color": MID,
            "ytick.color": INK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 220,
        }
    )


def _x100(v: float) -> str:
    return f"{round(v * 100)}"


def _title(fig: Figure, title: str, subtitle: str) -> None:
    fig.text(0.0, 1.06, title, fontsize=10.5, fontweight=600, color=INK, ha="left", va="bottom")
    fig.text(0.0, 1.015, subtitle, fontsize=8.5, color=MID, ha="left", va="bottom")


def _dot_panel(ax: Axes, m: dict[str, Any], metric: str, label: str, shipped: str) -> None:
    runs = m["runs"]
    ci = m["significance"][metric]["ci"]
    ys = list(range(len(runs)))[::-1]
    baseline = next(r for r in runs if r["system"] == "BM25")[metric]
    ax.axvline(baseline, color=LIGHT, lw=0.6, dashes=(2, 2), zorder=0)
    for y, r in zip(ys, runs, strict=True):
        lo, hi = ci[r["system"]]
        is_shipped = r["system"] == shipped
        color = INK if is_shipped else MID
        ax.hlines(y, lo, hi, color=color, lw=1.1)
        ax.plot(r[metric], y, "o", ms=4.2, mfc=color if is_shipped else "#FFFFFF", mec=color, mew=1.0)
        ax.text(hi + 0.012, y, _x100(r[metric]), va="center", fontsize=7.5, color=color,
                fontweight=600 if is_shipped else 400)  # fmt: skip
    ax.axhline(0.5, color=RULE, lw=0.6)  # separates the shipped row from the ablations
    ax.set_xlim(0.35, 1.02)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0], ["40", "60", "80", "100"])
    ax.set_ylim(-0.75, len(runs) - 0.4)
    ax.grid(axis="x", color=RULE, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(label, loc="left", fontsize=8.5, fontweight=500, color=INK, pad=6)
    ax.text(baseline, -0.58, " keyword baseline", fontsize=7, color=MID, va="bottom")


def _systems_figure(m: dict[str, Any], out: Path) -> Path:
    runs = m["runs"]
    shipped = runs[-1]["system"]
    fig = Figure(figsize=(WIDTH, 3.4))
    left, right = fig.subplots(1, 2, sharey=True, gridspec_kw={"wspace": 0.08})
    _dot_panel(left, m, "hit@1", "Right passage ranked first (%)", shipped)
    _dot_panel(right, m, "recall@5", "Right passage in the top 5 (%)", shipped)
    left.set_yticks(list(range(len(runs)))[::-1], [r["system"] for r in runs])
    for tick in left.get_yticklabels():
        tick.set_fontweight(600 if tick.get_text() == shipped else 400)

    final = runs[-1]
    sig = m["significance"]["hit@1"][f"{shipped} vs BM25"]
    lo, hi = sig["ci"]
    _title(
        fig,
        f"The shipped system ranks the right passage first {_x100(final['hit@1'])}% of the time, "
        f"{_x100(sig['diff'])} points above keyword search (95% CI {lo * 100:+.0f} to {hi * 100:+.0f})",
        f"{m['n_questions']} held-out test questions. Lines are 95% bootstrap intervals; "
        "rows whose intervals overlap are not distinguishable at this sample size.",
    )
    fig.savefig(out, bbox_inches="tight")
    return out


def _abstention_figure(m: dict[str, Any], out: Path) -> Path:
    ab = m["abstention"]
    n_neg = ab["n_unanswerable"]
    trade = sorted(ab["tradeoff"], key=lambda t: t["answerable_kept"])
    fig = Figure(figsize=(WIDTH, 2.9))
    ax = fig.subplots()
    xs = [t["answerable_kept"] for t in trade]
    ys = [t["unanswerable_abstained"] for t in trade]
    ax.plot(xs, ys, color=LIGHT, lw=0.8, zorder=1)
    ax.plot(xs, ys, "o", ms=3.5, color=INK, zorder=2)
    kept, refused = ab["answerable_kept"], ab["unanswerable_abstained"]
    ax.plot([kept], [refused], "o", ms=6.5, mfc=INK, mec=INK, zorder=3)
    ax.annotate(
        f"shipped threshold: answers {_x100(kept)}%, refuses {round(refused * n_neg)} of {n_neg}",
        (kept, refused), xytext=(8, 6), textcoords="offset points", fontsize=7.5, color=INK,
    )  # fmt: skip
    lo, hi = ab["auroc_classifier_ci"]
    ax.text(1.0, 1.0, f"AUROC {ab['auroc_classifier']:.2f} (95% CI {lo:.2f} to {hi:.2f})",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=MID)  # fmt: skip
    ax.set_xlim(min(0.7, min(xs) - 0.02), 1.0)
    ax.set_ylim(0, 1.02)
    steps = [0, 0.25, 0.5, 0.75, 1.0]
    ax.set_yticks(steps, [f"{round(s * n_neg)} of {n_neg}" for s in steps])
    ax.set_xticks([0.7, 0.8, 0.9, 1.0], ["70%", "80%", "90%", "100%"])
    ax.set_xlabel("answerable test questions answered")
    ax.set_ylabel("unanswerable questions refused")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    _title(
        fig,
        f"The gate answers {_x100(kept)}% of answerable questions and refuses "
        f"{round(refused * n_neg)} of the {n_neg} that have no answer",
        f"Each point is one threshold, chosen on the dev set. With {n_neg} negatives, "
        f"each step is {100 / n_neg:.0f} points.",
    )
    fig.savefig(out, bbox_inches="tight")
    return out


def render(backend: str = "offline", config: Config = DEFAULT) -> list[Path]:
    _setup()
    results = config.paths.results
    m = json.loads((results / f"metrics-{backend}.json").read_text(encoding="utf-8"))
    suffix = "" if backend == "offline" else f"-{backend}"
    return [
        _systems_figure(m, results / f"retrieval{suffix}.png"),
        _abstention_figure(m, results / f"abstention{suffix}.png"),
    ]
