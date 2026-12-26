"""One chart style for every study: thin marks, recessive axes, fixed categorical order, no dual axes.

The canvas is the dark Jarvis / arc-reactor palette shared across the portfolio, so a chart lifted out
of the page still reads as the same brand: a near-black surface, teal/blue/violet accent series, hairline
grid, and type that sits quietly against the ink.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

IMG = Path(__file__).resolve().parent.parent / "docs" / "img"

# Shared Jarvis palette. The surface matches the page --card so a figure melts into its panel.
SURFACE, INK, INK2, GRID = "#141d2e", "#eef3fb", "#8ea0bd", "#2a3a5a"
# Teal, blue, violet lead; the rest extend the ramp without ever implying a rank.
SERIES = ["#2de3b0", "#6a8bff", "#c77dff", "#ffd45e", "#ff6b7d", "#4fd1ff", "#9d7bff", "#7de3b0"]
NEUTRAL = "#1b2740"
# A cool-to-warm diverging map on the dark canvas: loss red through neutral to accent teal.
DIVERGING = LinearSegmentedColormap.from_list(
    "mel_div", ["#ff6b7d", "#b24a5a", "#3a2f45", NEUTRAL, "#2a4a5a", "#2bb48c", "#2de3b0"])


def fig(w: float = 9, h: float = 4.6):
    f, ax = plt.subplots(figsize=(w, h), dpi=130)
    f.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)
    return f, ax


def title(ax, head: str, sub: str = ""):
    ax.set_title(head, loc="left", fontsize=12.5, color=INK, fontweight="bold", pad=22 if sub else 10)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")


def save(f, name: str) -> str:
    IMG.mkdir(parents=True, exist_ok=True)
    f.tight_layout()
    f.savefig(IMG / name, facecolor=SURFACE)
    plt.close(f)
    return f"docs/img/{name}"
