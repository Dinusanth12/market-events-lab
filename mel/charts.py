"""One chart style for every study: thin marks, recessive axes, fixed categorical order, no dual axes."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

IMG = Path(__file__).resolve().parent.parent / "docs" / "img"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
NEUTRAL = "#f0efec"
DIVERGING = LinearSegmentedColormap.from_list("mel_div", ["#b8322f", "#e34948", "#f3b5b2", NEUTRAL,
                                                         "#9ec5f4", "#2a78d6", "#184f95"])


def fig(w: float = 9, h: float = 4.6):
    f, ax = plt.subplots(figsize=(w, h), dpi=130)
    f.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=0.6)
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
