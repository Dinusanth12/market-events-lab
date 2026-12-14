"""Study 1: which months does each name beat the S&P 500 in, and does any of it survive multiple testing?

13 tickers x 12 months = 156 tests. At p < 0.05, about 8 "discoveries" appear by pure chance, so a
cell only counts if it survives Benjamini-Hochberg at a 10% false discovery rate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import charts
from ..data import data_date, prices
from ..stats import bh, tstat

UNIVERSE = {"SPY": "S&P 500 (raw return)", "IWM": "Russell 2000", "XLY": "Consumer discretionary",
            "XRT": "Retail ETF", "AMZN": "Amazon", "WMT": "Walmart", "TGT": "Target", "BBY": "Best Buy",
            "COST": "Costco", "PLNT": "Planet Fitness", "NKE": "Nike", "LULU": "Lululemon", "PTON": "Peloton"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def monthly_excess(px: pd.DataFrame, today: pd.Timestamp | None = None) -> pd.DataFrame:
    """Monthly log return minus SPY's (SPY itself keeps its raw return). Partial months are dropped."""
    today = today if today is not None else pd.Timestamp.today().normalize()
    m = px.resample("ME").last()
    r = np.log(m).diff()
    r = r[r.index <= today]
    ex = r.sub(r["SPY"], axis=0)
    ex["SPY"] = r["SPY"]
    return ex


def scan(ex: pd.DataFrame) -> list[dict]:
    """One cell per ticker-month: the SPY-relative monthly excess, its t-test, and the beat share.
    The earnings-vs-calendar study reuses this so both read the same 156 cells from one path."""
    cells = []
    for tk in UNIVERSE:
        for mo in range(1, 13):
            x = ex.loc[ex.index.month == mo, tk].dropna().to_numpy()
            t, p = tstat(x)
            cells.append({"ticker": tk, "month": MONTHS[mo - 1], "mean": float(np.mean(x)) if len(x) else np.nan,
                          "t": t, "p": p, "n": int(len(x)), "beat_share": float((x > 0).mean()) if len(x) else np.nan})
    return cells


def run() -> dict:
    px = prices(list(UNIVERSE), start="2005-12-01")
    ex = monthly_excess(px)
    cells = scan(ex)
    for c, keep in zip(cells, bh([c["p"] for c in cells], q=0.10)):
        c["survives_fdr"] = bool(keep)
    raw = sum(1 for c in cells if c["p"] < 0.05)
    survivors = [c for c in cells if c["survives_fdr"]]
    img = _heatmap(cells)
    best = sorted([c for c in cells if c["ticker"] != "SPY" and c["n"] >= 8], key=lambda c: c["t"], reverse=True)[:3]
    return {"name": "seasonality", "title": "Which months each name beats the market",
            "data_through": data_date(px), "tests": len(cells), "raw_p05": raw,
            "expected_by_chance": round(0.05 * len(cells), 1), "survivors": survivors,
            "top_raw": best, "cells": cells, "img": img}


def _heatmap(cells: list[dict]) -> str:
    tickers = list(UNIVERSE)
    grid = np.full((len(tickers), 12), np.nan)
    for c in cells:
        grid[tickers.index(c["ticker"]), MONTHS.index(c["month"])] = c["mean"] * 100
    lim = np.nanpercentile(np.abs(grid), 95)
    f, ax = charts.fig(9.5, 6.2)
    ax.grid(False)
    im = ax.imshow(grid, cmap=charts.DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(12), MONTHS)
    ax.set_yticks(range(len(tickers)), [f"{t}  {UNIVERSE[t]}" for t in tickers])
    for c in cells:
        if c["survives_fdr"] or (c["p"] < 0.01):
            i, j = tickers.index(c["ticker"]), MONTHS.index(c["month"])
            ax.text(j, i, f"{c['mean'] * 100:+.1f}" + ("*" if c["survives_fdr"] else ""), ha="center",
                    va="center", fontsize=7.5, color=charts.INK)
    cb = f.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("average monthly return vs S&P 500 (%)", color=charts.INK2, fontsize=8.5)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, colors=charts.INK2, length=0)
    charts.title(ax, "Average return vs the S&P 500, by calendar month",
                 "Blue beat the market, red lagged. Labeled: p < 0.01; * also survives a 10% false discovery rate.")
    return charts.save(f, "seasonality_heatmap.png")
