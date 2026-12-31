"""Study 16: does Planet Fitness give a beat back outside its Q3 report?

Study 13 (plnt_quarters) found the Q3 report, which lands in November, is the one quarter whose
report-day reaction stands apart, and it reads as a run of beats. The other three reports - the
full-year print in February (fiscal Q4), Q1 in May and Q2 in August - average a small negative
report-day reaction even though Planet Fitness beats the Street in most of those quarters. Two readings
fit that average: either the stock systematically sells an in-line or beating print outside Q3 (a
give-back), or the negative mean is just the two pandemic-era misses (2020-2021), whose large negative
EPS surprises drag it down.

This study separates the two. For each fiscal quarter it regresses the report-day reaction (day 0 to 1,
market-model abnormal return vs the S&P 500) on the reported EPS surprise, giving a beat sensitivity
(the slope, abnormal return per point of surprise) and an in-line reaction (the intercept, the fitted
move at a zero-surprise print). A surprise-label permutation is the significance test on each slope,
with a 10% false discovery rate across the four quarters as the multiple-testing control. Then the
give-back is tested directly on beats only (surprise > 0), which excludes the misses by construction:
the mean report-day reaction to a non-Q3 beat, with an empirical placebo p against non-event Fridays,
says whether beating outside Q3 still loses money, or whether the negative averages were the misses.

In-sample: these quarters were singled out by study 13, so this describes one history, not a forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import charts
from ..data import data_date, prices
from ..dates import fridays
from ..eventstudy import run as event_study
from ..stats import bh
from .plnt_quarters import (MARKET, QNAME, QORDER, TICKER, load_reports, reaction_date)

WIN = {"reaction": (0, 1)}


def ols(x, y) -> tuple[float, float, float]:
    """Ordinary least squares y = intercept + slope*x. Returns (slope, intercept, r2); slope and r2 are
    nan when x has no spread (every surprise identical) or fewer than two points."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 2 or np.ptp(x) == 0:
        return float("nan"), (float(y.mean()) if n else float("nan")), float("nan")
    xm, ym = x.mean(), y.mean()
    sxx = ((x - xm) ** 2).sum()
    slope = ((x - xm) * (y - ym)).sum() / sxx
    intercept = ym - slope * xm
    ss_tot = ((y - ym) ** 2).sum()
    r2 = 1.0 - ((y - (intercept + slope * x)) ** 2).sum() / ss_tot if ss_tot > 0 else float("nan")
    return float(slope), float(intercept), float(r2)


def slope_perm_p(x, y, draws: int = 20000, seed: int = 13) -> float:
    """Two-sided permutation p for the OLS slope. The surprise labels are reshuffled against the
    reactions and the slope refit each draw, so the null is that the reported surprise carries no
    information about the report-day reaction. Returns nan when x has no spread or fewer than three
    points."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 3 or np.ptp(x) == 0:
        return float("nan")
    obs = abs(ols(x, y)[0])
    xc = x - x.mean()
    sxx = (xc ** 2).sum()
    rng = np.random.default_rng(seed)
    order = np.argsort(rng.random((draws, n)), axis=1)         # a random label assignment per draw
    yp = y[order]
    slopes = (xc * (yp - yp.mean(axis=1, keepdims=True))).sum(axis=1) / sxx
    return (1 + int(np.sum(np.abs(slopes) >= obs - 1e-12))) / (1 + draws)


def _reactions(px, df, placebo) -> pd.DataFrame:
    """Report-day reaction (day 0 to 1, market-model abnormal return vs the S&P 500) and EPS surprise
    per Planet Fitness report, labelled by fiscal quarter."""
    df = df.copy()
    df["event_date"] = [reaction_date(r.report_date, bool(r.after_close)) for r in df.itertuples()]
    events = [(TICKER, d) for d in df["event_date"]]
    es = event_study(px, MARKET, events, WIN, path=(-5, 20), placebo_days=placebo, draws=3000)
    tbl = es["table"]
    car = {e: float(c) for e, c in zip(tbl["event"], tbl["car_reaction"])} if len(tbl) else {}
    rows = []
    for r in df.itertuples():
        e = str(pd.Timestamp(r.event_date).date())
        if e in car:
            rows.append({"quarter": r.quarter, "is_q3": r.quarter == "Q3", "car": car[e],
                         "surprise": float(r.surprise), "event": e,
                         "year": int(pd.Timestamp(r.report_date).year)})
    return pd.DataFrame(rows)


def _beat_block(px, sub, placebo, draws: int = 5000) -> dict:
    """Event study over just the beats (surprise > 0) in `sub`, so the placebo p is a direct test of
    whether beating still moves the stock abnormally, with the misses excluded by construction."""
    beats = sub[sub["surprise"] > 0]
    events = [(TICKER, pd.Timestamp(e)) for e in beats["event"]]
    es = event_study(px, MARKET, events, WIN, path=(-5, 20), placebo_days=placebo, draws=draws)
    react = es["windows"].get("reaction", {})
    return {"n": int(len(beats)), "mean": react.get("caar"), "p": react.get("p"),
            "p_placebo": react.get("p_placebo"), "positive_share": react.get("positive_share"),
            "window": [0, 1]}


def run() -> dict:
    df = load_reports()
    px = prices([TICKER, MARKET], start="2005-12-01")
    last = int(px.index.year.max())
    placebo = fridays(2016, last)
    data = _reactions(px, df, placebo)
    span = f"{int(data['event'].min()[:4])}-{last}" if len(data) else "n/a"

    quarters = []
    for q in QORDER:
        sub = data[data["quarter"] == q]
        x, y = sub["surprise"].to_numpy(), sub["car"].to_numpy()
        slope, intercept, r2 = ols(x, y)
        quarters.append({
            "q": q, "label": QNAME[q], "is_q3": q == "Q3", "n": int(len(sub)),
            "slope": slope, "intercept": intercept, "r2": r2, "p": slope_perm_p(x, y),
            "mean_surprise": float(np.nanmean(x)) if len(x) else float("nan"),
            "mean_car": float(np.nanmean(y)) if len(y) else float("nan"),
            "beat_share": float(np.mean(x > 0)) if len(x) else float("nan")})
    survive = bh([q["p"] for q in quarters], q=0.10)
    for q, s in zip(quarters, survive):
        q["survives_fdr"] = bool(s)

    nonq3 = data[~data["is_q3"]]
    q3 = data[data["is_q3"]]
    ns, ni, _ = ols(nonq3["surprise"].to_numpy(), nonq3["car"].to_numpy())
    pooled = {"slope": ns, "intercept": ni, "p": slope_perm_p(nonq3["surprise"].to_numpy(), nonq3["car"].to_numpy()),
              "n": int(len(nonq3)), "raw_mean": float(nonq3["car"].mean()) if len(nonq3) else float("nan"),
              "beat": _beat_block(px, nonq3, placebo), "q3_beat": _beat_block(px, q3, placebo)}

    img = _chart(data, quarters, pooled)
    return {"name": "plnt_beat",
            "title": "Does Planet Fitness give a beat back outside its November report?",
            "data_through": data_date(px), "span": span, "n_events": int(len(data)),
            "quarters": quarters, "pooled": pooled, "img": img}


def _fitline(ax, x, slope, intercept, color):
    if slope != slope or intercept != intercept:
        return
    xs = np.array([x.min(), x.max()], dtype=float)
    ax.plot(xs, (intercept + slope * xs) * 100, color=color, lw=1.6, zorder=2, alpha=0.9)


def _scatter(ax, data, pooled):
    """Report-day reaction vs EPS surprise, Q3 reports in teal and the other quarters in blue, with each
    group's regression line."""
    nq = data[~data["is_q3"]]
    q3 = data[data["is_q3"]]
    ax.scatter(nq["surprise"], nq["car"] * 100, s=42, color=charts.SERIES[1], edgecolors=charts.SURFACE,
               linewidths=0.8, zorder=3, label=f"Feb / May / Aug (n={len(nq)})")
    ax.scatter(q3["surprise"], q3["car"] * 100, s=42, color=charts.SERIES[0], edgecolors=charts.SURFACE,
               linewidths=0.8, zorder=3, label=f"November, Q3 (n={len(q3)})")
    _fitline(ax, nq["surprise"].to_numpy(), pooled["slope"], pooled["intercept"], charts.SERIES[1])
    q3s, q3i, _ = ols(q3["surprise"].to_numpy(), q3["car"].to_numpy())
    _fitline(ax, q3["surprise"].to_numpy(), q3s, q3i, charts.SERIES[0])
    ax.axhline(0, color=charts.INK2, lw=0.9, zorder=1)
    ax.axvline(0, color=charts.INK2, lw=0.9, ls=":", zorder=1)


def _chart(data, quarters, pooled) -> str:
    import matplotlib.pyplot as plt
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.7), dpi=130)
    f.patch.set_facecolor(charts.SURFACE)
    for ax in (ax1, ax2):
        ax.set_facecolor(charts.SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(charts.GRID)
        ax.tick_params(colors=charts.INK2, labelsize=9, length=0)
        ax.grid(True, color=charts.GRID, linewidth=0.6, alpha=0.55)
        ax.set_axisbelow(True)

    # Both panels draw the SAME points and the SAME full-sample regression lines; the right panel only
    # zooms its axes onto the beats, where a give-back would show as points and a fit line below zero.
    _scatter(ax1, data, pooled)
    ax1.set_xlabel("reported EPS surprise (%)", color=charts.INK2, fontsize=9)
    ax1.set_ylabel("report-day reaction, day 0 to 1, abnormal vs the S&P 500 (%)",
                   color=charts.INK2, fontsize=9)
    ax1.legend(loc="lower right", fontsize=8.5, framealpha=0, labelcolor=charts.INK)
    ax1.set_title("All reports", loc="left", fontsize=10.5, color=charts.INK, fontweight="bold")

    _scatter(ax2, data, pooled)
    beats = data[data["surprise"] > 0]
    bcar = beats["car"].to_numpy() * 100
    pad = max(2.0, (bcar.max() - bcar.min()) * 0.12)
    ax2.set_xlim(-2, float(beats["surprise"].max()) * 1.08)
    ax2.set_ylim(bcar.min() - pad, bcar.max() + pad)
    ax2.set_xlabel("reported EPS surprise (%)", color=charts.INK2, fontsize=9)
    ax2.set_title("Beats only (surprise > 0), zoomed", loc="left", fontsize=10.5,
                  color=charts.INK, fontweight="bold")
    if ax2.get_legend():
        ax2.get_legend().remove()

    f.suptitle("Planet Fitness: does a beat get sold outside the November report?", x=0.012, y=0.99,
               ha="left", fontsize=12.5, color=charts.INK, fontweight="bold")
    f.text(0.012, 0.935, "Report-day reaction against the reported EPS surprise. The right panel zooms "
           "into the beats, where a give-back would show as points below zero. In-sample.",
           ha="left", fontsize=9, color=charts.INK2)
    charts.IMG.mkdir(parents=True, exist_ok=True)
    f.tight_layout(rect=(0, 0, 1, 0.9))
    f.savefig(charts.IMG / "plnt_beat.png", facecolor=charts.SURFACE)
    plt.close(f)
    return "docs/img/plnt_beat.png"
