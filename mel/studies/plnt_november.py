"""Study 5: is Planet Fitness's one surviving November edge an earnings effect or a calendar one?

Study 1 scans 156 ticker-by-month cells and finds exactly one that survives a 10% false discovery
rate: Planet Fitness in November. Planet Fitness reports its third quarter in early November, so this
splits each November's excess return into the two sessions around that report and all the other
sessions. If the whole edge sits in the report window it is an earnings effect; if the rest of the
month also pays it is a calendar one.

Two measurements:
  1. An exact decomposition of the same SPY-relative monthly excess study 1 uses (daily log returns
     over November sum to the month's return), so the report-window and rest-of-month pieces add back
     to the published cell. Tested with t-tests and bootstrap intervals.
  2. A beta-adjusted cross-check: a market-model event study on the November reports, with an empirical
     p-value against non-event Fridays, to confirm the window return is abnormal and not just beta.

Report dates come from the free yfinance earnings feed, cached under data/events/ so the split rebuilds
with no network call. In-sample: this cell was picked out by a 156-cell scan, so it is a description of
one history, not a forward prediction.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import charts
from ..data import data_date, prices
from ..dates import first_on_or_after, fridays
from ..eventstudy import run as event_study
from ..stats import bootstrap_ci, tstat

TICKER, MARKET, MONTH = "PLNT", "SPY", 11
REPORTS = Path(__file__).resolve().parent.parent.parent / "data" / "events" / "plnt_reports.csv"
WIN = {"reaction": (0, 1), "drift": (2, 10)}
BARS = [("full", "Full November"), ("earn", "The report window (2 sessions)"), ("rest", "The rest of November")]


def report_dates() -> pd.DataFrame:
    df = pd.read_csv(REPORTS, comment="#")
    df["report_date"] = pd.to_datetime(df["report_date"])
    return df


def reaction_day(index: pd.DatetimeIndex, report_date: pd.Timestamp, after_close: bool):
    """First trading day that can react: the next session for an after-close report, else the same day."""
    base = report_date + pd.Timedelta(days=1) if after_close else report_date
    pos = first_on_or_after(index, base)
    return (pos, index[pos]) if pos is not None and pos + 1 < len(index) else (None, None)


def _windows(index: pd.DatetimeIndex) -> dict[int, list]:
    """Year -> the report-window trading days that fall in November (empty list if the report was not in November)."""
    out = {}
    for _, r in report_dates().iterrows():
        pos, _ = reaction_day(index, r["report_date"], bool(r["after_close"]))
        if pos is None:
            continue
        win = [index[pos], index[pos + 1]]
        out[int(r["report_date"].year)] = [d for d in win if d.month == MONTH]
    return out


def decompose(ex: pd.Series, windows: dict[int, list]) -> pd.DataFrame:
    """Per November: total SPY-relative excess, the part in the report window, and the rest."""
    rows = []
    for y in sorted(set(ex.index.year)):
        nov = ex[(ex.index.year == y) & (ex.index.month == MONTH)]
        if len(nov) < 15:                                   # a part-formed November is not a data point
            continue
        total = float(nov.sum())
        if y in windows:
            earn = float(nov[nov.index.isin(windows[y])].sum())
            rows.append({"year": y, "total": total, "earn": earn, "rest": total - earn, "has_report": True})
        else:
            rows.append({"year": y, "total": total, "earn": np.nan, "rest": np.nan, "has_report": False})
    return pd.DataFrame(rows)


def _cell(x: np.ndarray) -> dict:
    t, p = tstat(x)
    lo, hi = bootstrap_ci(x)
    return {"n": int(len(x)), "mean": float(np.mean(x)), "t": t, "p": p, "ci90": [lo, hi]}


def run() -> dict:
    px = prices([TICKER, MARKET], start="2005-12-01")
    r = np.log(px).diff()
    ex = (r[TICKER] - r[MARKET]).dropna()                   # daily SPY-relative excess log return
    windows = _windows(ex.index)
    df = decompose(ex, windows)
    rep = df[df["has_report"]]
    decomp = {k: _cell(rep[k].to_numpy()) for k in ("total", "earn", "rest")}
    decomp["earn_share"] = (decomp["earn"]["mean"] / decomp["total"]["mean"]) if decomp["total"]["mean"] else np.nan
    full = {"n": int(len(df)), "mean": float(df["total"].mean()), "missing": int((~df["has_report"]).sum())}

    events = [(TICKER, w[0]) for y, w in sorted(windows.items()) if w]      # November report reaction days
    last = int(ex.index.year.max())
    es = event_study(px, MARKET, events, WIN, path=(-5, 20), placebo_days=fridays(2016, last), draws=3000)
    event = {"n": es["n"], "reaction": es["windows"].get("reaction", {}), "drift": es["windows"].get("drift", {})}

    img = _chart(decomp)
    return {"name": "plnt_november", "title": "Why Planet Fitness beats the market every November",
            "data_through": data_date(px), "full": full, "decomp": decomp, "event": event,
            "years": [{k: (None if v != v else v) for k, v in row.items()} for row in rep.to_dict("records")],
            "img": img}


def _chart(decomp: dict) -> str:
    vals = [decomp["total"], decomp["earn"], decomp["rest"]]
    colors = [charts.INK2, charts.SERIES[0], charts.SERIES[1]]
    labels = [b[1] for b in BARS]
    y = np.arange(len(vals))[::-1]                          # full on top
    f, ax = charts.fig(9.5, 3.9)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    for yi, v, c in zip(y, vals, colors):
        m = v["mean"] * 100
        lo, hi = v["ci90"][0] * 100, v["ci90"][1] * 100
        ax.barh(yi, m, height=0.6, color=c, zorder=3)
        ax.plot([lo, hi], [yi, yi], color=charts.INK, lw=1.3, zorder=4)
        ha = "left" if m >= 0 else "right"
        off = 6 if m >= 0 else -6
        ax.annotate(f"{m:+.1f}%", (hi if m >= 0 else lo, yi), xytext=(off, 0), textcoords="offset points",
                    va="center", ha=ha, fontsize=9.5, color=charts.INK, fontweight="bold")
    ax.axvline(0, color=charts.INK2, lw=0.9)
    ax.set_yticks(y, labels)
    ax.set_xlabel("average November excess return vs the S&P 500 (%)", color=charts.INK2, fontsize=9)
    pad = max(abs(v["ci90"][0]) for v in vals) * 100
    ax.set_xlim(min(0, min(v["ci90"][0] * 100 for v in vals)) - 3, max(v["ci90"][1] * 100 for v in vals) + pad + 3)
    charts.title(ax, "Where Planet Fitness's November edge comes from",
                 f"Average over {decomp['total']['n']} Novembers on file. Whiskers are 90% bootstrap intervals. In-sample.")
    return charts.save(f, "plnt_november.png")
