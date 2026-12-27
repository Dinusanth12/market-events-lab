"""Study 12: which of study 1's monthly edges are really earnings dates wearing a calendar costume?

Study 5 took the one seasonality cell that survives a false discovery rate (Planet Fitness in
November) and showed its whole edge sits in the two sessions around the November earnings report.
This generalizes that split to every ticker-month cell study 1 flags at p < 0.05: strip the report
window from each one and retest the rest of the month, to count how many apparent seasonal effects
are just an earnings date landing on the calendar every year.

Method, the same exact decomposition study 5 uses, now for any month:
  - Daily SPY-relative excess log returns sum over a calendar month to study 1's monthly cell, so the
    month splits exactly into the report-window sessions and the rest, year by year, and the two add
    back to the published cell on every year study 1 counted.
  - The report window is the reaction day and the session after it (two sessions), from the free
    yfinance earnings feed, the same window study 5 and the earnings study use.
  - Each piece is retested with a t-test across years; Benjamini-Hochberg at a 10% false discovery
    rate guards the rest-of-month returns against the multiple testing of looking at several cells.
  - A beta-adjusted cross-check, the same one study 5 runs for Planet Fitness: a market-model event
    study on the month's report windows (an estimated beta, not beta of one), with an empirical p-value
    against non-event sessions, to confirm the stripped window is genuinely abnormal and the "earnings
    in disguise" verdict is not a beta-of-one artifact of the SPY-relative decomposition.

A cell is read as an earnings effect when the month is significant but the rest of it is not once the
report window is removed; a calendar effect when the rest of the month stays significant on its own;
and neither when the company does not report in that month at all, so there is nothing to strip. Index
and sector-ETF cells carry no single company, so they are reported but not decomposed. In-sample: the
cells were picked out by a 156-cell scan, so this describes one history, not a forward prediction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import charts
from ..data import data_date, prices
from ..dates import first_on_or_after, fridays
from ..eventstudy import run as event_study
from ..stats import bh, bootstrap_ci, tstat
from .earnings import earnings_dates, reaction_day
from .seasonality import MONTHS, UNIVERSE, monthly_excess, scan

MARKET = "SPY"
NOT_SINGLE = {"SPY", "IWM", "XLY", "XRT"}        # the index and sector ETFs: no single company reports
WIN_K = 1                                        # report window = reaction day plus the next session


def report_window_days(index: pd.DatetimeIndex, ticker: str) -> set:
    """Every trading day inside a report reaction window (day 0 and day 1) across the ticker's feed."""
    days = set()
    for _, r in earnings_dates(ticker).iterrows():
        pos = first_on_or_after(index, reaction_day(r["when"]))
        if pos is None or pos + WIN_K >= len(index):
            continue
        for j in range(WIN_K + 1):
            days.add(index[pos + j])
    return days


def report_events(index: pd.DatetimeIndex, ticker: str, month: int) -> list[tuple[str, pd.Timestamp]]:
    """The report reaction day-0 sessions (ticker, day) that fall in `month` - the exact windows
    decompose_month strips, handed to the market model as events so the stripped piece can be
    confirmed abnormal with an estimated beta rather than the decomposition's beta of one."""
    events = []
    for _, r in earnings_dates(ticker).iterrows():
        pos = first_on_or_after(index, reaction_day(r["when"]))
        if pos is None or pos + WIN_K >= len(index):
            continue
        if index[pos].month == month:
            events.append((ticker, index[pos]))
    return events


def market_model(px: pd.DataFrame, ticker: str, month: int, index: pd.DatetimeIndex) -> dict | None:
    """Beta-adjusted cross-check for a single-stock cell: a market-model event study over the month's
    report windows, with an empirical p against non-event Fridays (the flagged month excluded, as study
    5 excludes November), so an earnings verdict rests on an abnormal window and not just beta of one."""
    events = report_events(index, ticker, month)
    if not events:
        return None
    y0, y1 = int(index.year.min()) + 1, int(index.year.max())
    placebo = [d for d in fridays(y0, y1, range(1, 13)) if d.month != month]
    es = event_study(px, MARKET, events, {"window": (0, WIN_K)}, path=(-5, 20),
                     placebo_days=placebo, draws=3000)
    w = es["windows"].get("window")
    if not w:
        return None
    p_plac = w.get("p_placebo")
    return {"n": es["n"], "caar": w["caar"], "t": w["t"], "p": w["p"], "p_placebo": p_plac,
            "confirms": bool(p_plac is not None and p_plac < 0.05)}


def decompose_month(ex: pd.Series, month: int, win_days: set) -> pd.DataFrame:
    """Per year with a full month: the month's total SPY-relative excess, the part in the report
    window, and the rest. earn + rest = total every year, so the split reconstructs study 1's cell."""
    rows = []
    for y in sorted(set(ex.index.year)):
        m = ex[(ex.index.year == y) & (ex.index.month == month)]
        if len(m) < 15:                                     # a part-formed month is not a data point
            continue
        total = float(m.sum())
        win = m[m.index.isin(win_days)]
        rows.append({"year": int(y), "total": total, "earn": float(win.sum()),
                     "rest": total - float(win.sum()), "n_win": int(len(win))})
    return pd.DataFrame(rows)


def _cell(x: np.ndarray) -> dict:
    t, p = tstat(x)
    lo, hi = bootstrap_ci(x)
    return {"n": int(len(x)), "mean": float(np.mean(x)) if len(x) else np.nan, "t": t, "p": p, "ci90": [lo, hi]}


def _real(p) -> bool:
    return p == p and p < 0.05


def classify(rest_p: float, n_report_years: int) -> str:
    """The verdict for a single-stock cell that study 1 flagged at p < 0.05."""
    if n_report_years == 0:
        return "no_report"                                  # nothing to strip: the edge is not earnings
    return "survives" if _real(rest_p) else "earnings"


def _analyze(cell: dict, df: pd.DataFrame) -> dict:
    total, earn, rest = _cell(df["total"].to_numpy()), _cell(df["earn"].to_numpy()), _cell(df["rest"].to_numpy())
    n_report_years = int((df["n_win"] > 0).sum())
    out = {"ticker": cell["ticker"], "month": cell["month"], "kind": "single",
           "cell_mean": cell["mean"], "cell_p": cell["p"], "cell_n": cell["n"], "cell_beat": cell["beat_share"],
           "survives_fdr": bool(cell.get("survives_fdr")),
           "n_years": int(len(df)), "n_report_years": n_report_years,
           "n_missing": int(len(df) - n_report_years),
           "total": total, "earn": earn, "rest": rest,
           "verdict": classify(rest["p"], n_report_years)}
    return out


def _index_cell(cell: dict) -> dict:
    return {"ticker": cell["ticker"], "month": cell["month"], "kind": "index",
            "cell_mean": cell["mean"], "cell_p": cell["p"], "cell_n": cell["n"], "cell_beat": cell["beat_share"],
            "survives_fdr": bool(cell.get("survives_fdr")), "n_report_years": 0, "verdict": "index"}


def run() -> dict:
    px = prices(list(UNIVERSE), start="2005-12-01")
    ex_m = monthly_excess(px)
    cells = scan(ex_m)
    for c, keep in zip(cells, bh([c["p"] for c in cells], q=0.10)):
        c["survives_fdr"] = bool(keep)
    cand = [c for c in cells if c["p"] == c["p"] and c["p"] < 0.05]

    r = np.log(px).diff()
    analyses = []
    for c in cand:
        if c["ticker"] in NOT_SINGLE:
            analyses.append(_index_cell(c))
            continue
        ex = (r[c["ticker"]] - r[MARKET]).dropna()
        month = MONTHS.index(c["month"]) + 1
        a = _analyze(c, decompose_month(ex, month, report_window_days(ex.index, c["ticker"])))
        if a["n_report_years"] > 0:
            a["mm"] = market_model(px, c["ticker"], month, ex.index)     # beta-adjusted cross-check
        analyses.append(a)

    singles = [a for a in analyses if a["kind"] == "single"]
    decomp = [a for a in singles if a["n_report_years"] > 0]
    rest_fdr = bh([a["rest"]["p"] for a in decomp], q=0.10) if decomp else []
    for a, keep in zip(decomp, rest_fdr):
        a["rest_survives_fdr"] = bool(keep)

    summary = {"tests": len(cells), "raw_p05": len(cand),
               "expected_by_chance": round(0.05 * len(cells), 1),
               "n_fdr": sum(1 for c in cells if c["survives_fdr"]),
               "n_index": sum(1 for a in analyses if a["kind"] == "index"),
               "n_single": len(singles),
               "n_no_report": sum(1 for a in singles if a["verdict"] == "no_report"),
               "n_decomp": len(decomp),
               "n_earnings": sum(1 for a in decomp if a["verdict"] == "earnings"),
               "n_survives": sum(1 for a in decomp if a["verdict"] == "survives"),
               "n_mm_confirms": sum(1 for a in decomp if a["verdict"] == "earnings"
                                    and a.get("mm") and a["mm"]["confirms"]),
               "n_rest_fdr": sum(rest_fdr)}
    return {"name": "earnings_vs_calendar", "title": "Which seasonal edges are really earnings dates",
            "data_through": data_date(px), "summary": summary, "cells": analyses,
            "img": _chart(singles, summary)}


_VERDICT = {"earnings": "earnings in disguise", "survives": "survives stripping",
            "no_report": "no report this month", "index": "index, no company"}


def _chart(singles: list[dict], summary: dict) -> str:
    rows = sorted(singles, key=lambda a: a["total"]["mean"], reverse=True)
    f, ax = charts.fig(9.6, max(2.8, 1.5 + 1.1 * len(rows)))
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    y = np.arange(len(rows))[::-1]
    seen = set()

    def bar(yy, val, col, lab):
        m = val["mean"] * 100
        lo, hi = val["ci90"][0] * 100, val["ci90"][1] * 100
        legend = lab if lab not in seen else None
        seen.add(lab)
        ax.barh(yy, m, height=0.42, color=col, zorder=3, label=legend)
        ax.plot([lo, hi], [yy, yy], color=charts.INK, lw=1.2, zorder=4)
        ha, dx = ("left", 5) if m >= 0 else ("right", -5)
        ax.annotate(f"{m:+.1f}%", (hi if m >= 0 else lo, yy), xytext=(dx, 0), textcoords="offset points",
                    va="center", ha=ha, fontsize=9, color=charts.INK, fontweight="bold")

    for yi, a in zip(y, rows):
        if a["verdict"] == "no_report":                 # nothing to strip: one bar, said plainly
            bar(yi, a["total"], charts.INK2, "Full month")
            ax.annotate("no report this month", (0, yi), xytext=(8, -13), textcoords="offset points",
                        fontsize=8, color=charts.INK2, va="top")
        else:
            rcol = charts.SERIES[0] if a["verdict"] == "survives" else charts.SERIES[1]
            bar(yi + 0.23, a["total"], charts.INK2, "Full month")
            bar(yi - 0.23, a["rest"], rcol, "Outside the report window")
            mm = a.get("mm")
            if mm and mm.get("caar") is not None:       # the report window, beta-adjusted, as a marker
                legend = "Report window (market model)" if "mm" not in seen else None
                seen.add("mm")
                ax.plot(mm["caar"] * 100, yi, marker="D", ms=6, ls="none", color=charts.SERIES[2],
                        markeredgecolor=charts.INK, markeredgewidth=0.6, zorder=6, label=legend)
    ax.axvline(0, color=charts.INK2, lw=0.9)
    ax.set_yticks(y, [f"{a['ticker']} {a['month']}" for a in rows])
    ax.set_xlabel("average monthly excess return vs the S&P 500 (%)", color=charts.INK2, fontsize=9)
    vals = [v for a in rows for v in (*a["total"]["ci90"], *a["rest"]["ci90"])]
    vals += [a["mm"]["caar"] for a in rows if a.get("mm") and a["mm"].get("caar") is not None]
    lim = max(abs(v) for v in vals) * 100
    ax.set_xlim(-lim - 4, lim + 8)
    ax.margins(y=0.18)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", labelcolor=charts.INK2)
    charts.title(ax, "Does the monthly edge survive once earnings are stripped?",
                 "Each flagged month's excess vs the S&P 500, then the same month with the two report "
                 "sessions removed. In sample.")
    return charts.save(f, "earnings_vs_calendar.png")
