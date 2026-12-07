"""Study 7: the Santa Claus rally and the turn-of-year small-cap effect.

Two of the oldest calendar trades, put through the same null the rest of the lab uses for news.

Santa Claus rally (Yale Hirsch): the S&P 500 over the last five trading sessions of December and
the first two of January. SPY is the market, so there is no market model to difference it against;
the null is a randomization over ordinary seven-session stretches, so the window has to beat an
ordinary week and a half, not merely be positive.

Turn of the year, small vs large (the January small-firm effect, Rozeff and Kinney 1976): small
caps (IWM, the Russell 2000) have historically beaten large caps (SPY) right at the turn of the
year. The series tested is the daily IWM-minus-SPY return lined up on the first January session,
with the same randomization null. If the premium is real and concentrated it shows up in the first
few January sessions and fades after.

Both windows sit on the public calendar, so holding over them carries no look-ahead. Everything here
is in sample and historical.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import charts
from ..data import data_date, prices
from ..dates import first_on_or_after
from ..randtest import path_test

# Santa window: day 0 is the fifth-last December session, so offsets 0..4 are those five December
# sessions, 5..6 the first two January sessions, and 7..11 the five sessions after, as a follow-through.
SANTA_OFFS = range(0, 12)
SANTA_WIN = {"santa": (0, 6), "after": (7, 11)}
# Turn window: day 0 is the first January session, so offset -1 is the last December session.
TURN_OFFS = range(-1, 10)
TURN_WIN = {"turn": (-1, 4), "rest": (5, 9)}


def _log_returns(px: pd.DataFrame, ticker: str) -> pd.Series:
    s = px[ticker].dropna() if ticker in px.columns else pd.Series(dtype=float)
    return np.log(s).diff().dropna()


def _spread(px: pd.DataFrame, small: str, large: str) -> pd.Series:
    """Daily small-minus-large log return on the two tickers' common trading days."""
    df = pd.concat([_log_returns(px, small), _log_returns(px, large)], axis=1).dropna()
    return (df.iloc[:, 0] - df.iloc[:, 1]) if len(df) else pd.Series(dtype=float)


def santa_anchors(index: pd.DatetimeIndex) -> list:
    """Date of the fifth-from-last December trading session each year (day 0 of the Santa window)."""
    out = []
    for y in sorted({d.year for d in index}):
        dec = index[(index.year == y) & (index.month == 12)]
        if len(dec) >= 5:
            out.append(dec[-5].date())
    return out


def turn_anchors(index: pd.DatetimeIndex) -> list:
    """Date of the first January trading session each year (day 0 of the turn-of-year window)."""
    out = []
    for y in sorted({d.year for d in index}):
        jan = index[(index.year == y) & (index.month == 1)]
        if len(jan):
            out.append(jan[0].date())
    return out


def _span(index: pd.DatetimeIndex, anchors: list, offs) -> str:
    """Year range of the anchors whose full window fits inside the data (what path_test keeps)."""
    lo, hi = min(offs), max(offs)
    years = [pd.Timestamp(d).year for d in anchors
             if (p := first_on_or_after(index, d)) is not None and p + lo >= 0 and p + hi < len(index)]
    return f"{min(years)}-{max(years)}" if years else "n/a"


def run() -> dict:
    px = prices(["SPY", "IWM"], start="2005-01-01")
    spy = _log_returns(px, "SPY")
    spread = _spread(px, "IWM", "SPY")
    santa = path_test(spy, santa_anchors(spy.index), SANTA_OFFS, SANTA_WIN)
    turn = path_test(spread, turn_anchors(spread.index), TURN_OFFS, TURN_WIN)
    out = {"name": "turn_of_year", "title": "Santa Claus rally and the turn of the year",
           "data_through": data_date(px), "santa": santa, "turn": turn,
           "span_santa": _span(spy.index, santa_anchors(spy.index), SANTA_OFFS),
           "span_turn": _span(spread.index, turn_anchors(spread.index), TURN_OFFS)}
    out["img_santa"] = _santa_chart(santa, out["span_santa"])
    out["img_turn"] = _turn_chart(turn, out["span_turn"])
    return out


def _band(ax, d: dict, color: str, label: str):
    days = d["path_days"]
    if d.get("placebo_band"):
        ax.fill_between(days, [x * 100 for x in d["placebo_band"]["lo"]], [x * 100 for x in d["placebo_band"]["hi"]],
                        color=charts.NEUTRAL, edgecolor="none", label="random sessions (90% range)")
    ax.plot(days, [x * 100 for x in d["caar_path"]], color=color, lw=2, marker="o", ms=4, label=label)
    ax.axhline(0, color=charts.GRID, lw=1)
    ax.set_xticks(days)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=charts.INK2)


def _santa_chart(d: dict, span: str) -> str:
    f, ax = charts.fig()
    _band(ax, d, charts.SERIES[0], "Santa Claus windows")
    ax.axvline(6.5, color=charts.INK2, lw=0.8, ls=(0, (3, 3)))                 # end of the 7-session window
    ax.set_xlabel("trading sessions from day 0 (the fifth-last December session)", color=charts.INK2, fontsize=9)
    ax.set_ylabel("cumulative SPY return since day 0 (%)", color=charts.INK2, fontsize=9)
    charts.title(ax, "SPY across the Santa Claus window (day 0 = fifth-last December session)",
                 f"{d['n']} windows, {span}. Days 0 to 6 are the window, 7 to 11 the follow-through.")
    return charts.save(f, "santa_spy.png")


def _turn_chart(d: dict, span: str) -> str:
    f, ax = charts.fig()
    _band(ax, d, charts.SERIES[2], "turn of the year")
    ax.axvline(-0.5, color=charts.INK2, lw=0.8, ls=(0, (3, 3)))               # December to January
    ax.set_xlabel("trading sessions from the first January session (day 0)", color=charts.INK2, fontsize=9)
    ax.set_ylabel("cumulative IWM minus SPY (%)", color=charts.INK2, fontsize=9)
    charts.title(ax, "Small caps minus large caps (IWM minus SPY) around the turn of the year",
                 f"{d['n']} turns, {span}. Day 0 is the first January session, so day -1 is the last of December.")
    return charts.save(f, "turn_small_cap.png")
