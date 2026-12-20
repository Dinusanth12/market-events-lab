"""Study 7: the Santa Claus rally and the turn-of-year small-cap effect.

Two of the oldest calendar trades, put through the same null the rest of the lab uses for news.

Santa Claus rally (Yale Hirsch): the S&P 500 over the last five trading sessions of December and
the first two of January. SPY is the market, so there is no market model to difference it against;
the null is a randomization over ordinary seven-session stretches, so the window has to beat an
ordinary week and a half, not merely be positive.

Turn of the year, small vs large (the January small-firm effect, Rozeff and Kinney 1976): small
caps have historically beaten large caps (SPY) right at the turn of the year. The classic premium
lived in the very smallest deciles and in the 1980s-1990s, so this study tests it two ways and asks
whether it survived. The series tested is the daily small-minus-large log return lined up on the
first January session, with the same randomization null: once with the Russell 2000 (IWM), small but
not micro, and once with a micro-cap proxy (IWC, the iShares Micro-Cap ETF), the smallest listed
names and the closest free stand-in for the deciles the effect was found in. Each spread is also
split pre- and post-2010, against one shared event-free null pool, to date whether a once-real effect
simply decayed.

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
SPLIT_YEAR = 2010
# The two small-minus-large legs. IWM (Russell 2000) is small but not micro; IWC (iShares Micro-Cap)
# is the closest free proxy for the smallest deciles the January effect was found in. The deep cache
# reaches back to 2000 so IWM can span its whole life (IWC only launched in 2005, so its early era is
# thin, which the prose says outright); the shared SPY cache stays on its ordinary 2005 start.
LEGS = [
    {"ticker": "IWM", "label": "small caps (IWM)", "desc": "small but not micro"},
    {"ticker": "IWC", "label": "micro caps (IWC)", "desc": "the smallest listed names"},
]
DEEP_START = "2000-01-01"
MIN_ERA = 6                                         # fewer turns than this is too thin to read alone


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


def _leg(spread: pd.Series, split_year: int) -> dict:
    """Full-sample turn path plus a pre/post-split_year era split, all against one shared null pool.

    Every era passes the full anchor list as `ban` to path_test, so the early and late eras are scored
    against the same event-free pool of ordinary sessions and only the anchors scored change between
    them (the pre-FOMC era split relies on the same trick)."""
    anchors = turn_anchors(spread.index)
    pre = [d for d in anchors if pd.Timestamp(d).year < split_year]
    post = [d for d in anchors if pd.Timestamp(d).year >= split_year]
    return {
        "full": path_test(spread, anchors, TURN_OFFS, TURN_WIN),
        "pre": {**path_test(spread, pre, TURN_OFFS, TURN_WIN, ban=anchors),
                "span": _span(spread.index, pre, TURN_OFFS)},
        "post": {**path_test(spread, post, TURN_OFFS, TURN_WIN, ban=anchors),
                 "span": _span(spread.index, post, TURN_OFFS)},
        "span": _span(spread.index, anchors, TURN_OFFS),
    }


def run() -> dict:
    spy_px = prices(["SPY"], start="2005-01-01")              # shared cache for the SPY-only Santa leg
    spy = _log_returns(spy_px, "SPY")
    santa = path_test(spy, santa_anchors(spy.index), SANTA_OFFS, SANTA_WIN)

    deep = prices(["SPY", *[lg["ticker"] for lg in LEGS]], start=DEEP_START, tag="turn")
    legs = []
    for lg in LEGS:
        spread = _spread(deep, lg["ticker"], "SPY")
        legs.append({**lg, **_leg(spread, SPLIT_YEAR)})

    out = {"name": "turn_of_year", "title": "Santa Claus rally and the turn of the year",
           "data_through": data_date(deep), "split_year": SPLIT_YEAR,
           "santa": santa, "span_santa": _span(spy.index, santa_anchors(spy.index), SANTA_OFFS),
           "legs": legs}
    out["img_santa"] = _santa_chart(santa, out["span_santa"])
    out["img_turn"] = _turn_chart(legs)
    out["img_eras"] = _era_chart(legs, SPLIT_YEAR)
    return out


def _band(ax, d: dict, color: str, label: str, band_label: str | None = None):
    days = d["path_days"]
    if band_label and d.get("placebo_band"):
        ax.fill_between(days, [x * 100 for x in d["placebo_band"]["lo"]], [x * 100 for x in d["placebo_band"]["hi"]],
                        color=charts.NEUTRAL, edgecolor="none", label=band_label)
    ax.plot(days, [x * 100 for x in d["caar_path"]], color=color, lw=2, marker="o", ms=4, label=label)


def _santa_chart(d: dict, span: str) -> str:
    f, ax = charts.fig()
    _band(ax, d, charts.SERIES[0], "Santa Claus windows", "random sessions (90% range)")
    ax.axhline(0, color=charts.GRID, lw=1)
    ax.set_xticks(d["path_days"])
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=charts.INK2)
    ax.axvline(6.5, color=charts.INK2, lw=0.8, ls=(0, (3, 3)))                 # end of the 7-session window
    ax.set_xlabel("trading sessions from day 0 (the fifth-last December session)", color=charts.INK2, fontsize=9)
    ax.set_ylabel("cumulative SPY return since day 0 (%)", color=charts.INK2, fontsize=9)
    charts.title(ax, "SPY across the Santa Claus window (day 0 = fifth-last December session)",
                 f"{d['n']} windows, {span}. Days 0 to 6 are the window, 7 to 11 the follow-through.")
    return charts.save(f, "santa_spy.png")


def _turn_chart(legs: list[dict]) -> str:
    """Both legs' cumulative turn path, with the micro (headline) leg carrying the placebo band."""
    f, ax = charts.fig()
    micro = legs[-1]                                          # IWC, the leg the roadmap is built around
    _band(ax, micro["full"], charts.SERIES[2], f"{micro['label']}, {micro['span']}",
          f"random stretches ({micro['ticker']}, 90% range)")
    small = legs[0]
    _band(ax, small["full"], charts.SERIES[1], f"{small['label']}, {small['span']}")
    ax.axhline(0, color=charts.GRID, lw=1)
    ax.set_xticks(micro["full"]["path_days"])
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=charts.INK2)
    ax.axvline(-0.5, color=charts.INK2, lw=0.8, ls=(0, (3, 3)))               # December to January
    ax.set_xlabel("trading sessions from the first January session (day 0)", color=charts.INK2, fontsize=9)
    ax.set_ylabel("cumulative small/micro minus SPY (%)", color=charts.INK2, fontsize=9)
    charts.title(ax, "Small and micro caps minus large caps around the turn of the year",
                 f"Day 0 = first January session; day -1 = last December. Shaded: the {micro['ticker']} "
                 "null (90% range of this path).")
    return charts.save(f, "turn_small_cap.png")


def _era_chart(legs: list[dict], split_year: int) -> str:
    """The turn-window (-1 to 4) mean per leg, early era against late era: did the premium decay?"""
    f, ax = charts.fig(w=8, h=4.6)
    eras = [("pre", f"before {split_year}", charts.SERIES[0]),
            ("post", f"{split_year} on", charts.SERIES[3])]
    xs = np.arange(len(legs))
    width = 0.38
    for i, (key, lab, color) in enumerate(eras):
        vals = [leg[key]["windows"]["turn"]["mean"] * 100 for leg in legs]
        bars = ax.bar(xs + (i - 0.5) * width, vals, width, color=color, label=lab)
        for leg, b in zip(legs, bars):
            w = leg[key]["windows"]["turn"]
            star = "*" if (w["p_placebo"] == w["p_placebo"] and w["p_placebo"] < 0.05) else ""
            off = 0.03 if b.get_height() >= 0 else -0.03
            ax.annotate(f"{star}n={w['n']}", (b.get_x() + b.get_width() / 2, b.get_height() + off),
                        ha="center", va="bottom" if b.get_height() >= 0 else "top",
                        fontsize=8, color=charts.INK2)
    ax.axhline(0, color=charts.GRID, lw=1)
    ax.set_xticks(xs)
    ax.set_xticklabels([leg["label"] for leg in legs], color=charts.INK2, fontsize=9.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=charts.INK2)
    ax.set_ylabel("turn-window mean, day -1 to 4 (%)", color=charts.INK2, fontsize=9)
    charts.title(ax, "Turn-of-year premium by era: did a once-real effect decay?",
                 "Last December through the first four January sessions, small/micro minus SPY. "
                 "* = a 5% result; n = turns.")
    return charts.save(f, "turn_eras.png")
