"""Study 11: does any headline result depend on the choice of benchmark?

Every event study in this repo measures an abnormal return against a one-factor market model: the
stock's return less alpha plus beta times the S&P 500. That is the simplest sensible benchmark, and
the fair question is whether the findings survive a richer one. This panel reruns the project's
headline event windows against the Fama-French three-factor model, which adds a size factor (SMB,
small minus big) and a value factor (HML, high minus low book-to-market) to a broad market index, and
sets the two abnormal returns side by side. A window that keeps its sign and its verdict (reliable or
not at the 5% level) under both benchmarks does not hinge on the benchmark; one that flips does.

The factor fits regress the stock's return over the risk-free rate on the three daily factors from the
Ken French data library (free for research, cached under data/cache/ and not committed, like the
prices). The market-model column is the exact statistic each source study reports, recomputed here on
the same events, windows and placebo pools, so the only thing that differs between the two columns is
the benchmark. Everything here is in sample: the windows are the ones the other studies already chose.
"""
from __future__ import annotations

import numpy as np

from .. import charts
from ..data import data_date, ff_factors, prices
from ..dates import black_friday, fridays
from ..eventstudy import run as event_study
from ..factormodel import run as factor_study
from . import earnings, holiday, plnt_november, prime_day


def _earnings_events(px):
    beats, misses = [], []
    for tk in earnings.NAMES:
        for _, r in earnings.earnings_dates(tk).iterrows():
            day = earnings.reaction_day(r["when"])
            if day > px.index.max():
                continue
            (beats if r["surprise"] > 0 else misses if r["surprise"] < 0 else []).append((tk, day))
    return beats, misses


def _w(study: dict, win: str) -> dict:
    """The window sub-dict plus the event count, so a table row and the verdict can read both."""
    w = dict(study["windows"].get(win, {}))
    w["n"] = study.get("n", 0)
    return w


def _gov(w: dict):
    pp = w.get("p_placebo")
    return pp if pp is not None else w.get("p")


def _reliable(w: dict) -> bool:
    g = _gov(w)
    return g is not None and g == g and g < 0.05


def _sign(w: dict) -> int:
    c = w.get("caar")
    return 0 if not c else (1 if c > 0 else -1)


def _agree(mm: dict, ff: dict) -> bool:
    """Same conclusion: same reliability call, and the same sign when both are reliable."""
    rm, rf = _reliable(mm), _reliable(ff)
    if rm != rf:
        return False
    return _sign(mm) == _sign(ff) if (rm and rf) else True


def _case(label: str, mm_study: dict, ff_study: dict, win: str) -> dict:
    mm, ff = _w(mm_study, win), _w(ff_study, win)
    live = mm.get("caar") is not None and ff.get("caar") is not None
    return {"label": label, "win": win, "mm": mm, "ff": ff,
            "live": bool(live), "agree": bool(live and _agree(mm, ff)),
            "loadings": ff_study.get("loadings", {})}


def run() -> dict:
    ff = ff_factors()
    fac = ff[["Mkt-RF", "SMB", "HML"]] if not ff.empty else ff
    rf = ff["RF"] if not ff.empty else ff

    cases = []

    # Earnings beats and misses (study 5): reaction day 0 to 1, drift day 2 to 20. No placebo there.
    epx = prices(list(earnings.NAMES) + ["SPY"], start="2005-01-01")
    beats, misses = _earnings_events(epx)
    ewin, epath = {"reaction": (0, 1), "drift": (2, 20)}, (-5, 20)
    mb, fb = event_study(epx, "SPY", beats, ewin, path=epath), factor_study(epx, fac, rf, beats, ewin, path=epath)
    mm_, fm_ = event_study(epx, "SPY", misses, ewin, path=epath), factor_study(epx, fac, rf, misses, ewin, path=epath)
    cases += [_case("Earnings miss, day 0 to 1", mm_, fm_, "reaction"),
              _case("Earnings beat, day 0 to 1", mb, fb, "reaction"),
              _case("Earnings beat, day 2 to 20", mb, fb, "drift")]

    # Black Friday US (study 2): the four-week giveback, against the random-Friday placebo.
    hpx = prices(list(holiday.US) + ["SPY"], start="2005-01-01")
    yrs = holiday._years(hpx)
    hev, hpool = [(t, black_friday(y)) for y in yrs for t in holiday.US], fridays(yrs.start, yrs.stop - 1)
    mh = event_study(hpx, "SPY", hev, holiday.US_WIN, placebo_days=hpool)
    fh = factor_study(hpx, fac, rf, hev, holiday.US_WIN, placebo_days=hpool)
    cases += [_case("Black Friday, day 3 to 20", mh, fh, "after")]

    # Amazon Prime Day (study 8): the five-session run-up, the one window that cleared its placebo.
    ppx = prices([prime_day.AMZN] + list(prime_day.PEERS) + ["SPY"], start="2005-01-01")
    days = [d for d in prime_day.load_prime_days() if d <= ppx.index.max().date()]
    years = range(min(d.year for d in days), max(d.year for d in days) + 1)
    pev, ppool = [(prime_day.AMZN, d) for d in days], prime_day.placebo_days(years)
    mp = event_study(ppx, "SPY", pev, prime_day.WIN, path=prime_day.PATH, placebo_days=ppool)
    fp = factor_study(ppx, fac, rf, pev, prime_day.WIN, path=prime_day.PATH, placebo_days=ppool)
    cases += [_case("Prime Day run-up, day minus 5 to minus 1", mp, fp, "run_up")]

    # Planet Fitness November report (study 1): the one cell that survives the false discovery rate.
    npx = prices(["PLNT", "SPY"], start="2005-12-01")
    r = np.log(npx).diff()
    ex = (r["PLNT"] - r["SPY"]).dropna()
    nwindows = plnt_november._windows(ex.index)
    nev = [("PLNT", w[0]) for _, w in sorted(nwindows.items()) if w]
    npool = fridays(2016, int(ex.index.year.max()))
    nwin, npath = {"reaction": (0, 1)}, (-5, 20)
    mn = event_study(npx, "SPY", nev, nwin, path=npath, placebo_days=npool, draws=3000)
    fn = factor_study(npx, fac, rf, nev, nwin, path=npath, placebo_days=npool, draws=3000)
    cases += [_case("PLNT November report, day 0 to 1", mn, fn, "reaction")]

    live = [c for c in cases if c["live"]]
    return {"name": "robustness", "title": "Does the benchmark change the verdict?",
            "data_through": data_date(epx),
            "ff_through": (str(ff.index.max().date()) if not ff.empty else "n/a"),
            "cases": cases, "n_cases": len(live), "n_agree": sum(c["agree"] for c in live),
            "img": _chart(cases)}


def _chart(cases: list[dict]) -> str:
    f, ax = charts.fig(9.5, 4.8)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    y = np.arange(len(cases))[::-1]                         # first case on top
    o, h = 0.2, 0.36
    series = [("mm", o, charts.SERIES[0], "market model (S&P 500)"),
              ("ff", -o, charts.SERIES[1], "Fama-French 3-factor")]
    vals = []
    for key, dy, col, label in series:
        xs = [(c[key].get("caar") or 0) * 100 for c in cases]
        vals += xs
        ax.barh(y + dy, xs, height=h, color=col, zorder=3, label=label)
    for yi, c in zip(y, cases):
        for key, dy, col, _ in series:
            w = c[key]
            if w.get("caar") is None:
                continue
            v = w["caar"] * 100
            star = "*" if _reliable(w) else ""
            ax.annotate(f"{v:+.1f}%{star}", (v, yi + dy), xytext=(4 if v >= 0 else -4, 0),
                        textcoords="offset points", va="center", ha="left" if v >= 0 else "right",
                        fontsize=8.5, color=charts.INK)
    ax.axvline(0, color=charts.INK2, lw=0.9)
    ax.set_yticks(y, [c["label"] for c in cases], fontsize=9)
    ax.set_xlabel("cumulative abnormal return (%)", color=charts.INK2, fontsize=9)
    lo, hi = min(vals + [0]), max(vals + [0])
    span = (hi - lo) or 1
    ax.set_xlim(lo - span * 0.2 - 1, hi + span * 0.2 + 1)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", labelcolor=charts.INK2)
    charts.title(ax, "The same window under two benchmarks",
                 "Cumulative abnormal return under each benchmark. * marks a 5% result. In sample.")
    return charts.save(f, "robustness.png")
