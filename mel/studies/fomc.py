"""Study 6: the pre-FOMC drift (Lucca and Moench 2015).

Scheduled Federal Reserve policy decisions are on the public calendar years ahead, so a trade that
only uses "the Fed decides tomorrow" carries no look-ahead at all. Lucca and Moench found that the
S&P 500 earns a large share of its total return in the hours just before these announcements.

SPY is the market, so there is no market model to difference it against; an abnormal return would be
zero by construction. The null here is the return on every ordinary trading day instead, and the
headline p-value is a randomization test: draw many random sets of non-FOMC sessions the same size as
the real one and ask how often a mean move this large turns up by chance. TLT (20 year plus Treasuries)
gets the identical treatment, as a check on whether the drift is an equity phenomenon or shows up in
bonds too.

Daily closes cannot split the announcement-day bar (prior close to announcement close) into the part
before the 2pm release and the reaction after it, so day 0 bundles both. The clean, uncontaminated
pre-announcement bar is the session before, which is also exactly the position an ex-ante trader could
take knowing the meeting is tomorrow.

FOMC announcement dates are in data/fomc_dates.csv, taken from the Federal Reserve's own meeting
calendars (federalreserve.gov/monetarypolicy/fomccalendars.htm and its historical pages). Only
regularly scheduled decisions are included; unscheduled conference calls, notation votes and the
cancelled March 2020 meeting are left out, because the drift is defined for scheduled announcements.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from .. import charts
from ..data import data_date, prices
from ..dates import first_on_or_after
from ..stats import empirical_p, tstat

DATES_CSV = Path(__file__).resolve().parent.parent.parent / "data" / "fomc_dates.csv"
WIN = 5                                                      # event-time half-window for the chart
WINDOWS = {"pre": (-1, -1), "announce": (0, 0), "run": (-1, 0), "post": (1, 1)}
TICKERS = {"SPY": "the S&P 500 (SPY)", "TLT": "long Treasuries (TLT)"}


def load_fomc_dates() -> list[dt.date]:
    """Scheduled FOMC announcement dates, sorted and de-duplicated."""
    s = pd.to_datetime(pd.read_csv(DATES_CSV)["announcement_date"])
    return sorted({d.date() for d in s})


def _returns(px: pd.DataFrame, ticker: str) -> pd.Series:
    """Log returns on the ticker's own trading days (no cross-ticker holiday gaps)."""
    s = px[ticker].dropna() if ticker in px.columns else pd.Series(dtype=float)
    return np.log(s).diff().dropna()


def _cols(offsets: np.ndarray, w: tuple[int, int]) -> np.ndarray:
    return (offsets >= w[0]) & (offsets <= w[1])


def _event_matrix(r: np.ndarray, positions, offsets: np.ndarray) -> np.ndarray:
    """One row of returns across `offsets` for each position whose full window has data."""
    rows = []
    for p in positions:
        if p + offsets[0] >= 0 and p + offsets[-1] < len(r):
            seg = r[p + offsets]
            if not np.isnan(seg).any():
                rows.append(seg)
    return np.array(rows) if rows else np.empty((0, len(offsets)))


def drift(returns: pd.Series, dates: list, draws: int = 4000, seed: int = 11) -> dict:
    """Event-time return path around each date, with a randomization null from ordinary sessions."""
    r = returns.to_numpy()
    idx = returns.index
    offsets = np.arange(-WIN, WIN + 1)
    ev_pos = [p for d in dates if (p := first_on_or_after(idx, d)) is not None]
    mat = _event_matrix(r, ev_pos, offsets)
    out = {"n": int(len(mat)), "path_days": list(range(-WIN, WIN + 1)), "caar_path": [], "windows": {}}
    banned = {p + o for p in ev_pos for o in range(-WIN, WIN + 1)}
    pool = [p for p in range(WIN, len(r) - WIN) if p not in banned]
    null_mat = _event_matrix(r, pool, offsets)
    if not len(mat) or not len(null_mat):
        return out
    out["caar_path"] = np.cumsum(mat.mean(axis=0)).tolist()
    out["other_mean"] = float(null_mat[:, _cols(offsets, (0, 0))].mean())
    rng = np.random.default_rng(seed)
    pick = null_mat[rng.integers(0, len(null_mat), size=(draws, len(mat)))]   # draws x n x offsets
    sims_path = np.cumsum(pick.mean(axis=1), axis=1)
    out["placebo_band"] = {"lo": np.quantile(sims_path, 0.05, axis=0).tolist(),
                           "hi": np.quantile(sims_path, 0.95, axis=0).tolist()}
    for name, w in WINDOWS.items():
        obs = mat[:, _cols(offsets, w)].sum(axis=1)
        sims = pick[:, :, _cols(offsets, w)].sum(axis=2).mean(axis=1)
        t, p = tstat(obs)
        out["windows"][name] = {"window": list(w), "mean": float(obs.mean()), "t": t, "p": p,
                                "p_placebo": empirical_p(float(obs.mean()), sims),
                                "placebo_mean": float(sims.mean()), "n": int(len(obs)),
                                "beat_share": float((obs > 0).mean())}
    return out


def run() -> dict:
    dates = load_fomc_dates()
    px = prices(list(TICKERS), start="2006-01-01")
    legs = {t: drift(_returns(px, t), dates) for t in TICKERS}
    spy = legs["SPY"]
    spy_idx = _returns(px, "SPY").index
    used = [d for d in dates if (p := first_on_or_after(spy_idx, d)) is not None and p + WIN < len(spy_idx)]
    years = sorted({d.year for d in used}) if used else []
    per_year = len(used) / len(years) if years else float("nan")
    pre, runw = spy["windows"].get("pre", {}), spy["windows"].get("run", {})
    out = {"name": "fomc", "title": "The pre-FOMC drift", "data_through": data_date(px),
           "n_events": spy["n"], "span": f"{years[0]}-{years[-1]}" if years else "n/a",
           "per_year": per_year, "spy": spy, "tlt": legs["TLT"],
           "annual_pre": float(np.expm1(pre.get("mean", 0.0) * per_year)) if years else float("nan"),
           "annual_run": float(np.expm1(runw.get("mean", 0.0) * per_year)) if years else float("nan")}
    out["img_spy"] = _path_chart(spy, "SPY around scheduled Fed decisions (day 0)",
                                 f"{spy['n']} announcements, {out['span']}. Shaded: 90% range of the same path on "
                                 "random non-FOMC sessions.", "fomc_spy.png", charts.SERIES[0])
    out["img_tlt"] = _path_chart(legs["TLT"], "TLT (long Treasuries) around the same decisions (day 0)",
                                 f"{legs['TLT']['n']} announcements. Shaded: 90% range on random non-FOMC "
                                 "sessions.", "fomc_tlt.png", charts.SERIES[2])
    return out


def _path_chart(d: dict, head: str, sub: str, name: str, color: str) -> str:
    f, ax = charts.fig()
    days = d["path_days"]
    if d.get("placebo_band"):
        ax.fill_between(days, [x * 100 for x in d["placebo_band"]["lo"]], [x * 100 for x in d["placebo_band"]["hi"]],
                        color=charts.NEUTRAL, edgecolor="none", label="random sessions (90% range)")
    ax.plot(days, [x * 100 for x in d["caar_path"]], color=color, lw=2, marker="o", ms=4, label="FOMC announcements")
    ax.axvline(-0.5, color=charts.INK2, lw=0.8, ls=(0, (3, 3)))
    ax.axhline(0, color=charts.GRID, lw=1)
    ax.set_xticks(days)
    ax.set_xlabel("trading days from the announcement (day 0)", color=charts.INK2, fontsize=9)
    ax.set_ylabel("cumulative return from 5 sessions before (%)", color=charts.INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=charts.INK2)
    charts.title(ax, head, sub)
    return charts.save(f, name)
