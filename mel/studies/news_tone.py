"""Study 9: does news tone predict tomorrow's return?

An efficient market prices public news by the close, so today's tone should move today's price but not
the next session's. This study tests that on daily GDELT GKG news tone (see mel/gdelt.py) for a basket
of consumer names.

For each company:
  - collapse the per-calendar-day tone onto trading days, volume-weighted, folding weekend news into the
    next session (so the tone as of a session's close is all news since the prior close);
  - a tone shock is that tone standardized against the prior ten sessions' tone (z-score, the window
    strictly before today, so no look-ahead);
  - the abnormal return is a market-model residual against SPY, with alpha and beta fit on the 250
    sessions before the news window begins, so the betas never see the news period.

Pooling every company-day, we regress the next session's abnormal return on today's tone shock and test
the slope two ways: a cross-sectional t and a permutation null that shuffles each company's shocks to
break the tone-to-return link. The same-day regression is reported alongside as a sanity check that tone
and price do move together within the day. The predictive slope is the market-efficiency question.

Short samples are labelled in-sample and preliminary until the panel passes 60 trading days; the daily
refresh extends it one day at a time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

from .. import charts, gdelt
from ..data import data_date, prices
from ..gdelt import COMPANIES, NAMES
from ..stats import empirical_p

WINDOW, MIN_PERIODS, EST = 10, 5, 250
MATURE_DAYS = 60


def trading_tone(cal_tone: pd.Series, cal_vol: pd.Series, trading_days: pd.DatetimeIndex) -> pd.Series:
    """Volume-weighted mean tone for each trading session: all calendar-day news since the prior close."""
    cal = pd.DataFrame({"tone": cal_tone, "vol": cal_vol}).dropna()
    cal = cal[cal["vol"] > 0]
    td = pd.DatetimeIndex(sorted(trading_days))
    out = {}
    for i, d in enumerate(td):
        prev = td[i - 1] if i > 0 else d - pd.Timedelta(days=4)
        seg = cal[(cal.index > prev) & (cal.index <= d)]
        if seg["vol"].sum() > 0:
            out[d] = float((seg["tone"] * seg["vol"]).sum() / seg["vol"].sum())
    return pd.Series(out, dtype=float).sort_index()


def shock_series(tone: pd.Series, window: int = WINDOW, min_periods: int = MIN_PERIODS) -> pd.Series:
    """Tone standardized against the prior `window` sessions (strictly before today), so it is a surprise."""
    base = tone.shift(1)
    z = (tone - base.rolling(window, min_periods=min_periods).mean()) / base.rolling(window, min_periods=min_periods).std()
    return z.replace([np.inf, -np.inf], np.nan)


def abnormal_returns(px: pd.DataFrame, market: str, ticker: str, panel_start: pd.Timestamp,
                     est: int = EST) -> pd.Series:
    """Market-model residual vs `market`; alpha and beta fit on the `est` sessions before panel_start."""
    if ticker not in px.columns:
        return pd.Series(dtype=float)
    both = pd.DataFrame({"r": np.log(px[ticker].dropna()).diff(),
                         "m": np.log(px[market].dropna()).diff()}).dropna()
    est_win = both[both.index < pd.Timestamp(panel_start)].tail(est)
    if len(est_win) < 60 or est_win["m"].var(ddof=1) == 0:
        return pd.Series(dtype=float)
    beta = np.cov(est_win["m"], est_win["r"], ddof=1)[0, 1] / np.var(est_win["m"], ddof=1)
    alpha = est_win["r"].mean() - beta * est_win["m"].mean()
    return both["r"] - (alpha + beta * both["m"])


def _next_day_pairs(shock: pd.Series, ar: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """(shock today, abnormal return the next session) for every day both exist."""
    ar = ar.dropna()
    s, a = [], []
    for d, sh in shock.dropna().items():
        j = ar.index.searchsorted(d, side="right")       # first session strictly after d
        if j < len(ar.index):
            s.append(sh)
            a.append(float(ar.iloc[j]))
    return np.array(s), np.array(a)


def _same_day_pairs(shock: pd.Series, ar: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    common = shock.dropna().index.intersection(ar.dropna().index)
    return shock.loc[common].to_numpy(), ar.loc[common].to_numpy()


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.polyfit(x, y, 1)[0]) if len(x) >= 2 and np.std(x) > 0 else float("nan")


def _fit(x: np.ndarray, y: np.ndarray, draws: int, seed: int, pieces: list | None = None) -> dict:
    """Slope, correlation, its t-test p, and a permutation-null p that shuffles shocks within each name."""
    out = {"n": int(len(x)), "slope": float("nan"), "corr": float("nan"), "p": float("nan"),
           "p_placebo": float("nan"), "hit_rate": float("nan"), "n_shock": 0}
    if len(x) < 5 or np.std(x) == 0:
        return out
    lr = st.linregress(x, y)
    out.update(slope=float(lr.slope), corr=float(lr.rvalue), p=float(lr.pvalue))
    strong = np.abs(x) >= 1.0
    out["n_shock"] = int(strong.sum())
    if strong.sum():
        out["hit_rate"] = float((np.sign(x[strong]) == np.sign(y[strong])).mean())
    if pieces:
        rng = np.random.default_rng(seed)
        null = np.empty(draws)
        for k in range(draws):
            xs = np.concatenate([rng.permutation(sx) for sx, _ in pieces])
            null[k] = _slope(xs, y)
        out["p_placebo"] = empirical_p(out["slope"], null[np.isfinite(null)])
    return out


def predict_test(shocks: dict[str, pd.Series], ars: dict[str, pd.Series], draws: int = 2000,
                 seed: int = 11) -> dict:
    """Pool every company-day and test whether today's tone shock predicts the next session's return."""
    nx_pieces, sm_pieces = [], []
    for t in shocks:
        if t not in ars or ars[t].empty:
            continue
        sx, sy = _next_day_pairs(shocks[t], ars[t])
        if len(sx):
            nx_pieces.append((sx, sy))
        mx, my = _same_day_pairs(shocks[t], ars[t])
        if len(mx):
            sm_pieces.append((mx, my))
    nx_x = np.concatenate([p[0] for p in nx_pieces]) if nx_pieces else np.array([])
    nx_y = np.concatenate([p[1] for p in nx_pieces]) if nx_pieces else np.array([])
    sm_x = np.concatenate([p[0] for p in sm_pieces]) if sm_pieces else np.array([])
    sm_y = np.concatenate([p[1] for p in sm_pieces]) if sm_pieces else np.array([])
    return {"next": _fit(nx_x, nx_y, draws, seed, nx_pieces),
            "same": _fit(sm_x, sm_y, draws, seed, sm_pieces),
            "n_names": len(nx_pieces),
            "scatter": {"x": nx_x.round(4).tolist(), "y": nx_y.round(6).tolist()}}


def run() -> dict:
    tickers = list(COMPANIES)
    px = prices(tickers + ["SPY"], start="2019-01-01")
    try:
        gdelt.update(max_new=4)                       # extend the panel by the newest days, 429-safe
    except Exception:
        pass
    df = gdelt.panel()
    cov = gdelt.coverage(df)
    out = {"name": "news_tone", "title": "Does news tone predict tomorrow's return?",
           "data_through": data_date(px), "names": NAMES, "coverage": cov, "mature_days": MATURE_DAYS,
           "mature": False, "trading_days": 0, "result": {}, "img_tone": "", "img_scatter": ""}
    if not len(df) or not px.get("SPY", pd.Series(dtype=float)).notna().any():
        return out
    td = px["SPY"].dropna().index
    td = td[(td >= df.index.min() - pd.Timedelta(days=7)) & (td <= df.index.max() + pd.Timedelta(days=3))]
    tone_td, shocks, ars = {}, {}, {}
    for t in tickers:
        tt = trading_tone(df[f"{t}_tone"], df[f"{t}_vol"], td)
        if tt.empty:
            continue
        tone_td[t] = tt
        shocks[t] = shock_series(tt)
        ars[t] = abnormal_returns(px, "SPY", t, td.min())
    out["result"] = predict_test(shocks, ars)
    span_days = len(sorted({d for s in tone_td.values() for d in s.index}))
    out["trading_days"] = span_days
    out["mature"] = span_days >= MATURE_DAYS
    out["img_tone"] = _tone_chart(tone_td)
    out["img_scatter"] = _scatter_chart(out["result"]["next"], out["result"]["scatter"])
    return out


def _tone_chart(tone_td: dict[str, pd.Series]) -> str:
    f, ax = charts.fig()
    for i, (t, s) in enumerate(tone_td.items()):
        ax.plot(s.index, s.to_numpy(), color=charts.SERIES[i % len(charts.SERIES)], lw=1.6, marker="o",
                ms=3.5, label=NAMES[t])
    ax.axhline(0, color=charts.INK2, lw=0.8, ls=(0, (3, 3)))
    ax.set_ylabel("average document tone (positive = good news)", color=charts.INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, ncol=len(tone_td), loc="upper center",
              bbox_to_anchor=(0.5, -0.08), labelcolor=charts.INK2)
    f.autofmt_xdate(rotation=0, ha="center")
    charts.title(ax, "Daily news tone by company",
                 "GDELT GKG, mean tone of the day's articles naming each company, folded onto trading sessions.")
    return charts.save(f, "news_tone_series.png")


def _scatter_chart(nx: dict, scatter: dict) -> str:
    x, y = np.array(scatter["x"]), np.array(scatter["y"]) * 100
    f, ax = charts.fig()
    ax.axhline(0, color=charts.INK2, lw=0.8)
    ax.axvline(0, color=charts.INK2, lw=0.8)
    ax.scatter(x, y, s=22, color=charts.SERIES[0], alpha=0.55, linewidths=0)
    if len(x) >= 2 and np.std(x) > 0 and np.isfinite(nx.get("slope", np.nan)):
        xs = np.linspace(float(x.min()), float(x.max()), 50)
        b, a = np.polyfit(x, y, 1)
        ax.plot(xs, a + b * xs, color=charts.SERIES[1], lw=2)
    ax.set_xlabel("tone shock today (standard deviations vs the prior 10 sessions)", color=charts.INK2, fontsize=9)
    ax.set_ylabel("next session abnormal return (%)", color=charts.INK2, fontsize=9)
    sub = (f"Pooled across {nx.get('n', 0)} company-days. A flat cloud means the news is already in the "
           "price by the close.")
    charts.title(ax, "Tone shock today vs the next session's abnormal return", sub)
    return charts.save(f, "news_tone_scatter.png")
