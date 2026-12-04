"""Study 4: news that moves a stock the same day - earnings surprises.

For consumer names, each quarterly report is an event. Day 0 is the first session that could react
(the next day for after-close reports). Beats and misses are split by the reported EPS surprise.
Questions: how big is the day-0/day-1 reaction, and does the price keep drifting the same way for
the next month (post-earnings-announcement drift, Bernard and Thomas 1989), which would mean the
market under-reacts to news at first?
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .. import charts
from ..data import CACHE, data_date, prices
from ..eventstudy import run as event_study

NAMES = {"AMZN": "Amazon", "WMT": "Walmart", "TGT": "Target", "BBY": "Best Buy", "COST": "Costco",
         "PLNT": "Planet Fitness", "NKE": "Nike", "LULU": "Lululemon"}
WIN = {"reaction": (0, 1), "drift": (2, 20)}


def earnings_dates(ticker: str) -> pd.DataFrame:
    f = CACHE / f"earnings_{ticker}.csv"
    if f.exists() and time.time() - f.stat().st_mtime < 7 * 86400:
        return pd.read_csv(f, parse_dates=["when"])
    try:
        import yfinance as yf
        df = yf.Ticker(ticker).get_earnings_dates(limit=80)
        df = df.reset_index().rename(columns={df.index.name or "index": "when", "Surprise(%)": "surprise"})
        df = df[["when", "surprise"]].dropna()
        df["when"] = pd.to_datetime(df["when"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
        CACHE.mkdir(parents=True, exist_ok=True)
        df.to_csv(f, index=False)
        return df
    except Exception:
        return pd.read_csv(f, parse_dates=["when"]) if f.exists() else pd.DataFrame(columns=["when", "surprise"])


def reaction_day(when: pd.Timestamp) -> pd.Timestamp:
    """After-close (16:00 or later) reports first trade the next day; pre-market ones trade the same day."""
    d = when.normalize()
    return d + pd.Timedelta(days=1) if when.hour >= 16 else d


def run() -> dict:
    px = prices(list(NAMES) + ["SPY"], start="2005-01-01")
    beats, misses, surprises = [], [], {}
    for tk in NAMES:
        for _, r in earnings_dates(tk).iterrows():
            day = reaction_day(r["when"])
            if day > px.index.max():
                continue
            (beats if r["surprise"] > 0 else misses if r["surprise"] < 0 else []).append((tk, day))
            surprises[(tk, str(day.date()))] = float(r["surprise"])
    b = event_study(px, "SPY", beats, WIN, path=(-5, 20))
    m = event_study(px, "SPY", misses, WIN, path=(-5, 20))
    slope = _surprise_slope(b, m, surprises)
    out = {"name": "earnings", "title": "Earnings surprises and the drift after", "data_through": data_date(px),
           "beats": _strip(b), "misses": _strip(m), "surprise_slope": slope}
    out["img"] = _chart(b, m)
    return out


def _strip(r):
    return {k: v for k, v in r.items() if k != "table"}


def _surprise_slope(b, m, surprises) -> dict:
    t = pd.concat([b["table"], m["table"]], ignore_index=True)
    if t.empty:
        return {}
    t["surprise"] = [surprises.get((r.ticker, r.event)) for r in t.itertuples()]
    t = t.dropna(subset=["surprise"])
    x = t["surprise"].clip(*np.nanpercentile(t["surprise"], [5, 95]))      # winsorize: a few huge % surprises
    y = t["car_reaction"]
    beta = float(np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1))
    corr = float(np.corrcoef(x, y)[0, 1])
    return {"n": int(len(t)), "car_per_10pct_surprise": beta * 10, "correlation": corr}


def _chart(b, m) -> str:
    f, ax = charts.fig()
    for r, label, c in ((b, "beat estimates", charts.SERIES[0]), (m, "missed estimates", charts.SERIES[1])):
        if r["caar_path"]:
            ax.plot(r["path_days"], [x * 100 for x in r["caar_path"]], color=c, lw=2, label=f"{label} (n={r['n']})")
            ax.annotate(f"{r['caar_path'][-1] * 100:+.1f}%", (r["path_days"][-1], r["caar_path"][-1] * 100),
                        xytext=(6, 0), textcoords="offset points", fontsize=8.5, color=charts.INK, va="center")
    ax.axvline(0, color=charts.INK2, lw=0.8, ls=(0, (3, 3)))
    ax.axhline(0, color=charts.GRID, lw=1)
    ax.set_xlabel("trading days from the first session after the report", color=charts.INK2, fontsize=9)
    ax.set_ylabel("cumulative abnormal return (%)", color=charts.INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=charts.INK2)
    charts.title(ax, "Price path after an earnings beat vs a miss",
                 "Consumer names, market-model abnormal returns vs the S&P 500.")
    return charts.save(f, "earnings_paths.png")
