"""Data layer.

Prices come from Yahoo Finance through yfinance. They are cached under data/cache/ and NOT committed:
vendor data is not redistributed here, and anyone can rebuild it with `python -m mel.report`.
Attention data is monthly English Wikipedia pageviews from the Wikimedia REST API (CC0), committed
under data/attention/ so the attention charts are reproducible without a network call.
"""
from __future__ import annotations

import datetime as dt
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cache"
ATTN = ROOT / "data" / "attention"
UA = "market-events-lab/0.1 (open research script)"
MAX_AGE_H = 12


def _read(f: Path) -> pd.Series:
    s = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
    s.name = f.name[:-4]
    return s


def settled(s: pd.Series, now: pd.Timestamp | None = None) -> pd.Series:
    """Drop a still-forming bar: a last row dated today before 16:15 New York time.
    A mid-session run would otherwise treat a partial day as a closed one."""
    now = now if now is not None else pd.Timestamp.now(tz="America/New_York")
    if len(s) and s.index[-1].date() == now.date() and (now.hour, now.minute) < (16, 15):
        return s.iloc[:-1]
    return s


def prices(tickers: list[str], start: str = "2005-01-01", refresh: bool = False) -> pd.DataFrame:
    """Adjusted daily closes, one column per ticker (dates are the ticker's own trading days)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    out, need = {}, []
    for t in tickers:
        f = CACHE / f"{t}.csv"
        if f.exists() and not refresh and time.time() - f.stat().st_mtime < MAX_AGE_H * 3600:
            out[t] = _read(f)
        else:
            need.append(t)
    if need:
        try:
            import yfinance as yf
            df = yf.download(need, start=start, auto_adjust=True, progress=False)["Close"]
            if isinstance(df, pd.Series):
                df = df.to_frame(need[0])
        except Exception:                           # network down: fall back to whatever is cached
            df = pd.DataFrame()
        for t in need:
            f = CACHE / f"{t}.csv"
            if t in df.columns and df[t].notna().sum() > 50:
                s = df[t].dropna()
                s.index = pd.DatetimeIndex(s.index).tz_localize(None)
                s = settled(s)
                s.name = t
                s.to_frame().to_csv(f)
                out[t] = s
            elif f.exists():
                out[t] = _read(f)                   # stale cache beats a hole; reports stamp the data date
    return pd.DataFrame(out).sort_index()


def pageviews(article: str, start: str = "2015070100") -> pd.Series:
    """Monthly English Wikipedia pageviews by people (bots excluded), full months only."""
    ATTN.mkdir(parents=True, exist_ok=True)
    f = ATTN / f"{article}.csv"
    if f.exists() and time.time() - f.stat().st_mtime < 20 * 3600:
        return _read(f)
    end = dt.date.today().replace(day=1).strftime("%Y%m%d00")
    url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
           f"{urllib.parse.quote(article, safe='')}/monthly/{start}/{end}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        items = json.loads(urllib.request.urlopen(req, timeout=30).read())["items"]
        s = pd.Series({pd.Timestamp(i["timestamp"][:8]): i["views"] for i in items}, name=article).sort_index()
        s = s[s.index < pd.Timestamp(dt.date.today().replace(day=1))]
        s.to_frame().to_csv(f)
        return s
    except Exception:
        return _read(f) if f.exists() else pd.Series(dtype=float, name=article)


def data_date(px: pd.DataFrame) -> str:
    return str(px.dropna(how="all").index.max().date()) if len(px) else "n/a"
