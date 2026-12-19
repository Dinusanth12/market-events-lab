"""Data layer.

Prices come from Yahoo Finance through yfinance. They are cached under data/cache/ and NOT committed:
vendor data is not redistributed here, and anyone can rebuild it with `python -m mel.report`.
Attention data is monthly English Wikipedia pageviews from the Wikimedia REST API (CC0), committed
under data/attention/ so the attention charts are reproducible without a network call.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import re
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cache"
ATTN = ROOT / "data" / "attention"
UA = "market-events-lab/0.1 (open research script)"
MAX_AGE_H = 12
FF_URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
          "F-F_Research_Data_Factors_daily_CSV.zip")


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


def prices(tickers: list[str], start: str = "2005-01-01", refresh: bool = False,
           tag: str = "") -> pd.DataFrame:
    """Adjusted daily closes, one column per ticker (dates are the ticker's own trading days).

    `tag` gives a study its own cache file ({ticker}.{tag}.csv) instead of the shared {ticker}.csv.
    The caches are keyed by ticker alone, so the earliest `start` any study requests sets how far
    back the shared file reaches; a study that needs a deeper history (the pre-FOMC study back to
    1994) takes a tagged cache so it cannot quietly change the sample every other study reads.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    suffix = f".{tag}" if tag else ""
    out, need = {}, []
    for t in tickers:
        f = CACHE / f"{t}{suffix}.csv"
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
            f = CACHE / f"{t}{suffix}.csv"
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


def fred_series(series_id: str, refresh: bool = False) -> pd.Series:
    """A FRED series by its id, as a date-indexed Series, cached under data/cache/ and NOT committed.

    FRED's public fredgraph.csv endpoint needs no key and returns the latest vintage, which is the
    right choice for series that are never revised (a policy target rate, an index level). A study
    that needs the number the market saw on a past date must use the vintage-aware ALFRED path in
    mel/retail.py instead; this is the plain latest-value read, shared across studies.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"fred_{series_id}.csv"
    if f.exists() and not refresh and time.time() - f.stat().st_mtime < MAX_AGE_H * 3600:
        return _read(f)
    try:
        req = urllib.request.Request(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}",
                                     headers={"User-Agent": UA})
        txt = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")
        df = pd.read_csv(io.StringIO(txt))
        df.columns = ["date", "val"]
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["val"] = pd.to_numeric(df["val"], errors="coerce")
        s = df.dropna().set_index("date")["val"].sort_index()
        s.name = series_id
        s.to_frame().to_csv(f)
        return s
    except Exception:                               # offline or FRED unreachable: fall back to the cache
        return _read(f) if f.exists() else pd.Series(dtype=float, name=series_id)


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


def ff_factors(refresh: bool = False) -> pd.DataFrame:
    """Daily Fama-French three factors and the risk-free rate (Ken French data library), as decimals.

    Columns Mkt-RF, SMB, HML, RF; the library reports them in percent, so everything is divided by 100.
    Cached under data/cache/ and NOT committed, like the prices: the library is free for research but
    this repo does not redistribute the vendor file, and anyone can rebuild it with `python -m mel.report`.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / "ff_factors.csv"
    if f.exists() and not refresh and time.time() - f.stat().st_mtime < MAX_AGE_H * 3600:
        return pd.read_csv(f, index_col=0, parse_dates=True)
    try:
        req = urllib.request.Request(FF_URL, headers={"User-Agent": UA})
        blob = urllib.request.urlopen(req, timeout=60).read()
        z = zipfile.ZipFile(io.BytesIO(blob))
        raw = z.read(z.namelist()[0]).decode("latin-1")
        rows = []
        for ln in raw.splitlines():                 # the one daily block: rows keyed by an 8-digit date
            m = re.match(r"\s*(\d{8})\s*,(.*)", ln)
            if not m:
                continue
            vals = [v.strip() for v in m.group(2).split(",")]
            try:
                nums = [float(v) for v in vals[:4]]
            except ValueError:
                continue
            if len(nums) == 4:
                rows.append((pd.Timestamp(m.group(1)), *nums))
        df = pd.DataFrame(rows, columns=["date", "Mkt-RF", "SMB", "HML", "RF"]).set_index("date").sort_index()
        df = df / 100.0
        df.to_csv(f)
        return df
    except Exception:                               # offline: fall back to the cache if there is one
        return pd.read_csv(f, index_col=0, parse_dates=True) if f.exists() else \
            pd.DataFrame(columns=["Mkt-RF", "SMB", "HML", "RF"])


def data_date(px: pd.DataFrame) -> str:
    return str(px.dropna(how="all").index.max().date()) if len(px) else "n/a"
