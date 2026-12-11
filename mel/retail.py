"""Census advance retail sales releases, from the free FRED / ALFRED CSV endpoints.

The Census Bureau's Advance Monthly Retail Trade report (FRED series RSAFS, seasonally adjusted retail
and food-services sales) is released about mid-month for the prior month, pre-market at 8:30 ET. Two
numbers matter for a market study: the month-over-month growth the headline reported, and the date it
was reported on, so it can be lined up with that session's return.

FRED's public fredgraph.csv gives the latest-vintage observations (indexed by reference month, not by
release date). ALFRED's alfredgraph.csv gives the series *as it stood on any vintage date* for free,
with the vintage encoded in the column header. The one thing neither gives without an API key is the
list of vintage dates, so we recover each release date by a short bisection: the release of reference
month M is the first calendar day on which an as-of snapshot contains month M. That snapshot is also
the one the market saw, so the advance growth and the trailing history for the forecast are read off
it, which keeps the "surprise" look-ahead free and on the vintage the headline printed.

Only the tiny per-release aggregate is committed, under data/retail_sales.csv, the same way the
Wikipedia attention and GDELT tone series are committed; it is reproducible from the open CSV endpoints.
build() is incremental: it appends the newest release and backfills a few older months per call, so the
history extends itself over daily refreshes rather than in one heavy scan.
"""
from __future__ import annotations

import io
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "retail_sales.csv"
UA = "market-events-lab/0.1 (open research script)"
SERIES = "RSAFS"                 # Advance Retail Sales: Retail and Food Services, SA, millions USD
ETF = "XRT"                      # SPDR S&P Retail ETF, the sector read on a retail-sales print
START = "2015-01-01"             # how far back build() will eventually backfill
LOOKBACK = 12                    # months of trailing growth that set the model expectation
POLITE = 0.25                    # seconds between ALFRED requests


def _get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    return urllib.request.urlopen(req, timeout=90).read().decode("utf-8", "replace")


def observations(series: str = SERIES) -> pd.Series:
    """Latest-vintage values, indexed by reference month (first of month)."""
    txt = _get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}")
    return _parse(txt)


def asof(vintage: pd.Timestamp, series: str = SERIES, span_months: int = LOOKBACK + 4,
         ref_end: pd.Timestamp | None = None) -> pd.Series:
    """The series as it stood on `vintage`, covering roughly the `span_months` before `ref_end`."""
    end = pd.Timestamp(ref_end) if ref_end is not None else pd.Timestamp(vintage).normalize()
    cosd = (end - pd.offsets.MonthBegin(span_months)).strftime("%Y-%m-%d")
    coed = end.strftime("%Y-%m-%d")
    vd = pd.Timestamp(vintage).strftime("%Y-%m-%d")
    time.sleep(POLITE)
    txt = _get(f"https://alfred.stlouisfed.org/graph/alfredgraph.csv?id={series}"
               f"&cosd={cosd}&coed={coed}&vintage_date={vd}")
    return _parse(txt)


def _parse(txt: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(txt))
    df.columns = ["date", "val"]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["val"] = pd.to_numeric(df["val"], errors="coerce")
    return df.dropna().set_index("date")["val"].sort_index()


def _present(snap: pd.Series, month: pd.Timestamp) -> bool:
    return pd.Timestamp(month) in snap.index


def release_date(month: pd.Timestamp, series: str = SERIES) -> tuple[pd.Timestamp, pd.Series] | None:
    """Detect the release date of reference `month` and return it with the as-of snapshot it printed.

    The advance report lands in the following month; we bound the search to days 7..24 of that month and
    bisect for the first day whose snapshot contains `month`. Returns None if the release has not happened,
    which also drops prints pushed weeks off-schedule (the late-2025 federal shutdown delayed several), so
    the sample stays the on-calendar releases the study is about.
    """
    month = pd.Timestamp(month).normalize()
    rel = month + pd.offsets.MonthBegin(1)
    lo, hi = rel.replace(day=7), rel.replace(day=24)
    hi_snap = asof(hi, series, ref_end=month)
    if not _present(hi_snap, month):                  # not out within the normal window: widen once
        hi = rel.replace(day=28)
        hi_snap = asof(hi, series, ref_end=month)
        if not _present(hi_snap, month):
            return None
    if _present(asof(lo, series, ref_end=month), month):   # unusually early print, take the lower bound
        return lo, asof(lo, series, ref_end=month)
    best, best_snap = hi, hi_snap
    while (hi - lo).days > 1:
        mid = pd.Timestamp((lo + (hi - lo) / 2).date())
        snap = asof(mid, series, ref_end=month)
        if _present(snap, month):
            hi, best, best_snap = mid, mid, snap
        else:
            lo = mid
    return best, best_snap


def surprise_fields(levels: pd.Series, month: pd.Timestamp, lookback: int = LOOKBACK) -> dict | None:
    """Advance growth, the trailing-average expectation, and the model-based surprise, all from `levels`.

    `levels` is a single as-of snapshot. The surprise is the advance month-over-month growth minus the
    mean of the prior `lookback` months' growth, standardized by their spread: a transparent, look-ahead
    free expectation, not a Wall Street consensus. Returns None if the snapshot is too short.
    """
    month = pd.Timestamp(month).normalize()
    g = (levels / levels.shift(1) - 1.0).dropna()
    if month not in g.index:
        return None
    hist = g[g.index < month].tail(lookback)
    if len(hist) < lookback or hist.std(ddof=1) < 1e-9:   # degenerate flat history gives no scale
        return None
    adv = float(g.loc[month])
    exp = float(hist.mean())
    sd = float(hist.std(ddof=1))
    return {"adv_mom": adv, "exp_mom": exp, "surprise_pp": adv - exp,
            "surprise_std": sd, "surprise_z": (adv - exp) / sd, "n_hist": int(len(hist))}


def panel() -> pd.DataFrame:
    """The committed per-release aggregate, indexed by reference month."""
    if not CSV.exists():
        return pd.DataFrame()
    df = pd.read_csv(CSV, index_col="ref_month", parse_dates=["ref_month"])
    df["release_date"] = pd.to_datetime(df["release_date"])
    return df.sort_index()


def _save(df: pd.DataFrame) -> None:
    CSV.parent.mkdir(parents=True, exist_ok=True)
    out = df.sort_index().copy()
    out["release_date"] = pd.to_datetime(out["release_date"]).dt.strftime("%Y-%m-%d")
    out.to_csv(CSV, float_format="%.6f")


def _detect_into(df: pd.DataFrame, month: pd.Timestamp, series: str) -> pd.DataFrame:
    """Detect one reference month and append its aggregate row; a no-op if it cannot be built yet."""
    got = release_date(month, series)
    if got is None:
        return df
    rd, snap = got
    fields = surprise_fields(snap, month)
    if fields is None:
        return df
    row = {"release_date": rd, **fields}
    add = pd.DataFrame([row], index=pd.DatetimeIndex([month], name="ref_month"))
    df = pd.concat([df, add]) if len(df) else add
    df = df[~df.index.duplicated(keep="last")].sort_index()
    _save(df)                                          # save per release, so a stall keeps progress
    return df


def _latest_ref_month(series: str) -> pd.Timestamp:
    """The newest reference month whose advance report has been published."""
    snap = observations(series)
    return snap.index.max().normalize()


def build(max_new: int = 2, max_backfill: int = 6, start: str = START, series: str = SERIES) -> pd.DataFrame:
    """Append the newest releases and backfill older months toward `start`, caching as it goes.

    Stops and keeps whatever was saved on any network error, so an unattended run never loops.
    """
    df = panel()
    have = set(df.index.normalize()) if len(df) else set()
    try:
        latest = _latest_ref_month(series)
    except (urllib.error.URLError, TimeoutError, OSError):
        return df
    months = pd.date_range(start=pd.Timestamp(start), end=latest, freq="MS")
    new = [m for m in reversed(months) if m.normalize() not in have][:max_new]
    done = set(m.normalize() for m in new)
    backfill = [m for m in reversed(months) if m.normalize() not in have and m.normalize() not in done][:max_backfill]
    try:
        for m in new + backfill:
            df = _detect_into(df, m, series)
    except (urllib.error.URLError, TimeoutError, OSError):
        pass                                           # keep what the per-release save already wrote
    return panel()


def coverage(df: pd.DataFrame | None = None) -> dict:
    df = panel() if df is None else df
    if not len(df):
        return {"n": 0, "span": "n/a", "n_scheduled": 0, "n_offschedule": 0}
    scheduled = pd.date_range(df.index.min(), df.index.max(), freq="MS")
    return {"n": int(len(df)),
            "span": f"{df.index.min().date()} to {df.index.max().date()}",
            "release_span": f"{df['release_date'].min().date()} to {df['release_date'].max().date()}",
            "n_scheduled": int(len(scheduled)), "n_offschedule": int(len(scheduled) - len(df))}


if __name__ == "__main__":
    import sys
    mn = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    mb = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    st = sys.argv[3] if len(sys.argv) > 3 else START
    out = build(max_new=mn, max_backfill=mb, start=st)
    print(f"retail panel now {len(out)} releases", coverage(out))
