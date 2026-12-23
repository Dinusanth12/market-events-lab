"""A general vintage-surprise reader for watched monthly macro prints, from the free FRED / ALFRED CSVs.

This generalizes the retail-sales engine that used to live in mel/retail.py. A watched release (retail
sales, CPI, the jobs report) shares one shape: a monthly FRED series, published about mid-month for the
prior reference month, where two numbers matter for a market study, the figure the headline reported and
the session it landed on, so the reaction can be lined up with that day's return.

FRED's public fredgraph.csv gives the latest-vintage observations (indexed by reference month, not by
release date). ALFRED's alfredgraph.csv gives the series *as it stood on any vintage date* for free, with
the vintage in the column header. Neither gives the release-date list without an API key, so we recover
each release date by a short bisection: the release of reference month M is the first calendar day on
which an as-of snapshot contains month M. That snapshot is also the one the market saw, so the headline
figure and the trailing history for the forecast are read off it, which keeps the surprise look-ahead
free and on the vintage the headline printed.

A `Release` is the per-series configuration: the FRED id, the ETF that reacts, how the headline figure is
read off the level series (`transform`: "growth" for a month-over-month percentage like retail sales or
CPI, "change" for a month-over-month difference like the payrolls level), and the mid-month window the
release lands in. The surprise is that figure minus the mean of the prior `lookback` months, standardized
by their spread: a transparent, look-ahead-free model expectation, not a Wall Street consensus, so it is
a noisier proxy for the true surprise and is labelled as such everywhere it is reported.

Only the tiny per-release aggregate is committed, under data/<name>.csv, the same way the Wikipedia
attention and GDELT tone series are; it is reproducible from the open CSV endpoints. build() is
incremental: it appends the newest release and backfills a few older months per call, so the history
extends itself over daily refreshes rather than in one heavy scan.
"""
from __future__ import annotations

import io
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
UA = "market-events-lab/0.1 (open research script)"
POLITE = 0.25                    # seconds between ALFRED requests
LOOKBACK = 12                    # months of trailing history that set the model expectation


@dataclass(frozen=True)
class Release:
    """One watched monthly macro print and how to read a surprise off its vintage snapshots."""
    name: str                    # short key: the committed CSV data/<name>.csv and the study name
    series: str                  # FRED series id (RSAFS, CPIAUCSL, PAYEMS, ...)
    etf: str                     # the asset whose release-day abnormal return is the reaction
    headline: str                # human label for the print, used in generated prose
    asset_label: str             # human label for the reacting asset ("the retail sector")
    surprise_desc: str           # one clause describing the model surprise, used in generated prose
    transform: str = "growth"    # "growth" (month-over-month %) or "change" (month-over-month difference)
    market: str = "SPY"          # market-model benchmark for the event study
    start: str = "2015-01-01"    # how far back build() will eventually backfill
    lookback: int = LOOKBACK
    lo_day: int = 7              # earliest day of the release month the print could land on
    hi_day: int = 24             # latest day of the normal release window
    widen_day: int = 28          # widen the upper bound once if the print is not out by hi_day
    placebo_anchor_days: tuple[int, int] = (3, 27)  # month-days the ordinary-session null is built from;
                                 # must sit clear of this release's own window, or the null borrows its move

    @property
    def csv(self) -> Path:
        return ROOT / "data" / f"{self.name}.csv"


def _get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    return urllib.request.urlopen(req, timeout=90).read().decode("utf-8", "replace")


def _parse(txt: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(txt))
    df.columns = ["date", "val"]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["val"] = pd.to_numeric(df["val"], errors="coerce")
    return df.dropna().set_index("date")["val"].sort_index()


def observations(series: str) -> pd.Series:
    """Latest-vintage values, indexed by reference month (first of month)."""
    return _parse(_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"))


def asof(vintage: pd.Timestamp, series: str, span_months: int,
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


def _present(snap: pd.Series, month: pd.Timestamp) -> bool:
    return pd.Timestamp(month) in snap.index


def release_date(rel: Release, month: pd.Timestamp) -> tuple[pd.Timestamp, pd.Series] | None:
    """Detect the release date of reference `month` and return it with the as-of snapshot it printed.

    The report lands in the following month; we bound the search to days lo_day..hi_day of that month
    and bisect for the first day whose snapshot contains `month`. Returns None if the release has not
    happened, which also drops prints pushed weeks off-schedule (a federal shutdown delayed several in
    late 2025), so the sample stays the on-calendar releases the study is about.
    """
    month = pd.Timestamp(month).normalize()
    rel_month = month + pd.offsets.MonthBegin(1)
    span = rel.lookback + 4
    lo, hi = rel_month.replace(day=rel.lo_day), rel_month.replace(day=rel.hi_day)
    hi_snap = asof(hi, rel.series, span, ref_end=month)
    if not _present(hi_snap, month):                  # not out within the normal window: widen once
        hi = rel_month.replace(day=rel.widen_day)
        hi_snap = asof(hi, rel.series, span, ref_end=month)
        if not _present(hi_snap, month):
            return None
    lo_snap = asof(lo, rel.series, span, ref_end=month)
    if _present(lo_snap, month):                      # unusually early print, take the lower bound
        return lo, lo_snap
    best, best_snap = hi, hi_snap
    while (hi - lo).days > 1:
        mid = pd.Timestamp((lo + (hi - lo) / 2).date())
        snap = asof(mid, rel.series, span, ref_end=month)
        if _present(snap, month):
            hi, best, best_snap = mid, mid, snap
        else:
            lo = mid
    return best, best_snap


def _figure(levels: pd.Series, transform: str) -> pd.Series:
    """The month-over-month headline figure: a growth rate, or a level change for a count series."""
    if transform == "change":
        return levels.diff().dropna()
    return (levels / levels.shift(1) - 1.0).dropna()


def surprise_fields(levels: pd.Series, month: pd.Timestamp, lookback: int = LOOKBACK,
                    transform: str = "growth") -> dict | None:
    """Advance figure, the trailing-average expectation, and the model-based surprise, from `levels`.

    `levels` is a single as-of snapshot. The surprise is the advance month-over-month figure minus the
    mean of the prior `lookback` months, standardized by their spread: a transparent, look-ahead-free
    expectation, not a Wall Street consensus. Returns None if the snapshot is too short or flat.
    """
    month = pd.Timestamp(month).normalize()
    g = _figure(levels, transform)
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


def panel(rel: Release) -> pd.DataFrame:
    """The committed per-release aggregate, indexed by reference month."""
    if not rel.csv.exists():
        return pd.DataFrame()
    df = pd.read_csv(rel.csv, index_col="ref_month", parse_dates=["ref_month"])
    df["release_date"] = pd.to_datetime(df["release_date"])
    return df.sort_index()


def _save(rel: Release, df: pd.DataFrame) -> None:
    rel.csv.parent.mkdir(parents=True, exist_ok=True)
    out = df.sort_index().copy()
    out["release_date"] = pd.to_datetime(out["release_date"]).dt.strftime("%Y-%m-%d")
    out.to_csv(rel.csv, float_format="%.6f")


def _detect_into(rel: Release, df: pd.DataFrame, month: pd.Timestamp) -> pd.DataFrame:
    """Detect one reference month and append its aggregate row; a no-op if it cannot be built yet."""
    got = release_date(rel, month)
    if got is None:
        return df
    rd, snap = got
    fields = surprise_fields(snap, month, lookback=rel.lookback, transform=rel.transform)
    if fields is None:
        return df
    row = {"release_date": rd, **fields}
    add = pd.DataFrame([row], index=pd.DatetimeIndex([month], name="ref_month"))
    df = pd.concat([df, add]) if len(df) else add
    df = df[~df.index.duplicated(keep="last")].sort_index()
    _save(rel, df)                                     # save per release, so a stall keeps progress
    return df


def _latest_ref_month(rel: Release) -> pd.Timestamp:
    """The newest reference month whose report has been published."""
    return observations(rel.series).index.max().normalize()


def build(rel: Release, max_new: int = 2, max_backfill: int = 6) -> pd.DataFrame:
    """Append the newest releases and backfill older months toward rel.start, caching as it goes.

    Stops and keeps whatever was saved on any network error, so an unattended run never loops.
    """
    df = panel(rel)
    have = set(df.index.normalize()) if len(df) else set()
    try:
        latest = _latest_ref_month(rel)
    except (urllib.error.URLError, TimeoutError, OSError):
        return df
    months = pd.date_range(start=pd.Timestamp(rel.start), end=latest, freq="MS")
    new = [m for m in reversed(months) if m.normalize() not in have][:max_new]
    done = set(m.normalize() for m in new)
    backfill = [m for m in reversed(months)
                if m.normalize() not in have and m.normalize() not in done][:max_backfill]
    try:
        for m in new + backfill:
            df = _detect_into(rel, df, m)
    except (urllib.error.URLError, TimeoutError, OSError):
        pass                                           # keep what the per-release save already wrote
    return panel(rel)


def coverage(rel: Release, df: pd.DataFrame | None = None) -> dict:
    df = panel(rel) if df is None else df
    if not len(df):
        return {"n": 0, "span": "n/a", "n_scheduled": 0, "n_offschedule": 0}
    scheduled = pd.date_range(df.index.min(), df.index.max(), freq="MS")
    return {"n": int(len(df)),
            "span": f"{df.index.min().date()} to {df.index.max().date()}",
            "release_span": f"{df['release_date'].min().date()} to {df['release_date'].max().date()}",
            "n_scheduled": int(len(scheduled)), "n_offschedule": int(len(scheduled) - len(df))}


# --- the watched prints -------------------------------------------------------------------------------

RETAIL = Release(
    name="retail_sales", series="RSAFS", etf="XRT",
    headline="Census advance retail sales", asset_label="the retail sector",
    surprise_desc=("the advance month-over-month growth minus the trailing 12-month pace, standardized: "
                   "a model-based expectation, not a Wall Street consensus, so it is a noisier read on "
                   "the true surprise"),
    transform="growth", lo_day=7, hi_day=24, widen_day=28)

CPI = Release(
    name="cpi", series="CPIAUCSL", etf="TIP",
    headline="CPI inflation", asset_label="inflation-protected Treasuries",
    surprise_desc=("the month-over-month CPI growth minus the trailing 12-month pace, standardized: a "
                   "model-based expectation, not a Wall Street consensus, so it is a noisier read on the "
                   "true surprise"),
    transform="growth", lo_day=8, hi_day=20, widen_day=25)

PAYROLLS = Release(
    name="payrolls", series="PAYEMS", etf="IWM",
    headline="monthly jobs report", asset_label="small caps relative to the market",
    surprise_desc=("the advance month-over-month change in nonfarm payrolls minus the trailing 12-month "
                   "average monthly gain, standardized: a model-based expectation, not a Wall Street "
                   "consensus, so it is a noisier read on the true surprise"),
    transform="change", market="SPY", lo_day=1, hi_day=10, widen_day=14,
    # The jobs report lands on the first Friday (days 1-7), so the usual early/late anchors (3, 27) would
    # put a placebo window on top of the print; mid- and late-month sessions keep the null clear of it.
    placebo_anchor_days=(15, 25))

RELEASES = {r.name: r for r in (RETAIL, CPI, PAYROLLS)}
