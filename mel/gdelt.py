"""News tone from the GDELT Global Knowledge Graph (GKG v1 daily files).

GDELT publishes one bulk CSV per calendar day at data.gdeltproject.org/gkg/ with no per-query quota,
the open-data fallback to the DOC 2.0 API (which rate-limited on three of five days in early December
2026). Each row is one news document: its tone vector (first field = overall tone, positive = good
news) and the organizations it names. We word-boundary match a short list of consumer names in the
ORGANIZATIONS field, average the document tone per company per day, and count the documents as an
article-volume proxy.

The raw daily files (~30 MB each) are never kept: only the tiny per-company daily aggregate is cached
and committed under data/news_tone/tone.csv, the same way the Wikipedia attention series is committed
in mel/data.py. The aggregate is reproducible from the open GKG files.

GDELT's politeness rule: at least five seconds between requests, and on an HTTP 429 stop for the day
rather than loop. update() enforces both.
"""
from __future__ import annotations

import io
import re
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TONE_DIR = ROOT / "data" / "news_tone"
TONE_CSV = TONE_DIR / "tone.csv"
UA = "market-events-lab/0.1 (open research script)"
MIN_INTERVAL = 5.5          # seconds between GKG requests (GDELT asks for >= 5)
_last_request = 0.0

# ticker -> the phrase matched as a whole word inside the GKG ORGANIZATIONS field. Word boundaries
# keep "nike" out of "shantiniketan" and "ebay" out of "osadebay"; the list is deliberately limited to
# consumer names whose normalized GKG entity is distinctive and carries real daily article volume.
COMPANIES = {"AMZN": "amazon", "WMT": "walmart", "COST": "costco", "BBY": "best buy", "MCD": "mcdonald"}
NAMES = {"AMZN": "Amazon", "WMT": "Walmart", "COST": "Costco", "BBY": "Best Buy", "MCD": "McDonald's"}
_PAT = {t: re.compile(r"\b" + re.escape(p) + r"\b") for t, p in COMPANIES.items()}


class RateLimited(Exception):
    """GDELT returned HTTP 429: stop for the day, never retry in a loop."""


def _url(day: pd.Timestamp) -> str:
    return f"https://data.gdeltproject.org/gkg/{day.strftime('%Y%m%d')}.gkg.csv.zip"


def _throttle() -> None:
    global _last_request
    wait = MIN_INTERVAL - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    _last_request = time.monotonic()


def fetch_day(day: pd.Timestamp) -> dict[str, tuple[float, int]] | None:
    """Mean document tone and article count per company for one calendar day.

    Returns {ticker: (mean_tone, n_articles)} (tone is NaN where n_articles == 0), or None if the day's
    file does not exist yet. Raises RateLimited on a 429 so the caller can stop for the day.
    """
    _throttle()
    req = urllib.request.Request(_url(day), headers={"User-Agent": UA})
    try:
        raw = urllib.request.urlopen(req, timeout=120).read()
    except urllib.error.HTTPError as e:
        if e.code == 429:
            raise RateLimited(f"GDELT 429 on {day.date()}") from e
        return None                                   # 404: the day is not published yet
    except (urllib.error.URLError, TimeoutError):
        return None
    tone_sum = {t: 0.0 for t in COMPANIES}
    count = {t: 0 for t in COMPANIES}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        with z.open(z.namelist()[0]) as fh:
            text = io.TextIOWrapper(fh, encoding="utf-8", errors="replace")
            header = text.readline().rstrip("\n").split("\t")
            try:
                oi, ti = header.index("ORGANIZATIONS"), header.index("TONE")
            except ValueError:
                return None
            for line in text:
                col = line.split("\t")
                if len(col) <= ti or not col[oi]:
                    continue
                orgs = col[oi].lower()
                hits = [t for t, pat in _PAT.items() if pat.search(orgs)]
                if not hits:
                    continue
                head = col[ti].split(",", 1)[0]
                try:
                    tone = float(head)
                except ValueError:
                    continue
                for t in hits:
                    tone_sum[t] += tone
                    count[t] += 1
    return {t: ((tone_sum[t] / count[t]) if count[t] else float("nan"), count[t]) for t in COMPANIES}


def panel() -> pd.DataFrame:
    """The committed per-calendar-day aggregate: columns {ticker}_tone and {ticker}_vol, date index."""
    if not TONE_CSV.exists():
        return pd.DataFrame()
    df = pd.read_csv(TONE_CSV, index_col=0, parse_dates=True)
    return df.sort_index()


def _save(df: pd.DataFrame) -> None:
    TONE_DIR.mkdir(parents=True, exist_ok=True)
    df.sort_index().to_csv(TONE_CSV, float_format="%.4f")


def _available_through(today: pd.Timestamp | None = None) -> pd.Timestamp:
    """The most recent calendar day whose GKG file should exist (yesterday, UTC)."""
    now = today if today is not None else pd.Timestamp.now(tz="UTC")
    return pd.Timestamp(now.tz_localize(None).normalize()) - pd.Timedelta(days=1)


def update(max_new: int = 4, start: str = "2026-11-01", today: pd.Timestamp | None = None) -> pd.DataFrame:
    """Fetch up to max_new missing calendar days (newest first), append to the panel, and return it.

    Stops immediately on a 429 and keeps whatever was already saved. Missing (not-yet-published) days
    are recorded as zero-volume rows so they are not retried forever.
    """
    df = panel()
    have = set(df.index.normalize()) if len(df) else set()
    last = _available_through(today)
    wanted = pd.date_range(start=max(pd.Timestamp(start), last - pd.Timedelta(days=400)), end=last, freq="D")
    missing = [d for d in reversed(wanted) if d.normalize() not in have][:max_new]
    if not missing:
        return df
    rows = {}
    try:
        for day in missing:
            got = fetch_day(day)
            if got is None:
                continue
            rows[day] = {f"{t}_tone": got[t][0] for t in COMPANIES} | {f"{t}_vol": got[t][1] for t in COMPANIES}
    except RateLimited:
        pass                                          # stop for the day; save what we have
    if rows:
        add = pd.DataFrame.from_dict(rows, orient="index")
        df = pd.concat([df, add]) if len(df) else add
        df = df[~df.index.duplicated(keep="last")]
        _save(df)
    return df.sort_index()


def coverage(df: pd.DataFrame | None = None) -> dict:
    """Per-company article totals and the date span, for the report's coverage line."""
    df = panel() if df is None else df
    if not len(df):
        return {"n_days": 0, "span": "n/a", "per_ticker": {}}
    span = f"{df.index.min().date()} to {df.index.max().date()}"
    per = {}
    for t in COMPANIES:
        vol = df[f"{t}_vol"]
        per[t] = {"total": int(np.nansum(vol)), "mean_per_day": float(np.nanmean(vol)),
                  "days_with_news": int((vol > 0).sum())}
    return {"n_days": int(len(df)), "span": span, "per_ticker": per}


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    out = update(max_new=n)
    print(f"panel now {len(out)} days, {out.index.min().date() if len(out) else 'n/a'} to "
          f"{out.index.max().date() if len(out) else 'n/a'}")
