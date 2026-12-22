"""Census advance retail sales, kept as a thin wrapper over the general vintage-surprise engine.

The reader that used to live here was generalized into mel/macro.py so CPI and the jobs report can reuse
it (see the Release configs there). This module stays as the retail-sales facade: the same build / panel
/ coverage / surprise_fields functions the retail study and the tests already call, now delegating to
mel.macro with the RSAFS configuration.
"""
from __future__ import annotations

import pandas as pd

from . import macro
from .macro import RETAIL

SERIES = RETAIL.series
ETF = RETAIL.etf
START = RETAIL.start
LOOKBACK = RETAIL.lookback


def surprise_fields(levels: pd.Series, month: pd.Timestamp, lookback: int = LOOKBACK) -> dict | None:
    return macro.surprise_fields(levels, month, lookback=lookback, transform=RETAIL.transform)


def release_date(month: pd.Timestamp, series: str = SERIES):
    return macro.release_date(RETAIL, month)


def panel() -> pd.DataFrame:
    return macro.panel(RETAIL)


def coverage(df: pd.DataFrame | None = None) -> dict:
    return macro.coverage(RETAIL, df)


def build(max_new: int = 2, max_backfill: int = 6, start: str = START, series: str = SERIES) -> pd.DataFrame:
    return macro.build(RETAIL, max_new=max_new, max_backfill=max_backfill)


if __name__ == "__main__":
    import sys
    mn = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    mb = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    out = build(max_new=mn, max_backfill=mb)
    print(f"retail panel now {len(out)} releases", coverage(out))
