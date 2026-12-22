"""Study 10: does a retail-sales surprise move the retail sector on the release day?

The Census advance retail sales report is one of the month's watched data prints. If the number carries
information the market has not already guessed, the retail sector should jump the way it surprises on the
release session, and not before (the release date is on the public calendar) or after (an efficient market
prices it by the close).

This is the retail case of the shared macro-surprise event study (mel/studies/_macro_study.py): XRT's
market-model abnormal return against SPY, with the model-based surprise read off the vintage the headline
printed (mel/macro.py). The reusable statistic lives in _macro_study; this module only names the series.
"""
from __future__ import annotations

from ..macro import RETAIL
from ._macro_study import run as _run
from ._macro_study import surprise_regression  # re-exported: the tests import it from here

__all__ = ["run", "surprise_regression"]


def run() -> dict:
    return _run(RETAIL)
