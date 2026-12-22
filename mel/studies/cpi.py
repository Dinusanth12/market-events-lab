"""Study 14: does a CPI inflation surprise move inflation-protected Treasuries on the release day?

The monthly CPI report is the most watched inflation print. If the number carries information the market
has not already guessed, inflation-protected Treasuries (TIP) should move on the release session, and not
before (the release date is on the public calendar) or after (an efficient market prices it by the close).

This is the CPI case of the shared macro-surprise event study (mel/studies/_macro_study.py), the same
engine the retail-sales study runs: TIP's market-model abnormal return against SPY, with the model-based
surprise (month-over-month CPI growth versus its trailing-12-month pace) read off the vintage the headline
printed (mel/macro.py). It is a noisier proxy for the true consensus surprise and is labelled as such.
"""
from __future__ import annotations

from ..macro import CPI
from ._macro_study import run as _run

__all__ = ["run"]


def run() -> dict:
    return _run(CPI)
