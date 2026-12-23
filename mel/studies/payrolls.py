"""Study 15: does the monthly jobs report surprise move small caps relative to the market?

The Employment Situation report (nonfarm payrolls) lands on the first Friday of the month, before the
open, so the release session prices it in full. A stronger-than-expected jobs number is a domestic-growth
signal, and small caps (the Russell 2000, IWM) are more cyclical and domestically geared than the broad
market, so if the print carries news the market had not guessed, IWM should move relative to the S&P 500
on the release day the way it surprises.

This is the payrolls case of the shared macro-surprise event study (mel/studies/_macro_study.py). Because
the reaction cannot be SPY measured against SPY's own market model, the reacting asset is IWM: its
market-model abnormal return against SPY is exactly the small-cap-minus-large tilt, net of market beta.
The headline figure is the advance month-over-month change in the payrolls level (the "change" transform,
since payrolls is a count series, not a growth rate), read off the vintage the number printed (mel/macro.py),
and the surprise is a model-based expectation labelled as a noisier proxy for the true consensus surprise.
"""
from __future__ import annotations

from ..macro import PAYROLLS
from ._macro_study import run as _run

__all__ = ["run"]


def run() -> dict:
    return _run(PAYROLLS)
