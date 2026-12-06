"""Each study module exposes run() -> dict (JSON-safe apart from numpy floats, which report.py casts)."""
from . import earnings, fomc, holiday, plnt_november, resolution, seasonality

ALL = [seasonality, plnt_november, holiday, resolution, earnings, fomc]
