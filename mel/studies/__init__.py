"""Each study module exposes run() -> dict (JSON-safe apart from numpy floats, which report.py casts)."""
from . import earnings, fomc, holiday, plnt_november, resolution, seasonality, turn_of_year

ALL = [seasonality, plnt_november, holiday, resolution, earnings, fomc, turn_of_year]
