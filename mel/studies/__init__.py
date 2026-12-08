"""Each study module exposes run() -> dict (JSON-safe apart from numpy floats, which report.py casts)."""
from . import earnings, fomc, holiday, plnt_november, prime_day, resolution, seasonality, turn_of_year

ALL = [seasonality, plnt_november, holiday, resolution, earnings, fomc, turn_of_year, prime_day]
