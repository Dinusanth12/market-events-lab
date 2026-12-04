"""Each study module exposes run() -> dict (JSON-safe apart from numpy floats, which report.py casts)."""
from . import earnings, holiday, resolution, seasonality

ALL = [seasonality, holiday, resolution, earnings]
