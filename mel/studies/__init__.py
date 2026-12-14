"""Each study module exposes run() -> dict (JSON-safe apart from numpy floats, which report.py casts)."""
from . import (earnings, earnings_vs_calendar, fomc, holiday, news_tone, plnt_november, prime_day,
               resolution, retail_sales, robustness, seasonality, turn_of_year)

ALL = [seasonality, plnt_november, earnings_vs_calendar, holiday, resolution, earnings, fomc,
       turn_of_year, prime_day, retail_sales, news_tone, robustness]
