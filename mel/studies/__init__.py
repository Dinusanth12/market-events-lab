"""Each study module exposes run() -> dict (JSON-safe apart from numpy floats, which report.py casts)."""
from . import (cpi, earnings, earnings_vs_calendar, fomc, fomc_predict, holiday, news_tone, payrolls,
               plnt_beat, plnt_november, plnt_quarters, prime_day, resolution, retail_sales, robustness,
               seasonality, special_quarter, turn_of_year)

ALL = [seasonality, plnt_november, earnings_vs_calendar, plnt_quarters, special_quarter, plnt_beat,
       holiday, resolution, earnings, fomc, fomc_predict, turn_of_year, prime_day, retail_sales, cpi,
       payrolls, news_tone, robustness]
