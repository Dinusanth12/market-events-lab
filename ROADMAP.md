# Roadmap

One item per working session, top first. Each item ships with tests, regenerated results, and a
JOURNAL.md entry. Check an item off by deleting it once it is live.

1. **Pre-FOMC drift.** SPY and TLT on Federal Reserve announcement days vs all other days (Lucca and
   Moench 2015). Dates from the Fed's public calendars, cached in `data/fomc_dates.csv`.
2. **News tone.** Daily tone and article volume per company from the GDELT DOC 2.0 API (open data,
   one request every 5 seconds or more). The API returned 429 on 2026-12-04; retry once a day, never
   in a loop. Once 60+ days accumulate: does a tone shock predict the next day's abnormal return?
3. **Santa Claus rally and turn of the year.** Last five sessions of December plus the first two of
   January; small caps (IWM) vs large caps in January.
4. **Amazon Prime Day.** July event study for AMZN and peers; dates from Amazon's public announcements.
5. **Retail sales releases.** Census advance retail sales surprises (FRED, free) vs XRT on release
   days.
6. **Interactive charts.** Hover tooltips and a table view on the docs site, built from results/*.json.
7. **Robustness panel.** Fama-French three-factor abnormal returns (Ken French data library) next to
   the market model, to check that no result depends on the benchmark choice.
8. **Earnings vs calendar, for every name.** Generalize the PLNT November split: for each ticker-month
   cell in study 1 with p < 0.05, strip the earnings-report window and retest the rest of the month.
   Count how many apparent seasonal effects are really earnings dates wearing a calendar costume.
9. **Is November special for PLNT, or is every quarter?** Compare the November report reaction to
   Planet Fitness's other-quarter reactions (full earnings feed). If all quarters move the stock the
   same, the November edge is only "PLNT reports in November", not a November-specific catalyst.
