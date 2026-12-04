# Roadmap

One item per working session, top first. Each item ships with tests, regenerated results, and a
JOURNAL.md entry. Check an item off by deleting it once it is live.

1. **PLNT in November.** The one seasonality cell that survives the false discovery rate. Planet
   Fitness reports third-quarter results in early November: split November into report days and the
   rest to see whether this is an earnings effect or a calendar one.
2. **Pre-FOMC drift.** SPY and TLT on Federal Reserve announcement days vs all other days (Lucca and
   Moench 2015). Dates from the Fed's public calendars, cached in `data/fomc_dates.csv`.
3. **News tone.** Daily tone and article volume per company from the GDELT DOC 2.0 API (open data,
   one request every 5 seconds or more). The API returned 429 on 2026-12-04; retry once a day, never
   in a loop. Once 60+ days accumulate: does a tone shock predict the next day's abnormal return?
4. **Santa Claus rally and turn of the year.** Last five sessions of December plus the first two of
   January; small caps (IWM) vs large caps in January.
5. **Amazon Prime Day.** July event study for AMZN and peers; dates from Amazon's public announcements.
6. **Retail sales releases.** Census advance retail sales surprises (FRED, free) vs XRT on release
   days.
7. **Interactive charts.** Hover tooltips and a table view on the docs site, built from results/*.json.
8. **Robustness panel.** Fama-French three-factor abnormal returns (Ken French data library) next to
   the market model, to check that no result depends on the benchmark choice.
