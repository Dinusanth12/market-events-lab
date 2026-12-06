# Roadmap

One item per working session, top first. Each item ships with tests, regenerated results, and a
JOURNAL.md entry. Check an item off by deleting it once it is live.

1. **News tone.** Daily tone and article volume per company from the GDELT DOC 2.0 API (open data,
   one request every 5 seconds or more). The API returned 429 on 2026-12-04; retry once a day, never
   in a loop. Once 60+ days accumulate: does a tone shock predict the next day's abnormal return?
2. **Santa Claus rally and turn of the year.** Last five sessions of December plus the first two of
   January; small caps (IWM) vs large caps in January.
3. **Amazon Prime Day.** July event study for AMZN and peers; dates from Amazon's public announcements.
4. **Retail sales releases.** Census advance retail sales surprises (FRED, free) vs XRT on release
   days.
5. **Interactive charts.** Hover tooltips and a table view on the docs site, built from results/*.json.
6. **Robustness panel.** Fama-French three-factor abnormal returns (Ken French data library) next to
   the market model, to check that no result depends on the benchmark choice.
7. **Earnings vs calendar, for every name.** Generalize the PLNT November split: for each ticker-month
   cell in study 1 with p < 0.05, strip the earnings-report window and retest the rest of the month.
   Count how many apparent seasonal effects are really earnings dates wearing a calendar costume.
8. **Is November special for PLNT, or is every quarter?** Compare the November report reaction to
   Planet Fitness's other-quarter reactions (full earnings feed). If all quarters move the stock the
   same, the November edge is only "PLNT reports in November", not a November-specific catalyst.
9. **Extend the FOMC sample back to 1994.** The current pre-FOMC study starts in 2008 and finds no
   reliable equity drift on the clean day-before bar; Lucca and Moench's effect is strongest 1994-2011.
   Add those announcement dates to `data/fomc_dates.csv` from the Fed's historical calendars and split
   the sample pre- and post-2011 to see whether the equity drift is a vanished regime.
10. **Does the pre-FOMC bond rally predict the decision?** TLT drifts up into the announcement in the
    2008-2026 sample. Tag each meeting as a cut, hold or hike (Fed statements, free) and test whether
    the pre-decision TLT move leans the way the decision lands, or is just a risk-off hedge into the event.
