# Roadmap

One item per working session, top first. Each item ships with tests, regenerated results, and a
JOURNAL.md entry. Check an item off by deleting it once it is live.

1. **News tone.** Daily tone and article volume per company from the GDELT DOC 2.0 API (open data,
   one request every 5 seconds or more). The DOC API returned 429 on 2026-12-04, 2026-12-07, and
   again on 2026-12-08 (a single small probe succeeded on 12-08, but the multi-ticker data pull was
   throttled); retry once a day, never in a loop. It has now rate-limited on three of the last five
   days, so the next attempt should switch to the GDELT GKG daily CSV files (bulk download, no
   per-query quota) and aggregate article tone per company from them. Once 60+ days accumulate: does
   a tone shock predict the next day's abnormal return?
2. **Retail sales releases.** Census advance retail sales surprises (FRED, free) vs XRT on release
   days.
3. **Interactive charts.** Hover tooltips and a table view on the docs site, built from results/*.json.
4. **Robustness panel.** Fama-French three-factor abnormal returns (Ken French data library) next to
   the market model, to check that no result depends on the benchmark choice.
5. **Earnings vs calendar, for every name.** Generalize the PLNT November split: for each ticker-month
   cell in study 1 with p < 0.05, strip the earnings-report window and retest the rest of the month.
   Count how many apparent seasonal effects are really earnings dates wearing a calendar costume.
6. **Is November special for PLNT, or is every quarter?** Compare the November report reaction to
   Planet Fitness's other-quarter reactions (full earnings feed). If all quarters move the stock the
   same, the November edge is only "PLNT reports in November", not a November-specific catalyst.
7. **Extend the FOMC sample back to 1994.** The current pre-FOMC study starts in 2008 and finds no
   reliable equity drift on the clean day-before bar; Lucca and Moench's effect is strongest 1994-2011.
   Add those announcement dates to `data/fomc_dates.csv` from the Fed's historical calendars and split
   the sample pre- and post-2011 to see whether the equity drift is a vanished regime.
8. **Does the pre-FOMC bond rally predict the decision?** TLT drifts up into the announcement in the
   2008-2026 sample. Tag each meeting as a cut, hold or hike (Fed statements, free) and test whether
   the pre-decision TLT move leans the way the decision lands, or is just a risk-off hedge into the event.
9. **Fold the pre-FOMC drift onto the shared randomization engine.** `mel/studies/fomc.py` still
   carries its own `drift()`, written before `mel/randtest.py` existed; it is the same event-time path
   test the turn-of-year study now calls. Point `fomc.run()` at `randtest.path_test` and delete the
   duplicate so there is one randomization pipeline, checking `results/fomc.json` stays numerically
   identical.
10. **Sharpen the turn-of-year test.** The classic small-firm January effect lived in the smallest
    deciles and in the 1980s-1990s; IWM (the Russell 2000) is small but not micro. Rerun the turn
    window with a micro-cap proxy (IWC) minus SPY, and split the sample pre- and post-2010, to see
    whether a once-real effect simply decayed.
11. **Fall Prime Day, and the 2026 July event.** Amazon has run a second, October sale (Prime Big Deal
    Days) every year since 2022. Add those dates to `data/events/prime_day.csv` and run the same study
    on the fall event, and add the July 2026 Prime Day once Amazon's announcement confirms the date, to
    push the AMZN sample past 11 events and firm up the marginal run-up result.
12. **Surface the per-retailer Prime Day table.** `prime_day.run()` already computes a per-ticker
    event-window breakdown (`per_ticker`) that the report does not show yet; add it as a small table
    once the interactive-table work (item 3) lands, so eBay's and Target's rival-sale reactions are
    visible, not just the basket average.
