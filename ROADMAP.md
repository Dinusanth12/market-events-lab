# Roadmap

One item per working session, top first. Each item ships with tests, regenerated results, and a
JOURNAL.md entry. Check an item off by deleting it once it is live.

1. **Is November special for PLNT, or is every quarter?** Compare the November report reaction to
   Planet Fitness's other-quarter reactions (full earnings feed). If all quarters move the stock the
   same, the November edge is only "PLNT reports in November", not a November-specific catalyst.
2. **Extend the FOMC sample back to 1994.** The current pre-FOMC study starts in 2008 and finds no
   reliable equity drift on the clean day-before bar; Lucca and Moench's effect is strongest 1994-2011.
   Add those announcement dates to `data/fomc_dates.csv` from the Fed's historical calendars and split
   the sample pre- and post-2011 to see whether the equity drift is a vanished regime.
3. **Does the pre-FOMC bond rally predict the decision?** TLT drifts up into the announcement in the
   2008-2026 sample. Tag each meeting as a cut, hold or hike (Fed statements, free) and test whether
   the pre-decision TLT move leans the way the decision lands, or is just a risk-off hedge into the event.
4. **Fold the pre-FOMC drift onto the shared randomization engine.** `mel/studies/fomc.py` still
   carries its own `drift()`, written before `mel/randtest.py` existed; it is the same event-time path
   test the turn-of-year study now calls. Point `fomc.run()` at `randtest.path_test` and delete the
   duplicate so there is one randomization pipeline, checking `results/fomc.json` stays numerically
   identical.
5. **Sharpen the turn-of-year test.** The classic small-firm January effect lived in the smallest
   deciles and in the 1980s-1990s; IWM (the Russell 2000) is small but not micro. Rerun the turn
   window with a micro-cap proxy (IWC) minus SPY, and split the sample pre- and post-2010, to see
   whether a once-real effect simply decayed.
6. **Fall Prime Day, and the 2026 July event.** Amazon has run a second, October sale (Prime Big Deal
   Days) every year since 2022. Add those dates to `data/events/prime_day.csv` and run the same study
   on the fall event, and add the July 2026 Prime Day once Amazon's announcement confirms the date, to
   push the AMZN sample past 11 events and firm up the marginal run-up result.
7. **Other watched macro prints, same vintage-surprise engine.** `mel/retail.py` reads a model-based
   surprise off the ALFRED as-of snapshot the market saw. Reuse it for CPI (vs regional banks or TIPS)
   and the monthly jobs report (payrolls, vs SPY), each a release-day event study, so the retail-sales
   study becomes one case of a general macro-surprise panel.
8. **A true consensus retail-sales surprise.** The current surprise is the advance growth minus its
   trailing-12-month pace, a model expectation that is noisier than a survey. If a free consensus
   forecast source turns up, add it and compare the reaction to the one the model surprise finds.
9. **Guard against a truncated price series.** A past refresh exposed that the committed SPY cache
   had been short, so the FOMC (94 vs 150 meetings), turn-of-year (11 vs 21 windows) and earnings
   (262 vs 447 beats) studies had silently run on partial history. Add a check in `mel/data.py` (or a
   test) that flags when a core benchmark series starts materially later than its requested start, so
   results can never ship on a half-downloaded series again.
10. **Surface the per-retailer Black Friday table.** `holiday.run()` already computes `per_ticker_us`
    and `per_ticker_ca` that the report does not show; add them as sortable tables like the Prime Day
    one the interactive-tables work landed, so each retailer's Black Friday reaction is visible, not
    just the basket average.
11. **Show the size and value loadings behind the robustness panel.** The robustness panel reports the
    market-model and three-factor abnormal returns side by side, but not why they differ. Add each
    case's estimated SMB and HML loadings (betas) to `mel/factormodel.py`'s output and surface them, so
    a reader can see whether a size or value tilt is what the three-factor benchmark is removing.
12. **Unify the market-model and factor-model event studies behind one aggregation path.** `eventstudy.py`
    and `factormodel.py` now share the same per-event-to-CAAR aggregation, placebo pool and window
    statistics, differing only in the regression. Extract that shared tail into one helper both call
    (the way item 4 folds `fomc.drift` onto `randtest`), checking the market-model results stay
    numerically identical.
13. **Beta-adjust the earnings-vs-calendar split.** The new `earnings_vs_calendar` study decomposes the
    SPY-relative (beta of one) monthly excess; study 5 also ran a market-model event study on the report
    windows as a cross-check. Add that market-model confirmation to each "earnings in disguise" verdict,
    so the call does not rest on a beta-of-one adjustment and the stripped window is shown to be abnormal.
14. **Test the seasonality scan as a whole.** The scan now flags fewer cells at p < 0.05 (5) than chance
    expects (about 8). Add a panel-level test (a binomial test on the count, or a Kolmogorov-Smirnov
    test on the 156 cell p-values against the uniform null) to say outright whether monthly seasonality
    in this universe is distinguishable from noise at all, not just cell by cell.
