# Roadmap

One item per working session, top first. Each item ships with tests, regenerated results, and a
JOURNAL.md entry. Check an item off by deleting it once it is live.

1. **Add the monthly jobs report to the macro-surprise panel.** The vintage-surprise engine is now general
   (`mel/macro.py`, a `Release` config + the shared `mel/studies/_macro_study.py`), with retail sales and
   CPI as two cases. Add payrolls: a `Release(name="payrolls", series="PAYEMS", etf="SPY", transform=
   "change", ...)` with the first-Friday release window (lo_day 1, hi_day 10). The "change" transform
   (month-over-month level difference, the headline for a count series) already exists and is tested; the
   open piece is the reacting asset. "vs SPY" cannot be SPY's own market model, so pick a leg the jobs
   number moves relative to the market, the small-cap-minus-large (IWM) or cyclicals (XLI) tilt, or run
   the broad reaction as a raw release-day return against the ordinary-session placebo band instead of a
   market model. Wire it into the report the way cpi.py is.
2. **A true consensus retail-sales surprise.** The current surprise is the advance growth minus its
   trailing-12-month pace, a model expectation that is noisier than a survey. If a free consensus
   forecast source turns up, add it and compare the reaction to the one the model surprise finds.
3. **Guard against a truncated price series.** A past refresh exposed that the committed SPY cache
   had been short, so the FOMC (94 vs 150 meetings), turn-of-year (11 vs 21 windows) and earnings
   (262 vs 447 beats) studies had silently run on partial history. Add a check in `mel/data.py` (or a
   test) that flags when a core benchmark series starts materially later than its requested start, so
   results can never ship on a half-downloaded series again. (The pre-FOMC study now takes a tagged
   deep cache so its 1994 start cannot change the shared caches, but nothing yet flags a short series.)
4. **Show the size and value loadings behind the robustness panel.** The robustness panel reports the
   market-model and three-factor abnormal returns side by side, but not why they differ. Add each
   case's estimated SMB and HML loadings (betas) to `mel/factormodel.py`'s output and surface them, so
   a reader can see whether a size or value tilt is what the three-factor benchmark is removing.
5. **Unify the market-model and factor-model event studies behind one aggregation path.** `eventstudy.py`
   and `factormodel.py` now share the same per-event-to-CAAR aggregation, placebo pool and window
   statistics, differing only in the regression. Extract that shared tail into one helper both call
   (the way the pre-FOMC drift now folds onto `randtest.path_test`), checking the market-model results
   stay numerically identical.
6. **Beta-adjust the earnings-vs-calendar split.** The new `earnings_vs_calendar` study decomposes the
   SPY-relative (beta of one) monthly excess; study 5 also ran a market-model event study on the report
   windows as a cross-check. Add that market-model confirmation to each "earnings in disguise" verdict,
   so the call does not rest on a beta-of-one adjustment and the stripped window is shown to be abnormal.
7. **Test the seasonality scan as a whole.** The scan now flags fewer cells at p < 0.05 (5) than chance
   expects (about 8). Add a panel-level test (a binomial test on the count, or a Kolmogorov-Smirnov
   test on the 156 cell p-values against the uniform null) to say outright whether monthly seasonality
   in this universe is distinguishable from noise at all, not just cell by cell.
8. **Does any other name have a "special quarter" like Planet Fitness's November?** Study 13 finds
   Planet Fitness's Q3 (November) report reaction towers over its other quarters. Run the same
   quarter-by-quarter split across the consumer universe (Amazon, Walmart, Target, Costco, Nike,
   Lululemon) and count how many names have one quarter that clears the label-permutation null against
   how many a false discovery rate expects, to say whether a dominant quarter is special to Planet
   Fitness or something most stocks show by luck.
9. **Do Planet Fitness's winter and spring reports sell the beat?** The Q4 (February) and Q1 (May)
   report reactions average about -1.5% even though most of those quarters beat. Regress each quarter's
   report-day reaction on the reported EPS surprise to test whether Planet Fitness systematically gives
   a beat back outside Q3, or whether the negative averages are just the two big pandemic-era misses.
10. **Formally test whether the pre-FOMC drift decayed, not just eyeball it.** The 1994-2010 vs 2011-2026
    split reports each era's day-before move and its own placebo p-value side by side, and the reader
    reads the gap. Add a direct test of the difference: a label permutation that reshuffles which
    announcements are early and which are late and asks how often the day-before gap between the eras is
    as large as the one observed, so "a vanished regime" rests on a p-value for the difference (as
    `plnt_quarters` tests its November gap), not on comparing two numbers by hand.
11. **A two-session pre-FOMC run-up window.** The era chart shows the 1994-2010 drift builds across the
    two sessions before the decision (the line is flat through day -2, then climbs into day 0), while the
    single day-before bar (-1, -1) understates it. Add a (-2, -1) window to `fomc.WINDOWS` and the era
    split, to see whether the clean pre-announcement move the one-bar daily test misses shows up over the
    two sessions an ex-ante trader could still take knowing the meeting is tomorrow.
12. **Did the pre-FOMC bond rally decay too?** The equity drift gets a 1994-2010 vs 2011-2026 era split
    (shared null pool via `path_test`'s `ban`); the TLT leg does not. Now that `randtest.path_test` takes
    `ban`, split `fomc_predict`'s day-before Treasury move the same way (TLT starts 2006, so the early era
    is thin, ~40 decisions) against the one shared FOMC-free pool, to see whether the run-up into the
    decision has faded in bonds the way it has in equities, or whether the duration hedge is unchanged.
13. **Formally test whether the turn-of-year premium decayed, not just eyeball the two eras.** The turn
    study now reports each leg's turn-window move for 2001-2009 and 2010-2026 with its own placebo p side
    by side (small caps reliably lagged large before 2010, nothing since), and the reader reads the gap.
    Add a direct test of the difference: a label permutation that reshuffles which turns are early and
    which are late and asks how often the pre-minus-post gap is as large as observed (the way
    `plnt_quarters` tests its November gap, and item 10 proposes for the FOMC eras), so a decay claim
    rests on a p-value for the difference, not on comparing two placebo p-values by hand.
14. **Put the Santa Claus leg on the same deep cache as the turn legs.** The turn-of-year legs now span
    2001-2026 from the tagged deep SPY cache, but the Santa Claus leg still reads the shared 2005-start
    SPY cache (21 windows). Point it at the deep SPY history too, so it runs on about 26 windows over one
    consistent 2001-2026 sample, checking (as the pre-FOMC deep cache was) that the shared caches every
    other study reads are untouched.
15. **Does the fall sale move the stock differently from the flagship Prime Day?** The prime-day study now
    runs the summer Prime Day (12 events) and the fall Prime Big Deal Days (5 events) as two separate event
    studies. Test the difference directly: a label permutation over the 17 sale events that reshuffles which
    are the fall ones and asks how often the summer-minus-fall gap in the day-0-to-1 reaction is as large as
    observed (the way `plnt_quarters` tests its November gap), so "the two promotions move AMZN alike" rests
    on a p-value, not on reading two reactions side by side. Five fall events is thin, so label the result.
16. **Is the rivals' Prime Day pop one name or the whole retail tape?** The lone window that clears both the
    placebo null and the t-test is the rival basket's summer Prime Day day-0-to-1 reaction (about +1%). The
    per-retailer table already splits the basket; test whether that pop is broad (most of Walmart, Target,
    Best Buy, eBay lean the same way) or carried by one name, so the one surviving effect among the dozen
    windows tested is shown to be a cross-section move rather than a single stock dressed up as a sector one.
17. **A cross-release macro-surprise panel with multiple-testing control.** Once retail sales, CPI and
    payrolls all run through `_macro_study`, pool their release-day surprise regressions into one panel and
    report how many of the (release x window) slopes clear 0.05 against how many a false discovery rate
    expects, so "data prints move their sector" rests on a panel verdict, not three separate in-sample
    slopes read one at a time (the way the seasonality scan controls its 156 cells).
