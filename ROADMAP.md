# Roadmap

One item per working session, top first. Each item ships with tests, regenerated results, and a
JOURNAL.md entry. Check an item off by deleting it once it is live.

1. **A true consensus retail-sales surprise.** The current surprise is the advance growth minus its
   trailing-12-month pace, a model expectation that is noisier than a survey. If a free consensus
   forecast source turns up, add it and compare the reaction to the one the model surprise finds.
   (Blocked 2026-12-26: no free, legal consensus-forecast feed found; the survey numbers live behind
   paid terminals and the econ-calendar pages gate their use. Skip until one turns up.)
2. **A two-session pre-FOMC run-up window.** The era chart shows the 1994-2010 drift builds across the
    two sessions before the decision (the line is flat through day -2, then climbs into day 0), while the
    single day-before bar (-1, -1) understates it. Add a (-2, -1) window to `fomc.WINDOWS` and the era
    split, to see whether the clean pre-announcement move the one-bar daily test misses shows up over the
    two sessions an ex-ante trader could still take knowing the meeting is tomorrow.
3. **Did the pre-FOMC bond rally decay too?** The equity drift gets a 1994-2010 vs 2011-2026 era split
    (shared null pool via `path_test`'s `ban`); the TLT leg does not. Now that `randtest.path_test` takes
    `ban`, split `fomc_predict`'s day-before Treasury move the same way (TLT starts 2006, so the early era
    is thin, ~40 decisions) against the one shared FOMC-free pool, to see whether the run-up into the
    decision has faded in bonds the way it has in equities, or whether the duration hedge is unchanged.
4. **Formally test whether the turn-of-year premium decayed, not just eyeball the two eras.** The turn
    study now reports each leg's turn-window move for 2001-2009 and 2010-2026 with its own placebo p side
    by side (small caps reliably lagged large before 2010, nothing since), and the reader reads the gap.
    Add a direct test of the difference: a label permutation that reshuffles which turns are early and
    which are late and asks how often the pre-minus-post gap is as large as observed (the way
    `plnt_quarters` tests its November gap, and the pre-FOMC drift-decay test does for the FOMC eras), so a decay claim
    rests on a p-value for the difference, not on comparing two placebo p-values by hand.
5. **Put the Santa Claus leg on the same deep cache as the turn legs.** The turn-of-year legs now span
    2001-2026 from the tagged deep SPY cache, but the Santa Claus leg still reads the shared 2005-start
    SPY cache (21 windows). Point it at the deep SPY history too, so it runs on about 26 windows over one
    consistent 2001-2026 sample, checking (as the pre-FOMC deep cache was) that the shared caches every
    other study reads are untouched.
6. **Does the fall sale move the stock differently from the flagship Prime Day?** The prime-day study now
    runs the summer Prime Day (12 events) and the fall Prime Big Deal Days (5 events) as two separate event
    studies. Test the difference directly: a label permutation over the 17 sale events that reshuffles which
    are the fall ones and asks how often the summer-minus-fall gap in the day-0-to-1 reaction is as large as
    observed (the way `plnt_quarters` tests its November gap), so "the two promotions move AMZN alike" rests
    on a p-value, not on reading two reactions side by side. Five fall events is thin, so label the result.
7. **Is the rivals' Prime Day pop one name or the whole retail tape?** The lone window that clears both the
    placebo null and the t-test is the rival basket's summer Prime Day day-0-to-1 reaction (about +1%). The
    per-retailer table already splits the basket; test whether that pop is broad (most of Walmart, Target,
    Best Buy, eBay lean the same way) or carried by one name, so the one surviving effect among the dozen
    windows tested is shown to be a cross-section move rather than a single stock dressed up as a sector one.
8. **A cross-release macro-surprise panel with multiple-testing control.** Now that retail sales, CPI and
    payrolls all run through `_macro_study`, pool their release-day surprise regressions into one panel and
    report how many of the (release x window) slopes clear 0.05 against how many a false discovery rate
    expects, so "data prints move their sector" rests on a panel verdict, not three separate in-sample
    slopes read one at a time (the way the seasonality scan controls its 156 cells). Note the panel will
    read "still accumulating" until CPI and payrolls backfill from ALFRED (both hold 0 releases so far).
9. **Make the truncated-series guard fail a run, not just warn it.** `mel/data.py`'s `coverage_warnings`
    now prints a warning when a core benchmark (SPY and friends, by inception date) starts materially later
    than the requested start, the half-downloaded-cache failure that once ran the FOMC, turn and earnings
    studies on partial history. A warning still lets an unattended daily report ship. Add a strict path: let
    `python -m mel.report` exit non-zero (or a CI assertion over the result JSONs' event counts) when any
    core series is truncated, so the guard blocks a bad refresh instead of only noting it in the log.
    (The shared `data/cache/SPY.csv` already starts 2005-12-01 against a requested 2005-01-01, so the
    report logs this alert on every run; that truncated shared cache is the live case to guard against.)
10. **Fold the event-time aggregation itself onto the shared path, not just the per-window stats.**
    `eventstudy.aggregate` now unifies the market-model and factor-model tails (result dict, placebo band,
    per-window t / BMP / sign / bootstrap / placebo p), but the pre-FOMC drift and turn-of-year studies
    reach the same event-time CAAR path and placebo band through `randtest.path_test`, a third code path
    that builds a band the same way. Reconcile the two: have `path_test`'s band and `aggregate`'s band come
    from one helper, so there is a single definition of "the 5-95 placebo envelope" in the repo, checking
    both studies' numbers stay identical.
11. **Put each robustness case's size and value tilt where a no-JavaScript reader sees it.** The three-factor
    panel now carries each case's mean SMB and HML loadings, but only in the hover tooltip of the numbers
    table and, in prose, only for the two largest tilts. The GitHub README renders neither the tooltip nor
    the full per-case loadings, so a reader there cannot see the tilt behind a specific case. Surface every
    live case's SMB and HML loading in the README prose (a compact one-line-per-case list under the panel),
    reading straight off `loadings`, so the size-or-value explanation is visible without the site.
12. **Flag any "earnings in disguise" verdict the market model does not confirm.** `earnings_vs_calendar`
    now runs a beta-adjusted event study on each earnings cell's report window and counts how many windows
    the market model confirms abnormal, but the verdict itself is still set only by the beta-of-one
    rest-of-month test. A cell where the beta-of-one split reads "earnings" yet the market model cannot
    distinguish the report window from an ordinary session (high placebo p) is a disagreement the summary
    hides inside a count. Make the market-model non-confirmation its own labeled state on that cell (not a
    new tier, a plain "window not abnormal under estimated beta" note), so a reader sees which earnings
    calls the two methods agree on and which rest on the beta-of-one assumption alone.
13. **Put the seasonality panel verdict in the earnings-vs-calendar study's own prose.** That study reuses
    study 1's 156 cells and still compares its significant-cell count to the expected-by-chance figure by
    hand, with a +/- 0.5 band (`report.py`'s `earnings_vs_calendar_lines`). Now that `seasonality.panel_test`
    gives a real month-shuffle permutation p for that count, pass it through so the "fewer than chance"
    line there rests on the same correlation-aware verdict the study 1 panel line reads, not an eyeballed
    half-cell band, and the two places that describe the same 156-cell scan cannot drift apart.
14. **Does the month-shuffle count null imply BH is over-conservative on this panel?** The panel test finds
    materially fewer significant cells than the shuffle averages (the cross-ticker correlation shrinks the
    effective number of independent tests below 156). Report that effective count (e.g. from the variance of
    the null count, or the mean pairwise p-value correlation) next to the 156, so a reader sees why a 10%
    false discovery rate over 156 nominally independent cells may be stricter than the data's real multiplicity.
15. **A signed "special quarter" scan to match the absolute one.** `special_quarter` tests whether any
    consumer name has one quarter whose report is a bigger NEWS EVENT than its others (mean absolute
    reaction), and finds none but Planet Fitness. Add the directional analog the way `plnt_quarters` runs
    both a signed and an absolute label permutation: does any name have one quarter that reliably moves one
    WAY (a quarter that beats or sells off, not just moves hard)? Score each name's max signed quarter-vs-rest
    gap against the same label-permutation null and run the six comparison names through the same FDR, so
    "a reliably directional quarter" gets the same multiple-testing-controlled verdict the size version has.
16. **Test the November-beat premium directly, not by comparing two placebo p-values.** `plnt_beat` shows a
    non-November beat earns about zero (placebo p near 1) while a November beat rallies hard (placebo p<0.001),
    but the contrast still rests on reading the two beat blocks' placebo p-values side by side. Add a direct
    test of the gap: a label permutation over the beats (surprise > 0) that reshuffles which are the November
    report and asks how often the November-minus-other-quarter mean day-0-to-1 reaction gap is as large as the
    one observed (the way `plnt_quarters` tests its November gap), so "only the November beat is paid" rests on
    a p-value for the difference, not on comparing two numbers by hand.
17. **Does a bigger beat earn more in November, or is the premium flat across the surprise?** `plnt_beat`
    finds the November beat is paid and the others are not, but treats every November beat alike. Regress the
    November report-day reaction on the reported EPS surprise (as the per-quarter OLS already does) and report
    whether the slope is distinguishable from zero against the surprise-label permutation, so a reader learns
    whether the market pays the size of the November beat or just the fact of reporting in November (n=8, thin,
    so label it).
18. **Test whether the pre-FOMC run-up's decay holds over the two-session window too, not just day -1.**
    The era-gap permutation now tests the difference between the 1994-2010 and 2011-2026 day-before (-1) moves
    directly. Once item 2 adds the (-2, -1) two-session window, give that window the same direct era-gap
    permutation, so the "vanished regime" claim covers the whole clean pre-announcement run, not only the last
    bar, and a drift that merely shifted one session earlier between eras cannot read as a decay.
19. **Fold the era-gap permutation into a shared helper the three decay tests call.** The FOMC day-before
    decay test (this run), `fomc_predict`'s cut-minus-hike gap and `plnt_quarters`'s November gap all reach
    `plnt_quarters.label_permutation` for the same two-group relabeling, and the turn-of-year decay test (item
    4) will be a fourth caller. Promote that function to a neutrally named `randtest.gap_permutation(values,
    mask)` with group-agnostic keys and have every caller delegate to it, so the one definition of "a two-group
    label-permutation gap test" lives beside `path_test` instead of inside a study, checking every caller's
    numbers stay identical.
