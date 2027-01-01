# Market Events Lab

[![ci](https://github.com/Dinusanth12/market-events-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Dinusanth12/market-events-lab/actions/workflows/ci.yml)

How do calendar events and news move stocks and ETFs? Do gym stocks rise when everyone signs up in
January? Does Amazon pop on Black Friday? How hard does an earnings miss hit compared to a beat?

This repo answers those questions with the same tools used in academic finance and on buy-side research
desks, and it refreshes itself every trading day.

**Live report:** https://dinusanth12.github.io/market-events-lab/

## What it does

| Study | Question | Method |
|---|---|---|
| Seasonality | Which months does each name beat the S&P 500 in? | Monthly excess returns, t-tests, Benjamini-Hochberg false discovery control across 156 tests |
| PLNT in November | Is the one cell that survives the scan an earnings effect or a calendar one? | Split each November's excess return around the Q3 report, with a market-model cross-check |
| Earnings vs calendar | How many of the monthly edges are really earnings dates wearing a calendar costume? | Strip the two-session report window from every p < 0.05 cell in the scan and retest the rest of the month, with a false discovery control |
| Holiday shopping | Do retailers move around Black Friday (US) and Boxing Day (Canada)? | Market-model event study, BMP test, placebo null from random ordinary Fridays |
| New Year's resolutions | January gym demand is predictable. Is it priced? | Wikipedia attention data vs a fitness basket's monthly excess returns, bootstrap intervals |
| Earnings news | How do beats and misses move the price, and does it keep drifting? | Event study split by EPS surprise, post-earnings drift window, surprise-size slope |
| Pre-FOMC drift | Do SPY and TLT move before scheduled Fed decisions? | Returns around the announcement vs a randomization null of ordinary sessions (Lucca and Moench 2015) |
| Santa Claus rally | Do the last December sessions and the first of January beat an ordinary week? Do small caps lead at the turn? | SPY over the seven-session window, and IWM minus SPY at the turn, each vs a randomization null of ordinary stretches |
| Retail sales | Does a Census retail-sales surprise move the retail sector on the release day, or is it priced in? | XRT market-model abnormal returns on release days, regressed on a vintage-based surprise, with a shuffled-surprise null |
| News tone | Does today's news tone predict the next session's abnormal return, or is it priced by the close? | Daily GDELT GKG article tone per company, market-model abnormal returns, a permutation null that shuffles the tone |
| Benchmark robustness | Does any headline result depend on the choice of benchmark? | Every headline event window rerun against the Fama-French three-factor model, side by side with the market model |

## Method, briefly

- **Abnormal returns.** For each event, a market model `r = alpha + beta * market` is fit on trading
  days -250 to -30. The abnormal return is what the stock did beyond what the market explains.
- **More than one test.** Cross-sectional t, the Boehmer-Musumeci-Poulsen standardized test (robust to
  event days being more volatile), a sign test and a bootstrap interval.
- **A placebo null.** Holiday effects are compared with the same statistic on hundreds of random
  ordinary Fridays, so "positive" is not enough; it has to beat a normal week.
- **More than one benchmark.** The headline windows are rerun against the Fama-French three-factor
  model (market, size and value) as well as the market model, so a finding has to hold up under a
  richer benchmark, not just the simplest one.
- **Multiple testing.** Scan 156 ticker-by-month cells and about 8 look significant by luck. Only
  cells that survive a 10% false discovery rate are called real.
- **No look-ahead.** A bar from a session that has not closed yet is dropped before any analysis.
- **Honest text.** The results below are written by code from the numbers, so a daily refresh cannot
  leave a claim standing that the data stopped supporting.

## Results

<!-- RESULTS:START -->

_Auto-generated 2027-01-01 17:13 UTC from prices through 2026-12-31. Every sentence is written by `mel/report.py` from the numbers, so it changes when the evidence does._

### Which months each name beats the market

- 156 ticker-by-month tests: 5 clear p < 0.05, where about 7.8 would by luck alone.
- Still standing after a 10% false discovery rate: **PLNT in Nov**, +10.6% vs the S&P 500 on average, ahead in 92% of 12 years.
- Taken as one panel against a month-shuffle null that keeps the cross-ticker correlation (2000 draws): 5 significant cells versus the 8.9 the shuffle averages (p = 0.95), so monthly seasonality in this universe is not distinguishable from noise at all.
- A classic Kolmogorov-Smirnov test of all 156 cell p-values against uniform agrees (p = 0.67): it leaves the p-value spread indistinguishable from uniform, though it assumes the cells are independent, which these overlapping names are not, so it is the looser read of the two.

![Which months each name beats the market](docs/img/seasonality_heatmap.png)

### Why Planet Fitness beats the market every November

- The one cell that survives a 10% false discovery rate is Planet Fitness in November: +10.6% vs the S&P 500 on average across 12 years. Planet Fitness reports its third quarter in early November, so the question is whether that edge is the earnings report or the calendar.
- Splitting the 10 Novembers with a report date on file (the two most recent Novembers have no report date in the free feed yet): the two sessions around the report earn +10.4% (p < 0.001), the rest of the month -0.9% (p = 0.65), together +9.5% (p = 0.001).
- So this is an earnings effect, not a calendar one: the report window earns +10.4% on its own, while the roughly 19 other November sessions add -0.9% and cannot be told apart from zero (p = 0.65).
- Beta-adjusted check (market model, 8 reports): the report reaction is +12.4% (p < 0.001 against non-event Fridays) and the next ten sessions add -0.7% (p = 0.78), so the move lands in two days and does not drift after.

![Why Planet Fitness beats the market every November](docs/img/plnt_november.png)

### Which seasonal edges are really earnings dates

- Study 1's scan flags 5 ticker-by-month cells at p < 0.05 across 156 tests, fewer than the 7.8 expected by chance, and 1 survives a 10% false discovery rate. Stripping the two-session earnings window from each asks how many of the rest are an earnings date wearing a calendar costume.
- 3 of the 5 are the S&P 500 or a sector ETF (SPY in Apr, SPY in Jul, SPY in Nov), with no single company reporting, so there is nothing to strip; 2 are single stocks.
- 1 single-stock cell does not sit on any earnings report that month, so the edge cannot be an earnings date: COST in Nov (+2.6%, p = 0.02).
- Of the 1 single-stock cell that contains a report, 1 loses the p < 0.05 edge once the two report sessions come out: the apparent monthly effect was the earnings date, not the calendar.
- PLNT in Nov: +10.6% over the month (p < 0.001), but +1.9% (p = 0.46) outside the report window, with the two report sessions carrying +8.7% (p < 0.001).
- A market model with an estimated beta agrees that window is abnormal, so the verdict is not a beta-of-one artifact of the SPY-relative split: +12.4% abnormal return over the two report sessions (p < 0.001 cross-sectional, p < 0.001 against non-event sessions, n=8).
- No rest-of-month return survives a 10% false discovery rate across the 1 decomposed cell, so no calendar effect here outlasts its earnings date. In sample.

![Which seasonal edges are really earnings dates](docs/img/earnings_vs_calendar.png)

### Is Planet Fitness's November report special, or is every quarter?

- Planet Fitness reports its third quarter in November, the one cell study 1 flags. If every quarter's report moved the stock the same, that November edge would be only 'Planet Fitness reports in November'. Report-day reaction by quarter (day 0 to 1, market model vs the S&P 500), 2016-2026: Q4 report (Feb) -1.3% (n=9, p = 0.25); Q1 report (May) -1.6% (n=10, p = 0.17); Q2 report (Aug) -0.2% (n=9, p = 0.99); Q3 report (Nov) +11.5% (n=9, p < 0.001).
- November's reaction runs 12.5 percentage points above the other quarters' (+11.5% vs -1.0%), and a label permutation that reshuffles which reports are the November ones puts that gap past chance (p < 0.001), so the direction belongs to the Q3 report, not to every quarter.
- By absolute size the Q3 report moves the stock +11.5% against +5.8% for the average other quarter (p < 0.001), so it is a bigger news event, not just a report that happens to land in November.
- Read: November is special in this sample, but as a run of beats, not a calendar catalyst. Planet Fitness's Q3 reports beat 89% of the time (mean surprise +4.1% vs -1.9% elsewhere) and all 9 were positive; the surprise is what moved the stock, and a surprise is not knowable in advance. In sample.

![Is Planet Fitness's November report special, or is every quarter?](docs/img/plnt_quarters.png)

### Does any consumer name have a 'special quarter' like Planet Fitness's November?

- Study 13 finds Planet Fitness's Q3 report, which lands in November, moves the stock far harder than its other three quarters. This runs the same quarter-by-quarter split across 6 consumer names (Amazon, Walmart, Target, Costco, Nike, Lululemon) to ask whether a dominant-reacting quarter is special to Planet Fitness or something most consumer stocks show by luck. Each name's statistic is the largest gap between one quarter's mean absolute report-day reaction (day 0 to 1, market model vs the S&P 500) and its other quarters', with a label permutation over which reports fall in which quarter as the null, so choosing the biggest of up to four quarters is paid for.
- Planet Fitness, the reference the question is built on: its biggest-reacting quarter is the Oct-Dec report, 5.7 percentage points above its other quarters (11.5% mean absolute move vs 5.8%), p < 0.001 by the permutation over 37 reports 2016-2025.
- Across the 6 comparison names, 0 clear the permutation null at p < 0.05, about the 0.3 a pure-noise universe expects, and 0 survive a 10% false discovery rate.
- The strongest comparison name is Nike, whose Apr-Jun quarter runs 2.1 percentage points above its others (p = 0.10), short of the 0.05 null; Planet Fitness's gap is 5.7 percentage points, 2.7 times as large.
- Read: a dominant-reacting quarter is not something this consumer universe shows by luck. No comparison name has one quarter that clears its own label permutation once the choice of quarter is paid for, while Planet Fitness's Oct-Dec report towers at p < 0.001, so the special quarter is particular to Planet Fitness, not a generic feature of consumer earnings. In sample.

![Does any consumer name have a 'special quarter' like Planet Fitness's November?](docs/img/special_quarter.png)

### Does Planet Fitness give a beat back outside its November report?

- Planet Fitness beats the Street in most quarters, yet its February, May and August reports average a small negative report-day reaction while only the November (Q3) report reliably rallies. Regressing each quarter's reaction (day 0 to 1, market model vs the S&P 500) on the reported EPS surprise separates a systematic give-back from the two pandemic-era misses, whose large negative surprises drag the raw average down. Beat sensitivity by quarter, 2016-2026: Q4 report (Feb) -0.21 pp per point (n=9, p = 0.43); Q1 report (May) +0.02 pp per point (n=10, p = 0.87); Q2 report (Aug) +0.08 pp per point (n=9, p = 0.35); Q3 report (Nov) -0.02 pp per point (n=9, p = 0.62).
- Pooling the three non-November reports, the reaction rises +0.04 pp per point of EPS surprise (p = 0.52), and the fitted reaction to an in-line print (the regression intercept at surprise = 0) is -1.0%. Their negative raw average, -1.0% across 28 reports, is what that intercept and the big negative pandemic surprises produce together.
- The decisive test restricts to beats (surprise > 0), which drops the misses by construction: a non-November beat earns -0.3% on the report day (n=21, p = 0.89 against non-event Fridays), against +11.1% for a November beat (n=8, p < 0.001); so the negative non-November averages are the misses, not a give-back: a beat outside November cannot be told from an ordinary session.
- Read: the November reaction is the surprise being priced, and the other quarters' negative averages trace to the pandemic misses, not a habit of selling good news. In sample.

![Does Planet Fitness give a beat back outside its November report?](docs/img/plnt_beat.png)

### Black Friday and Boxing Day

- US retailers, 114 ticker-years. Ten days before Black Friday: +0.5% vs the market model (p = 0.33 against random Fridays), no different from an ordinary week. Black Friday through the Tuesday after: +0.1% vs the market model (p = 0.68 against random Fridays), no different from an ordinary week. The following four weeks: -1.8% vs the market model (p = 0.003 against random Fridays), stands out from an ordinary week.
- Canadian retailers, 65 ticker-years vs the TSX. Ten days before Boxing Day: -0.1% vs the market model (p = 0.83 against random Fridays), no different from an ordinary week. Boxing week: -0.6% vs the market model (p = 0.17 against random Fridays), no different from an ordinary week. The weeks after: +0.6% vs the market model (p = 0.52 against random Fridays), no different from an ordinary week.
- Read: the shopping weekend itself is priced in; the measurable move is a giveback in the weeks after, a sell-the-news pattern.

![Black Friday and Boxing Day](docs/img/holiday_us.png)
![Black Friday and Boxing Day](docs/img/holiday_ca.png)

### The New Year's resolution trade

- Attention is real and predictable. Wikipedia views in January vs an average month: 'New Year's resolution' 6.1x, 'Gym' 1.2x, 'Planet Fitness' 1.6x.
- Prices: January ranks 12 of 12 for the fitness basket vs the S&P 500 (-1.3% on average, p = 0.48, ahead in 38% of 21 years), so January carries no reliable premium.
- Read: a demand spike everyone can see on the calendar is public information, and it earns no January premium.

![The New Year's resolution trade](docs/img/resolution_attention.png)
![The New Year's resolution trade](docs/img/resolution_months.png)

### Earnings surprises and the drift after

- First two sessions after the report: beats +1.5% (n=447, p < 0.001), misses -4.5% (n=106, p < 0.001).
- A miss moves the stock 3.0x as far as a beat: the market punishes bad news harder than it rewards good news.
- The next 19 sessions: beats -0.4% (p = 0.29), misses -0.3% (p = 0.66). No reliable drift: in these large, heavily covered names the news is priced within two days.
- Size matters: each 10 points of EPS surprise adds about +1.5% to the two-day move (correlation 0.35, n=553).

![Earnings surprises and the drift after](docs/img/earnings_paths.png)

### The pre-FOMC drift

- SPY, 263 scheduled Fed decisions, 1994-2026. The session before the announcement returns +0.1% on average (p = 0.18 against random non-FOMC sessions), vs +0.0% on an ordinary day. On daily data that pre-announcement move is not reliable.
- The announcement session itself returns +0.2% (p = 0.009). Daily closes bundle the hours before the 2pm release with the reaction after it, so day 0 is not a clean read on the drift.
- The two sessions through the decision earn +0.4% (p = 0.004, ahead in 62% of 263).
- Split at 2011 (where the intraday effect was strongest early): the session before the announcement earns +0.2% over 1994-2010 (p = 0.07, n=136) and +0.0% over 2011-2026 (p = 0.96, n=127). On daily closes neither era shows a reliable session-before drift, not even the earlier window where the intraday effect was strongest.
- Testing that gap directly: relabeling which of the 263 announcements are early and which are late, the session-before move is +0.2% early vs +0.0% late, a gap of +0.2% (p = 0.28 from a label permutation, n=136 vs 127). The two eras' session-before moves are not reliably different: the gap sits within what relabeling early and late delivers, so the split eyeballs more than it proves.
- Long Treasuries (TLT) over the same decisions: the session before returns +0.2% (p = 0.04), the announcement session +0.1% (p = 0.18). Here the reliable pre-decision move is in bonds, not equities.

![The pre-FOMC drift](docs/img/fomc_spy.png)
![The pre-FOMC drift](docs/img/fomc_eras.png)
![The pre-FOMC drift](docs/img/fomc_tlt.png)

### Does the pre-FOMC bond rally predict the decision?

- TLT, 167 scheduled Fed decisions 2006-2026 (17 cuts, 124 holds, 26 hikes). The session before the announcement, long Treasuries rallies into the average decision: +0.2% on average (p = 0.02).
- Split by what the Fed went on to do: -0.1% before cuts (p = 0.67, n=17), +0.2% before holds (p = 0.006, n=124), +0.0% before hikes (p = 0.78, n=26).
- Cuts earn -0.1% and hikes +0.0% the day before, a gap of -0.14 points (p = 0.59 by a label permutation that reshuffles which decisions were cuts) - a gap a label permutation cannot tell from chance, so the move is about the same whatever the Fed does.
- Across all 167 decisions the move correlates -0.02 with how dovish the outcome was (p = 0.81 against reshuffled labels); the pre-decision move and how dovish the decision turned out are not reliably linked.
- Read: the pre-FOMC bond rally is a hedge into the event, not a forecast of the decision. The move is largest before holds and the cut-minus-hike gap is within chance, so duration gets bid into the meeting whatever the Fed does. In sample.

![Does the pre-FOMC bond rally predict the decision?](docs/img/fomc_predict_path.png)
![Does the pre-FOMC bond rally predict the decision?](docs/img/fomc_predict_bars.png)

### Santa Claus rally and the turn of the year

- Santa Claus rally, SPY, 21 windows, 2005-2025. The last five December sessions plus the first two of January return +0.6% on average (p = 0.65 against random seven-session stretches, ahead in 71% of 21), vs +0.3% on an ordinary stretch. On this sample it is not reliably different from an ordinary stretch.
- The five sessions after the window add +0.3% (p = 0.99), so the five sessions after the window look ordinary.
- Turn of the year, the last December session through the first five of January (day -1 to 4), small minus large and micro minus large, each against the same randomization null as the Santa window. The classic January small-firm premium lived in the smallest deciles, so the micro-cap proxy is the closer test.
- small caps (IWM) minus SPY, 26 turns, 2001-2026: -0.4% over the turn window (p = 0.23 against random stretches, ahead in 42% of 26), so no reliable small premium over an ordinary stretch.
- micro caps (IWC) minus SPY, 21 turns, 2006-2026: +0.2% over the turn window (p = 0.48 against random stretches, ahead in 52% of 21), so no reliable micro premium over an ordinary stretch.
- small caps (IWM), split at 2010: -1.1% over 2001-2009 (p = 0.05, n=9) vs -0.0% over 2010-2026 (p = 0.93, n=17). So far from a premium, small caps reliably lagged large caps at the turn before 2010 and are indistinguishable from an ordinary stretch since.
- micro caps (IWC), split at 2010: +0.4% over 2006-2009 (p = 0.59, n=4) vs +0.2% over 2010-2026 (p = 0.56, n=17). Neither era shows a reliable micro premium at the turn. The early era is only 4 turns, too few to read on its own.
- Read: the small-firm turn-of-year premium does not survive in these tradeable ETFs. Neither the small-cap nor the micro-cap spread beats an ordinary stretch at the turn, in the full sample or since 2010; a once-real effect found in the smallest deciles decades ago is gone where it could actually be traded. In sample.

![Santa Claus rally and the turn of the year](docs/img/santa_spy.png)
![Santa Claus rally and the turn of the year](docs/img/turn_small_cap.png)
![Santa Claus rally and the turn of the year](docs/img/turn_eras.png)

### Amazon Prime Day

- Summer Prime Day, the flagship sale: Amazon, 12 events 2015-2026, market model vs the S&P 500. Run-up, the five sessions before: +1.3% (p = 0.15), no different from an ordinary session. Prime Day itself, day 0 to 1: -0.1% (p = 0.85), no different from an ordinary session. The three weeks after: -0.2% (p = 0.85), no different from an ordinary session.
- Rival retailers (Walmart, Target, Best Buy, eBay), 48 ticker-events vs the S&P 500. Run-up: -0.3% (p = 0.61), no different from an ordinary session. Prime Day: +1.1% (p = 0.02), stands out from an ordinary session. After: +0.3% (p = 0.49), no different from an ordinary session.
- Fall Prime Big Deal Days, Amazon's second sale each October since 2022: Amazon, 5 events 2022-2026, market model vs the S&P 500. Run-up, the five sessions before: -0.8% (p = 0.44), no different from an ordinary session. The sale itself, day 0 to 1: +1.4% (p = 0.18), no different from an ordinary session. The three weeks after: -0.1% (p = 0.97), no different from an ordinary session.
- Rival retailers (Walmart, Target, Best Buy, eBay), 20 ticker-events vs the S&P 500. Run-up: -1.1% (p = 0.14), no different from an ordinary session. The sale: +0.5% (p = 0.66), no different from an ordinary session. After: +2.0% (p = 0.10), no different from an ordinary session.
- Read: the abnormal move that survives both the placebo null and the cross-sectional t-test sits in the rivals' summer Prime Day event window (+1.1%, p = 0.02), though with 12 windows tested a single survivor is weak evidence; the event itself is otherwise priced in for Amazon and its rivals.

![Amazon Prime Day](docs/img/prime_day.png)
![Amazon Prime Day](docs/img/prime_day_fall.png)

### Do Census advance retail sales surprises move the retail sector?

- Census advance retail sales vs XRT, 87 monthly releases 2019-04-18 to 2026-12-16. The surprise is the advance month-over-month growth minus the trailing 12-month pace, standardized: a model-based expectation, not a Wall Street consensus, so it is a noisier read on the true surprise.
- 6 of the 93 months in the span had no release in the normal mid-month window and are left out, so the sample is the on-schedule prints.
- Average release-day reaction: +0.1% (p = 0.26 against ordinary sessions), so on average the retail sector shows no larger an average move than an ordinary session.
- Surprise vs reaction (the test): each one-standard-deviation upside surprise maps to +0.1% of release-day abnormal return (correlation 0.14, p = 0.19 cross-sectional, p = 0.20 against a shuffled-surprise null, n=87); that slope cannot be told from zero, so the print is priced in or the model surprise is too noisy to read.
- On the 19 releases that surprised by a full standard deviation or more, the retail sector moved the surprise's way 53% of the time.
- Through day 0 to 1 the slope is +0.1% (p = 0.17), so the next session is not a reliable extension.

![Do Census advance retail sales surprises move the retail sector?](docs/img/retail_sales_scatter.png)
![Do Census advance retail sales surprises move the retail sector?](docs/img/retail_sales_path.png)

### Does news tone predict tomorrow's return?

- News tone from the GDELT GKG daily files, 61 days 2026-11-01 to 2026-12-31, for 5 consumer names. Articles a day on average: Amazon 70, Walmart 215, Costco 70, Best Buy 43, McDonald's 154.
- Same session (sanity check): tone and the day's abnormal return are not reliably linked in this sample, correlation -0.04 (p = 0.62, n=185 company-days).
- Next session (the test): a one-standard-deviation tone shock maps to +0.0% of abnormal return (correlation 0.04, p = 0.56 cross-sectional, p = 0.53 against a shuffled-tone null, n=180 company-days across 5 names); that slope cannot be told from zero, so the news is already in the price by the close.
- On the 62 one-standard-deviation shocks, the next session moved the same way 55% of the time.
- Preliminary and in-sample: 42 trading days of tone so far; the test firms up as the panel passes 60 days, growing one session per daily refresh.

![Does news tone predict tomorrow's return?](docs/img/news_tone_series.png)
![Does news tone predict tomorrow's return?](docs/img/news_tone_scatter.png)

### Does the benchmark change the verdict?

- Every headline window is measured twice: against the one-factor market model (the stock less alpha plus beta times the S&P 500) and against the Fama-French three-factor model (a broad market index plus the size and value factors) from Ken French's daily data, through 2026-10-30. The factor file lags the prices, so a few of the most recent events fall outside it and the three-factor counts run a little lower.
- 6 of 6 windows keep the same sign and the same 5% verdict under both benchmarks.
- No window changes its verdict, so these findings do not hinge on using the simple market model rather than a size- and value-adjusted benchmark.
- The strongest effect, PLNT November report, day 0 to 1, is unmoved: +12.4% under the market model and +12.4% under the three-factor model (p < 0.001), so it is not an artifact of the benchmark. In sample.
- The size and value loadings show what the three-factor benchmark strips out. The largest size tilt is PLNT November report, day 0 to 1 at +0.55 on SMB (small minus big), and the largest value tilt is Prime Day run-up, day minus 5 to minus 1 at -0.71 on HML (high minus low book-to-market); a loading away from zero is the exposure the simple market model leaves in the abnormal return and the three-factor fit removes.

![Does the benchmark change the verdict?](docs/img/robustness.png)

<!-- RESULTS:END -->

## Run it

```bash
pip install -r requirements.txt
python -m mel.report        # rebuild results/, docs/img/ and this README section
python -m pytest -q         # tests, including a synthetic event study with a planted effect
```

Prices come from Yahoo Finance through `yfinance` and are cached locally, not committed. Attention data
is Wikipedia pageviews from the Wikimedia API (CC0).

## Layout

```
mel/data.py          prices (cached), Wikipedia pageviews, forming-bar guard
mel/dates.py         Thanksgiving, Black Friday, Cyber Monday, Boxing Day, placebo Fridays
mel/eventstudy.py    market model, CAR/CAAR, BMP, sign test, bootstrap, placebo bands
mel/factormodel.py   Fama-French three-factor event study, same machinery with a richer benchmark
mel/randtest.py      event-time return path with a randomization null (for an index or a spread)
mel/stats.py         t-test, Benjamini-Hochberg, bootstrap, empirical p-values
mel/studies/         one module per question
mel/report.py        runs everything, writes results/*.json, README section, docs/ site
mel/daily.py         the daily refresh: rebuild, journal, commit
```

What comes next is in [ROADMAP.md](ROADMAP.md); what changed each day is in [JOURNAL.md](JOURNAL.md).

Research and education only. Nothing here is investment advice, and every result is historical.
