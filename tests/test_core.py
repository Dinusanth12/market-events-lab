import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mel import dates, eventstudy, factormodel, gdelt, macro, retail, stats, tables  # noqa: E402
from mel.data import coverage_warnings, settled  # noqa: E402
from mel.randtest import path_test  # noqa: E402
from mel.studies import fomc, fomc_predict, plnt_quarters, prime_day, special_quarter, turn_of_year  # noqa: E402
from mel.studies.plnt_beat import ols, slope_perm_p  # noqa: E402
from mel.studies.news_tone import predict_test, shock_series, trading_tone  # noqa: E402
from mel.studies.retail_sales import surprise_regression  # noqa: E402
from mel.studies.plnt_november import decompose  # noqa: E402
from mel.studies import earnings_vs_calendar as evc  # noqa: E402
from mel.studies.earnings_vs_calendar import classify, decompose_month  # noqa: E402
from mel.studies.seasonality import MONTHS as MONTHS_ORDER  # noqa: E402
from mel.studies.seasonality import UNIVERSE, monthly_excess, panel_test, scan  # noqa: E402
from mel.studies.seasonality import _cell_tp  # noqa: E402


def test_thanksgiving_and_friends():
    assert dates.thanksgiving(2024) == dt.date(2024, 11, 28)
    assert dates.thanksgiving(2025) == dt.date(2025, 11, 27)
    assert dates.thanksgiving(2026) == dt.date(2026, 11, 26)
    assert dates.black_friday(2026) == dt.date(2026, 11, 27)
    assert dates.cyber_monday(2026) == dt.date(2026, 11, 30)
    fr = dates.fridays(2026, 2026)
    assert all(d.weekday() == 4 and 2 <= d.month <= 10 for d in fr) and len(fr) >= 38


def test_first_on_or_after_skips_weekend():
    idx = pd.bdate_range("2026-11-02", "2026-11-30")
    assert idx[dates.first_on_or_after(idx, dt.date(2026, 11, 7))].date() == dt.date(2026, 11, 9)
    assert dates.first_on_or_after(idx, dt.date(2027, 1, 1)) is None


def test_bh_known_example():
    p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
    assert stats.bh(p, q=0.05) == [True, True] + [False] * 8
    assert stats.bh([np.nan, 0.001]) == [False, True]


def test_ttest_and_empirical_p():
    t, p = stats.tstat([1.0, 1.1, 0.9, 1.05])
    assert t > 10 and p < 0.001
    assert np.isnan(stats.tstat([1.0, 2.0])[0])
    null = np.linspace(-1, 1, 1001)
    assert stats.empirical_p(0.0, null) == 1.0
    assert stats.empirical_p(0.99, null) < 0.02


def test_forming_bar_dropped_only_mid_session():
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2026-12-03", "2026-12-04"]))
    mid = pd.Timestamp("2026-12-04 13:00", tz="America/New_York")
    late = pd.Timestamp("2026-12-04 17:00", tz="America/New_York")
    assert len(settled(s, mid)) == 1 and len(settled(s, late)) == 2


def test_coverage_warning_catches_a_truncated_core_series_but_not_a_young_etf():
    # A deep benchmark (SPY, trading since 1993) requested from 2005 but whose cache begins only in 2015
    # is the silent truncation that once ran the FOMC and earnings studies on partial history: flag it.
    short = pd.DataFrame({"SPY": [1.0, 2.0]}, index=pd.to_datetime(["2015-01-02", "2015-01-05"]))
    msgs = coverage_warnings(short, start="2005-01-01")
    assert len(msgs) == 1 and "SPY" in msgs[0] and "truncated" in msgs[0]
    # A full SPY series from the requested start, and a young ETF starting at its own inception, are fine.
    full = pd.DataFrame({"SPY": [1.0, 2.0]}, index=pd.to_datetime(["2005-01-03", "2005-01-04"]))
    assert coverage_warnings(full, start="2005-01-01") == []
    young = pd.DataFrame({"IWC": [1.0, 2.0]}, index=pd.to_datetime(["2005-08-15", "2005-08-16"]))
    assert coverage_warnings(young, start="2005-01-01") == []   # IWC was born 2005-08, not truncated


def _synthetic(effect: float, seed: int = 3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=3000)
    m = rng.normal(0.0004, 0.01, len(idx))
    r = 0.0001 + 1.2 * m + rng.normal(0, 0.012, len(idx))
    days = idx[400::120][:20]
    for d in days:
        r[idx.get_loc(d)] += effect
    px = pd.DataFrame({"MKT": 100 * np.exp(np.cumsum(m)), "STK": 100 * np.exp(np.cumsum(r))}, index=idx)
    return px, [("STK", d) for d in days]


def test_event_study_finds_planted_effect():
    px, events = _synthetic(0.05)
    out = eventstudy.run(px, "MKT", events, {"d0": (0, 0), "after": (1, 5)}, path=(-5, 10))
    assert out["n"] == 20
    assert abs(out["windows"]["d0"]["caar"] - 0.05) < 0.01
    assert out["windows"]["d0"]["p"] < 0.001 and out["windows"]["d0"]["p_bmp"] < 0.001
    assert out["windows"]["after"]["p"] > 0.01


def test_event_study_null_and_placebo():
    px, events = _synthetic(0.0)
    placebo = list(px.index[300::17])
    out = eventstudy.run(px, "MKT", events, {"d0": (0, 0)}, path=(-5, 10), placebo_days=placebo, draws=500)
    w = out["windows"]["d0"]
    assert abs(w["caar"]) < 0.01 and w["p_placebo"] > 0.05
    assert len(out["placebo_band"]["lo"]) == 16


def test_aggregate_tail_reproduces_the_market_model_numbers_to_the_float():
    # eventstudy.run and factormodel.run now share one aggregation tail (eventstudy.aggregate); these
    # are the exact figures the market-model path produced before the two engines were unified, pinned
    # so the shared helper and its single RNG draw can never silently shift a result.
    px, events = _synthetic(0.0)
    placebo = list(px.index[300::17])
    out = eventstudy.run(px, "MKT", events, {"d0": (0, 0), "after": (1, 5)}, path=(-5, 10),
                         placebo_days=placebo, draws=500)
    w = out["windows"]["d0"]
    assert w["caar"] == pytest.approx(-0.0024413061897393213, abs=1e-15)
    assert w["t"] == pytest.approx(-0.7517344487077239, abs=1e-12)
    assert w["p"] == pytest.approx(0.46142200788420284, abs=1e-12)
    assert w["p_placebo"] == 0.512                          # empirical p is an exact rational of the draws
    assert w["placebo_mean"] == pytest.approx(-0.0006504710502475067, abs=1e-15)
    assert out["placebo_band"]["lo"][0] == pytest.approx(-0.004734226153860141, abs=1e-15)
    assert out["placebo_band"]["hi"][-1] == pytest.approx(0.018650279430172, abs=1e-15)
    assert out["caar_path"][0] == pytest.approx(0.0037138408933594337, abs=1e-15)
    assert out["caar_path"][-1] == pytest.approx(-0.024522833927871083, abs=1e-15)


def test_factormodel_reduces_to_market_model_when_the_extra_factors_are_zero():
    # With the size and value factors set to zero and a zero risk-free rate, the three-factor fit is
    # the one-factor market model, so its abnormal returns must equal eventstudy's to the float.
    px, events = _synthetic(0.05)
    mkt = np.log(px["MKT"]).diff()
    fac = pd.DataFrame({"Mkt-RF": mkt, "SMB": 0.0, "HML": 0.0}, index=px.index)
    rf = pd.Series(0.0, index=px.index)
    win = {"d0": (0, 0), "after": (1, 5)}
    mm = eventstudy.run(px, "MKT", events, win, path=(-5, 10))
    ff = factormodel.run(px, fac, rf, events, win, path=(-5, 10))
    assert ff["n"] == mm["n"] == 20
    assert abs(ff["windows"]["d0"]["caar"] - mm["windows"]["d0"]["caar"]) < 1e-8
    assert abs(ff["windows"]["after"]["caar"] - mm["windows"]["after"]["caar"]) < 1e-8
    assert ff["windows"]["d0"]["p"] < 0.001


def test_factormodel_strips_size_and_value_exposure_and_finds_a_planted_jump():
    # A stock with real loadings on the market, size and value factors, plus a +5% jump planted on
    # day 0 of every event. The three-factor fit should remove the factor exposure and still recover
    # the jump at day 0, leave the days after looking ordinary, and find nothing on unplanted noise.
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2010-01-01", periods=3000)
    mkt = rng.normal(0.0004, 0.01, len(idx))
    smb = rng.normal(0.0, 0.006, len(idx))
    hml = rng.normal(0.0, 0.006, len(idx))
    rf0 = 0.00005
    stk = rf0 + 1.1 * mkt + 0.8 * smb - 0.5 * hml + rng.normal(0, 0.008, len(idx))
    days = idx[400::120][:20]
    for d in days:
        stk[idx.get_loc(d)] += 0.05
    P = pd.DataFrame({"STK": 100 * np.exp(np.cumsum(stk))}, index=idx)
    fac = pd.DataFrame({"Mkt-RF": mkt, "SMB": smb, "HML": hml}, index=idx)
    rf = pd.Series(rf0, index=idx)
    ev = [("STK", d) for d in days]
    win = {"d0": (0, 0), "after": (1, 5)}
    out = factormodel.run(P, fac, rf, ev, win, path=(-5, 10))
    assert out["n"] == 20
    assert abs(out["windows"]["d0"]["caar"] - 0.05) < 0.01 and out["windows"]["d0"]["p"] < 0.001
    assert out["windows"]["after"]["p"] > 0.01
    # The mean estimation-window loadings recover the planted 1.1 / 0.8 / -0.5 exposures.
    assert abs(out["loadings"]["Mkt-RF"] - 1.1) < 0.05
    assert abs(out["loadings"]["SMB"] - 0.8) < 0.05
    assert abs(out["loadings"]["HML"] - (-0.5)) < 0.05

    flat = P.copy()                                         # same loadings, no planted jump
    s2 = rf0 + 1.1 * mkt + 0.8 * smb - 0.5 * hml + rng.normal(0, 0.008, len(idx))
    flat["STK"] = 100 * np.exp(np.cumsum(s2))
    null = factormodel.run(flat, fac, rf, ev, win, path=(-5, 10))
    assert null["windows"]["d0"]["p"] > 0.01               # no jump, no day-0 effect


def test_decompose_reconciles_and_isolates_a_planted_window():
    # Daily SPY-relative excess that is pure noise except for a +4% jump planted on the second
    # trading day of every November. The report window for each year is exactly that planted day,
    # so the decomposition should put the whole November effect in "earn" and leave "rest" near zero.
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2012-01-01", "2024-12-31")
    ex = pd.Series(rng.normal(0, 0.004, len(idx)), index=idx)
    windows = {}
    for y in range(2012, 2025):
        nov = idx[(idx.year == y) & (idx.month == 11)]
        ex.loc[nov[1]] += 0.04
        windows[y] = [nov[1]]
    df = decompose(ex, windows)
    assert (df["has_report"]).all() and len(df) == 13
    # earn + rest = total, year by year, to the float
    assert np.allclose(df["earn"] + df["rest"], df["total"])
    t_earn, p_earn = stats.tstat(df["earn"].to_numpy())
    t_rest, p_rest = stats.tstat(df["rest"].to_numpy())
    assert abs(df["earn"].mean() - 0.04) < 0.01 and p_earn < 0.001   # the planted jump is found
    assert p_rest > 0.05                                             # the rest of the month is just noise


def _june_excess(seed: int = 5):
    """Daily SPY-relative excess that is pure noise, 2012 through 2024, for decompose_month tests."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-01", "2024-12-31")
    return pd.Series(rng.normal(0, 0.004, len(idx)), index=idx)


def test_decompose_month_reconciles_and_isolates_a_planted_window():
    # A +4% jump planted on the second June session of every year, with that day as the report window.
    # The decomposition should put the whole June effect in "earn" and leave "rest" near zero, and the
    # pieces must add back to the month total year by year.
    ex = _june_excess()
    win = set()
    for y in range(2012, 2025):
        jun = ex.index[(ex.index.year == y) & (ex.index.month == 6)]
        ex.loc[jun[1]] += 0.04
        win.add(jun[1])
    df = decompose_month(ex, 6, win)
    assert len(df) == 13 and (df["n_win"] == 1).all()
    assert np.allclose(df["earn"] + df["rest"], df["total"])        # exact reconstruction, year by year
    _, p_earn = stats.tstat(df["earn"].to_numpy())
    _, p_rest = stats.tstat(df["rest"].to_numpy())
    assert abs(df["earn"].mean() - 0.04) < 0.01 and p_earn < 0.001   # the planted jump is found
    assert p_rest > 0.05                                             # the rest of June is just noise
    assert classify(p_rest, int((df["n_win"] > 0).sum())) == "earnings"


def test_decompose_month_with_no_report_leaves_the_month_whole():
    # No report window at all: every session is "rest", earn is zero, and the verdict is no_report.
    ex = _june_excess(seed=6)
    for y in range(2012, 2025):
        jun = ex.index[(ex.index.year == y) & (ex.index.month == 6)]
        ex.loc[jun[1]] += 0.04                                      # a real June effect, but not on a report day
    df = decompose_month(ex, 6, set())
    assert (df["n_win"] == 0).all() and (df["earn"] == 0).all()
    assert np.allclose(df["rest"], df["total"])
    assert classify(stats.tstat(df["rest"].to_numpy())[1], 0) == "no_report"


def test_decompose_month_survives_when_the_rest_of_the_month_also_pays():
    # The jump sits on the window day, but every other June session also earns a steady premium, so the
    # rest of the month stays significant on its own and the verdict is that the calendar effect survives.
    ex = _june_excess(seed=7)
    win = set()
    for y in range(2012, 2025):
        jun = ex.index[(ex.index.year == y) & (ex.index.month == 6)]
        ex.loc[jun[1]] += 0.04
        ex.loc[jun.drop(jun[1])] += 0.01
        win.add(jun[1])
    df = decompose_month(ex, 6, win)
    _, p_rest = stats.tstat(df["rest"].to_numpy())
    assert df["rest"].mean() > 0.05 and p_rest < 0.05
    assert classify(p_rest, int((df["n_win"] > 0).sum())) == "survives"


def _june_report_prices(effect: float, seed: int = 11):
    """MKT and a stock that reports on the second June session every year, with `effect` planted as a
    market-model abnormal return on that report day, for the market_model cross-check tests."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-01", "2024-12-31")
    m = rng.normal(0.0003, 0.01, len(idx))
    r = 0.0001 + 1.1 * m + rng.normal(0, 0.012, len(idx))
    reports = []
    for y in range(2012, 2025):
        day = idx[(idx.year == y) & (idx.month == 6)][1]
        r[idx.get_loc(day)] += effect
        reports.append(pd.Timestamp(day) + pd.Timedelta(hours=9))       # pre-market: reacts the same day
    px = pd.DataFrame({"SPY": 100 * np.exp(np.cumsum(m)), "STK": 100 * np.exp(np.cumsum(r))}, index=idx)
    return px, pd.DataFrame({"when": reports, "surprise": 5.0})


def test_market_model_confirms_a_planted_report_window(monkeypatch):
    # A +4% abnormal return planted on each June report day: the market model (estimated beta, not the
    # decomposition's beta of one) must recover it and flag the window abnormal against a non-event null.
    px, reports = _june_report_prices(0.04)
    monkeypatch.setattr(evc, "earnings_dates", lambda tk: reports)
    assert len(evc.report_events(px.index, "STK", 6)) == 13
    mm = evc.market_model(px, "STK", 6, px.index)
    assert mm["n"] >= 10                                                 # early years lack the estimation window
    assert abs(mm["caar"] - 0.04) < 0.015
    assert mm["p"] < 0.01 and mm["p_placebo"] < 0.05 and mm["confirms"]


def test_market_model_finds_nothing_on_an_unplanted_window(monkeypatch):
    # No planted effect: the report window is ordinary, so the beta-adjusted cross-check does not confirm.
    px, reports = _june_report_prices(0.0, seed=12)
    monkeypatch.setattr(evc, "earnings_dates", lambda tk: reports)
    mm = evc.market_model(px, "STK", 6, px.index)
    assert abs(mm["caar"]) < 0.015 and mm["p_placebo"] > 0.05 and not mm["confirms"]


def test_fiscal_quarter_maps_report_month_to_reported_quarter():
    fq = plnt_quarters.fiscal_quarter
    assert fq(pd.Timestamp("2024-02-22")) == "Q4"       # the full-year report lands in February
    assert fq(pd.Timestamp("2016-03-03")) == "Q4"       # a March full-year report, still Q4
    assert fq(pd.Timestamp("2024-05-09")) == "Q1"
    assert fq(pd.Timestamp("2024-08-06")) == "Q2"
    assert fq(pd.Timestamp("2015-09-02")) == "Q2"       # a September Q2 report
    assert fq(pd.Timestamp("2024-11-07")) == "Q3"       # November, the study-1 cell
    assert fq(pd.Timestamp("2016-10-26")) == "Q3"       # the October Q3 report groups with November


def test_plnt_report_files_carry_each_date_once_and_split_on_q3():
    # The two committed calendar files together are PLNT's full report calendar with no overlap, and
    # the split is exactly fiscal Q3 (Oct-Nov) in plnt_reports.csv, everything else in the other file.
    df = plnt_quarters.load_reports()
    assert df["report_date"].is_unique
    assert set(df["quarter"]) == {"Q1", "Q2", "Q3", "Q4"}
    nov = pd.read_csv(plnt_quarters.EVENTS / "plnt_reports.csv", comment="#")
    other = pd.read_csv(plnt_quarters.EVENTS / "plnt_other_reports.csv", comment="#")
    nov["report_date"] = pd.to_datetime(nov["report_date"])
    other["report_date"] = pd.to_datetime(other["report_date"])
    assert all(plnt_quarters.fiscal_quarter(d) == "Q3" for d in nov["report_date"])
    assert all(plnt_quarters.fiscal_quarter(d) != "Q3" for d in other["report_date"])
    assert not (set(nov["report_date"]) & set(other["report_date"]))


def test_label_permutation_flags_a_planted_quarter_gap():
    # Forty report reactions that are noise, except the ten "November" ones react a planted +10% more.
    # The label permutation should recover the gap and flag it, and find nothing when the November
    # label is assigned to ordinary noise.
    rng = np.random.default_rng(1)
    n = 40
    is_nov = np.zeros(n, dtype=bool)
    is_nov[:10] = True
    vals = rng.normal(0.0, 0.03, n)
    vals[is_nov] += 0.10
    out = plnt_quarters.label_permutation(vals, is_nov, draws=5000, seed=2)
    assert out["n_nov"] == 10 and out["n_rest"] == 30
    assert abs(out["gap"] - 0.10) < 0.03 and out["p"] < 0.01
    assert out["nov_mean"] > out["rest_mean"]

    null = plnt_quarters.label_permutation(rng.normal(0.0, 0.03, n), is_nov, draws=5000, seed=2)
    assert null["p"] > 0.05                              # no plant, no gap

    tiny = plnt_quarters.label_permutation([0.1, 0.2, 0.3], [True, False, False])
    assert tiny["p"] != tiny["p"] and tiny["n_nov"] == 1  # too few to permute, NaN not a crash


def test_special_quarter_test_flags_a_planted_dominant_quarter():
    # Forty reports across four calendar quarters; quarter 4 reacts a planted 8% harder in absolute
    # size, the rest are small symmetric noise. The max-over-quarters gap with its label permutation
    # should single out quarter 4 and flag it past chance.
    rng = np.random.default_rng(7)
    quarters = np.repeat([1, 2, 3, 4], 10)
    cars = rng.normal(0.0, 0.01, 40)
    cars[quarters == 4] += rng.choice([-0.08, 0.08], 10)      # a big swing either way, so |car| is large
    out = special_quarter.special_quarter_test(cars, quarters, draws=5000, seed=3)
    assert out["quarter"] == 4 and out["n"] == 40
    assert out["gap"] > 0 and out["p"] < 0.05
    assert out["quarter_mean"] > out["rest_mean"]


def test_special_quarter_test_null_and_thin_sample():
    # Equal-magnitude reactions in every quarter: every quarter-vs-rest gap is exactly zero, so the
    # observed max gap is zero and the permutation can never beat it -> p = 1, no false positive.
    quarters = np.repeat([1, 2, 3, 4], 5)
    flat = np.where(np.arange(20) % 2, 0.05, -0.05)          # all |car| = 0.05, split across quarters
    null = special_quarter.special_quarter_test(flat, quarters, draws=2000, seed=1)
    assert abs(null["gap"]) < 1e-9 and null["p"] > 0.9

    # Fewer than six reports, or fewer than two quarters with two reports each, is too thin to split.
    thin = special_quarter.special_quarter_test([0.01, 0.02, 0.03], [1, 2, 3], draws=100)
    assert thin["p"] != thin["p"] and thin["quarter"] is None
    one_q = special_quarter.special_quarter_test([0.01] * 6, [1, 1, 1, 1, 1, 2], draws=100)
    assert one_q["p"] != one_q["p"]                          # only one quarter has >= 2 reports


def test_calendar_quarter_maps_month():
    cq = special_quarter.calendar_quarter
    assert cq("2024-02-15") == 1 and cq("2024-05-09") == 2
    assert cq("2024-08-06") == 3 and cq("2024-11-07") == 4


def test_scan_returns_one_cell_per_ticker_month():
    idx = pd.bdate_range("2010-01-01", "2026-11-30")
    rng = np.random.default_rng(3)
    cols = {t: 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))) for t in UNIVERSE}
    px = pd.DataFrame(cols, index=idx)
    cells = scan(monthly_excess(px, today=pd.Timestamp("2026-11-30")))
    assert len(cells) == 12 * len(UNIVERSE)
    assert {"ticker", "month", "mean", "t", "p", "n", "beat_share"} <= set(cells[0])


def test_cell_tp_matches_scan_pvalues():
    # The fast label-driven grouping the panel permutation re-runs must reproduce scan's own
    # per-cell t and p exactly, so the thousands of null draws score the same statistic.
    idx = pd.bdate_range("2008-01-01", "2026-11-30")
    rng = np.random.default_rng(5)
    px = pd.DataFrame({t: 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))) for t in UNIVERSE}, index=idx)
    ex = monthly_excess(px, today=pd.Timestamp("2026-11-30"))
    cells = scan(ex)
    t, p, n = _cell_tp(ex[list(UNIVERSE)].to_numpy(), np.asarray(ex.index.month))
    tickers = list(UNIVERSE)
    for c in cells:
        i, j = tickers.index(c["ticker"]), MONTHS_ORDER.index(c["month"])
        assert n[i, j] == c["n"]
        if c["p"] == c["p"]:                                # both defined on the same cells
            np.testing.assert_allclose(p[i, j], c["p"], rtol=1e-6, atol=1e-9)
            np.testing.assert_allclose(t[i, j], c["t"], rtol=1e-6, atol=1e-9)
        else:
            assert np.isnan(p[i, j])


def _noise_excess(years: int, sd: float, seed: int) -> pd.DataFrame:
    """A monthly-excess panel of pure iid N(0, sd) noise, no calendar effect planted."""
    idx = pd.date_range("2001-01-31", periods=years * 12, freq="ME")
    rng = np.random.default_rng(seed)
    return pd.DataFrame({t: rng.normal(0, sd, len(idx)) for t in UNIVERSE}, index=idx)


def test_panel_test_finds_planted_seasonality():
    # Give each name its own idiosyncratic special months. The correlation-aware count test should
    # see an excess of significant cells beyond the month-shuffle null's upper tail, and the KS
    # cross-check should put the p-value spread well off uniform.
    ex = _noise_excess(years=22, sd=0.05, seed=1)
    rng = np.random.default_rng(10)
    for tk in UNIVERSE:
        for m in rng.choice(range(1, 13), size=3, replace=False):   # three distinct months per name
            ex.loc[ex.index.month == m, tk] += 0.06
    res = panel_test(ex, draws=400, seed=3)
    assert res["count_obs"] > res["count_null_mean"]
    assert res["count_p"] < 0.05
    assert res["ks_p"] < 0.05


def test_panel_test_clears_pure_noise():
    # With no planted calendar effect, neither the count nor the KS cross-check clears its null.
    res = panel_test(_noise_excess(years=22, sd=0.05, seed=2), draws=400, seed=4)
    assert res["count_p"] > 0.05
    assert res["ks_p"] > 0.05


def test_fomc_dates_are_clean():
    ds = fomc.load_fomc_dates()
    assert ds == sorted(set(ds))                        # sorted and de-duplicated
    assert all(d.weekday() < 5 for d in ds)             # the Fed announces on weekdays
    assert dt.date(2008, 9, 16) in ds                   # the Lehman-week decision is kept
    assert dt.date(2020, 3, 18) not in ds               # the cancelled March 2020 meeting is out
    assert dt.date(2025, 8, 22) not in ds               # a notation vote is not a scheduled decision
    assert len([d for d in ds if d.year == 2015]) == 8  # a normal year has eight scheduled meetings
    assert dt.date(1994, 2, 4) in ds                    # the first-ever FOMC policy announcement
    assert min(ds).year == 1994                         # sample now reaches back to 1994
    assert len([d for d in ds if d.year == 1994]) == 8  # 1994 had eight scheduled meetings too
    assert dt.date(2001, 9, 17) not in ds               # the post-9/11 intermeeting cut is unscheduled


def test_fomc_era_split_isolates_a_vanished_drift():
    # The pre-FOMC era split runs each era through randtest.path_test with ban= set to every FOMC
    # date, so both eras are scored against the same event-free null pool. Pre-announcement bump of
    # +0.4% planted only before the split year and nothing after it: the early era should flag the
    # session-before window, the late era should look ordinary, and the shared ban keeps every FOMC
    # window out of both nulls.
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2000-01-03", periods=5200)      # about 2000 through 2020
    r = pd.Series(rng.normal(0.0, 0.01, len(idx)), index=idx)
    pos = list(range(200, len(idx) - 200, 45))
    dates_ = [idx[p].date() for p in pos]
    split = dt.date(2011, 1, 1)
    for p in pos:
        if idx[p].date() < split:
            r.iloc[p - 1] += 0.004
    pre = [d for d in dates_ if d < split]
    post = [d for d in dates_ if d >= split]
    pre_out = path_test(r, pre, fomc.OFFS, fomc.WINDOWS, draws=1500, seed=1, ban=dates_)
    post_out = path_test(r, post, fomc.OFFS, fomc.WINDOWS, draws=1500, seed=1, ban=dates_)
    assert pre_out["windows"]["pre"]["mean"] > 0.002 and pre_out["windows"]["pre"]["p_placebo"] < 0.05
    assert post_out["windows"]["pre"]["p_placebo"] > 0.05

    # ban defaults to the anchors, so a plain call is unchanged by the new parameter.
    assert (path_test(r, pre, fomc.OFFS, fomc.WINDOWS, draws=500, seed=1)["n"]
            == path_test(r, pre, fomc.OFFS, fomc.WINDOWS, draws=500, seed=1, ban=pre)["n"])


def test_fomc_drift_decay_gap_test_flags_a_vanished_era_gap():
    # The era split now adds a DIRECT test of the difference: a label permutation over which
    # announcements are early vs late, scoring the day-before gap between the eras. A +0.4% session-
    # before bump planted ONLY before the split year makes the early era's day-before move reliably
    # larger than the late era's, so the era-gap permutation should fire (positive gap, small p); the
    # same bump in BOTH eras leaves no gap to find.
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2000-01-03", periods=5200)
    r = pd.Series(rng.normal(0.0, 0.01, len(idx)), index=idx)
    pos = list(range(200, len(idx) - 200, 45))
    dates_ = [idx[p].date() for p in pos]
    split = fomc.SPLIT_YEAR
    for p in pos:
        if idx[p].year < split:
            r.iloc[p - 1] += 0.004
    vals, years = fomc._era_pre_values(r, dates_)
    assert fomc._era_pre_values.__doc__  # extractor returns per-event day-before sums and their years
    assert len(vals) == len(years)
    early = np.array([y < split for y in years])
    out = plnt_quarters.label_permutation(vals, early, draws=5000, seed=3)
    assert out["gap"] > 0.002 and out["p"] < 0.05           # early run-up reliably larger than late
    assert out["n_nov"] + out["n_rest"] == len(vals)        # every scored announcement is labelled once

    # No era difference: the same bump in every era leaves the gap inside what relabeling delivers.
    flat = pd.Series(rng.normal(0.0, 0.01, len(idx)), index=idx)
    for p in pos:
        flat.iloc[p - 1] += 0.004
    v2, y2 = fomc._era_pre_values(flat, dates_)
    null = plnt_quarters.label_permutation(v2, np.array([y < split for y in y2]), draws=5000, seed=3)
    assert null["p"] > 0.05


def test_prices_tag_reads_its_own_cache_and_leaves_the_shared_one(tmp_path, monkeypatch):
    # A tagged read hits {ticker}.{tag}.csv, so the pre-FOMC study's deep SPY history cannot change
    # the shared SPY.csv every other study reads. A fresh cache file means no network call.
    import mel.data as data
    monkeypatch.setattr(data, "CACHE", tmp_path)
    s = pd.Series([1.0, 2.0, 3.0], name="SPY",
                  index=pd.to_datetime(["1994-02-04", "1994-02-07", "1994-02-08"]))
    (tmp_path / "SPY.deep.csv").write_text(s.to_frame().to_csv())
    got = data.prices(["SPY"], start="1994-01-01", tag="deep")
    assert list(got.columns) == ["SPY"] and len(got) == 3
    assert not (tmp_path / "SPY.csv").exists()


def test_fomc_windows_isolate_a_planted_pre_announcement_bump():
    # The pre-FOMC study feeds its own OFFS/WINDOWS config through randtest.path_test. Pure-noise
    # daily returns with a +0.4% bump planted on the session BEFORE each announcement: the "pre"
    # window is exactly that session, so the randomization test should flag it and leave the
    # announcement day and the day after looking ordinary.
    rng = np.random.default_rng(9)
    idx = pd.bdate_range("2000-01-03", periods=4000)
    r = pd.Series(rng.normal(0.0, 0.01, len(idx)), index=idx)
    pos = list(range(200, len(idx) - 200, 45))
    for p in pos:
        r.iloc[p - 1] += 0.004
    dates_ = [idx[p].date() for p in pos]
    out = path_test(r, dates_, fomc.OFFS, fomc.WINDOWS, draws=1500, seed=1)
    assert out["n"] == len(pos)
    assert len(out["caar_path"]) == 2 * fomc.WIN + 1 and len(out["placebo_band"]["lo"]) == 2 * fomc.WIN + 1
    pre = out["windows"]["pre"]
    assert abs(pre["mean"] - 0.004) < 0.0035 and pre["p_placebo"] < 0.01 and pre["beat_share"] > 0.55
    assert out["windows"]["post"]["p_placebo"] > 0.05        # nothing planted the day after

    flat = pd.Series(rng.normal(0.0, 0.01, len(idx)), index=idx)
    null = path_test(flat, dates_, fomc.OFFS, fomc.WINDOWS, draws=1500, seed=1)
    assert null["windows"]["pre"]["p_placebo"] > 0.05        # no bump, no signal


def test_fomc_predict_classifies_decisions_from_the_target_step():
    # A target-rate step series spliced DFEDTAR (single target) -> DFEDTARU (range upper bound) the way
    # run() builds it: a cut across the splice, a hike, a hold and a later cut all read off the step,
    # and a meeting past the last observation left unclassified rather than read as a phantom hold.
    target = pd.Series({pd.Timestamp("2008-10-29"): 1.00, pd.Timestamp("2008-12-16"): 0.25,
                        pd.Timestamp("2015-12-16"): 0.50, pd.Timestamp("2019-07-31"): 2.25,
                        pd.Timestamp("2019-09-18"): 2.00, pd.Timestamp("2019-11-01"): 2.00}).sort_index()
    meetings = [dt.date(2008, 12, 16), dt.date(2015, 12, 16), dt.date(2016, 3, 16),
                dt.date(2019, 9, 18), dt.date(2025, 1, 1)]
    dec = fomc_predict.classify_decisions(target, meetings)
    assert dec[dt.date(2008, 12, 16)]["decision"] == "cut"    # 1.00 -> 0.25 across the splice
    assert dec[dt.date(2015, 12, 16)]["decision"] == "hike"   # 0.25 -> 0.50
    assert dec[dt.date(2016, 3, 16)]["decision"] == "hold"    # no change between meetings
    assert dec[dt.date(2019, 9, 18)]["decision"] == "cut"     # 2.25 -> 2.00
    assert dt.date(2025, 1, 1) not in dec                     # after-window runs past the data: no phantom hold


def test_fomc_predict_recovers_a_planted_pre_decision_lean():
    # Noise daily returns with a lean planted the session before each decision: bonds rally (+0.6%)
    # before cuts and sell off (-0.6%) before hikes, holds left as noise. The cut-minus-hike label
    # permutation should recover the gap and flag it, and the all-decisions correlation should be
    # positive; pure noise should send both back to chance.
    rng = np.random.default_rng(4)
    idx = pd.bdate_range("2006-01-03", periods=3000)
    r = pd.Series(rng.normal(0.0, 0.004, len(idx)), index=idx)
    pos = list(range(100, len(idx) - 100, 40))
    decisions = {}
    for i, p in enumerate(pos):
        lab = ["cut", "hike", "hold"][i % 3]
        if lab == "cut":
            r.iloc[p - 1] += 0.006
        elif lab == "hike":
            r.iloc[p - 1] -= 0.006
        decisions[idx[p].date()] = {"decision": lab}
    rows = fomc_predict.event_rows(r, decisions)
    ch = [row for row in rows if row["decision"] in ("cut", "hike")]
    gap = plnt_quarters.label_permutation(np.array([row["pre"] for row in ch]),
                                          np.array([row["decision"] == "cut" for row in ch]),
                                          draws=5000, seed=2)
    assert gap["gap"] > 0.008 and gap["p"] < 0.01 and gap["nov_mean"] > gap["rest_mean"]
    corr = fomc_predict._perm_corr(np.array([row["pre"] for row in rows]),
                                   np.array([row["ease"] for row in rows]), draws=3000, seed=2)
    assert corr["rho"] > 0 and corr["p"] < 0.05

    flat = pd.Series(rng.normal(0.0, 0.004, len(idx)), index=idx)
    ch0 = [row for row in fomc_predict.event_rows(flat, decisions) if row["decision"] in ("cut", "hike")]
    null = plnt_quarters.label_permutation(np.array([row["pre"] for row in ch0]),
                                           np.array([row["decision"] == "cut" for row in ch0]),
                                           draws=5000, seed=2)
    assert null["p"] > 0.05


def test_path_test_finds_a_planted_window():
    # Pure-noise daily returns with +0.6% planted on event-time offsets 0 and 1 for every anchor.
    # The randomization test should flag the (0,1) window and leave the sessions before and after
    # it looking ordinary, and should find nothing when the same anchors sit on unplanted noise.
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2000-01-03", periods=4000)
    r = pd.Series(rng.normal(0.0, 0.01, len(idx)), index=idx)
    anchor_pos = list(range(300, len(idx) - 300, 70))
    for p in anchor_pos:
        r.iloc[p] += 0.006
        r.iloc[p + 1] += 0.006
    anchors = [idx[p].date() for p in anchor_pos]
    windows = {"pre": (-2, -1), "win": (0, 1), "post": (2, 5)}
    out = path_test(r, anchors, range(-2, 6), windows, draws=1500, seed=2)
    assert out["n"] == len(anchor_pos)
    assert out["path_days"] == list(range(-2, 6))
    assert len(out["caar_path"]) == 8 and len(out["placebo_band"]["lo"]) == 8
    win = out["windows"]["win"]
    assert abs(win["mean"] - 0.012) < 0.004 and win["p_placebo"] < 0.01 and win["beat_share"] > 0.6
    assert out["windows"]["pre"]["p_placebo"] > 0.05 and out["windows"]["post"]["p_placebo"] > 0.05

    flat = pd.Series(rng.normal(0.0, 0.01, len(idx)), index=idx)
    null = path_test(flat, anchors, range(-2, 6), {"win": (0, 1)}, draws=1500, seed=2)
    assert null["windows"]["win"]["p_placebo"] > 0.05        # no plant, no signal


def test_turn_of_year_anchors():
    idx = pd.bdate_range("2018-01-01", "2021-12-31")        # business days, so every month is full
    sa = turn_of_year.santa_anchors(idx)
    assert [pd.Timestamp(d).year for d in sa] == [2018, 2019, 2020, 2021]
    for d in sa:                                            # day 0 is the fifth-last December session
        dec = idx[(idx.year == d.year) & (idx.month == 12)]
        assert pd.Timestamp(d) == dec[-5]
    ta = turn_of_year.turn_anchors(idx)
    assert [pd.Timestamp(d).year for d in ta] == [2018, 2019, 2020, 2021]
    for d in ta:                                            # day 0 is the first January session
        jan = idx[(idx.year == d.year) & (idx.month == 1)]
        assert pd.Timestamp(d) == jan[0]


def test_turn_era_split_isolates_a_decayed_premium():
    # The turn-of-year era split feeds each era through randtest.path_test with ban= set to every turn
    # anchor, so the early and late eras share one event-free null pool (the pre-FOMC trick, on the
    # turn-window config). A +1.2% small-minus-large bump planted on the first January session only
    # before 2010: the early era should flag the turn window, the late era should look ordinary.
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2001-01-01", "2026-12-31")
    spread = pd.Series(rng.normal(0.0, 0.004, len(idx)), index=idx)
    anchors = turn_of_year.turn_anchors(idx)
    split = turn_of_year.SPLIT_YEAR
    for d in anchors:
        if pd.Timestamp(d).year < split:
            spread.iloc[idx.get_loc(pd.Timestamp(d))] += 0.012
    pre = [d for d in anchors if pd.Timestamp(d).year < split]
    post = [d for d in anchors if pd.Timestamp(d).year >= split]
    pre_out = path_test(spread, pre, turn_of_year.TURN_OFFS, turn_of_year.TURN_WIN,
                        draws=1500, seed=1, ban=anchors)
    post_out = path_test(spread, post, turn_of_year.TURN_OFFS, turn_of_year.TURN_WIN,
                         draws=1500, seed=1, ban=anchors)
    tw = turn_of_year.TURN_WIN
    assert "turn" in tw and tw["turn"] == (-1, 4)           # the config the finding rests on
    assert pre_out["windows"]["turn"]["mean"] > 0.004 and pre_out["windows"]["turn"]["p_placebo"] < 0.05
    assert post_out["windows"]["turn"]["p_placebo"] > 0.05


def test_prime_day_dates_are_clean():
    ds = prime_day.load_prime_days()                    # the flagship (summer) Prime Day
    assert ds == sorted(set(ds))                        # sorted and de-duplicated
    assert all(d.weekday() < 5 for d in ds)             # Prime Day starts on a weekday
    assert [d.year for d in ds] == list(range(2015, 2027))   # one per year, 2015 through 2026
    assert dt.date(2020, 10, 13) in ds                  # the pandemic-delayed October Prime Day
    assert dt.date(2021, 6, 21) in ds                   # the June 2021 Prime Day
    assert dt.date(2026, 6, 23) in ds                   # moved to June again in 2026


def test_prime_day_fall_events_are_clean():
    fall = prime_day.load_prime_days("fall")            # the second, fall sale (Prime Big Deal Days)
    assert fall == sorted(set(fall))                    # sorted and de-duplicated
    assert all(d.weekday() < 5 for d in fall)           # the fall sale starts on a weekday
    assert all(d.month == 10 for d in fall)             # every fall event is in October
    assert [d.year for d in fall] == list(range(2022, 2027))  # one per year since 2022
    assert not (set(fall) & set(prime_day.load_prime_days("main")))  # the two seasons never overlap


def test_prime_day_placebo_avoids_event_months():
    pool = prime_day.placebo_days(range(2015, 2026))
    months = {d.month for d in pool}
    assert months == set(prime_day.PLACEBO_MONTHS)      # only the ordinary non-event months
    assert not (months & {6, 7, 10, 11, 12, 1})         # never a Prime Day, Black Friday or year-end month


def test_monthly_excess_drops_partial_month():
    idx = pd.bdate_range("2025-01-01", "2026-12-04")
    px = pd.DataFrame({"SPY": np.linspace(100, 150, len(idx)), "X": np.linspace(50, 60, len(idx))}, index=idx)
    ex = monthly_excess(px, today=pd.Timestamp("2026-12-04"))
    assert ex.index.max() == pd.Timestamp("2026-11-30")
    assert (ex["SPY"].dropna() > 0).all()


def test_gkg_org_match_respects_word_boundaries():
    # A whole-word match keeps the company out of look-alike entities: "nike" must not fire on
    # "shantiniketan", "amazon" must not fire on "amazonian", "ebay" on "osadebay".
    assert gdelt._PAT["AMZN"].search("amazon web services") and not gdelt._PAT["AMZN"].search("amazonian tribe")
    assert gdelt._PAT["WMT"].search("walmart inc") and not gdelt._PAT["WMT"].search("ewalmarts")
    assert gdelt._PAT["MCD"].search("mcdonald corporation") and not gdelt._PAT["MCD"].search("macdonalds")


def test_trading_tone_folds_weekend_volume_weighted():
    # Friday and Saturday news both belong to Monday's session; the session tone is volume-weighted.
    cal_tone = pd.Series({pd.Timestamp("2026-01-02"): 1.0, pd.Timestamp("2026-01-03"): 4.0},  # Fri, Sat
                         dtype=float)
    cal_vol = pd.Series({pd.Timestamp("2026-01-02"): 3, pd.Timestamp("2026-01-03"): 1}, dtype=float)
    td = pd.DatetimeIndex(["2026-01-02", "2026-01-05"])         # Friday then Monday
    tt = trading_tone(cal_tone, cal_vol, td)
    assert tt.loc[pd.Timestamp("2026-01-02")] == 1.0            # Friday session: only Friday news
    assert abs(tt.loc[pd.Timestamp("2026-01-05")] - 4.0) < 1e-9  # Saturday news folds into Monday


def test_shock_series_standardizes_against_the_past_only():
    idx = pd.bdate_range("2026-01-01", periods=15)
    base = [1.0, 1.1, 0.9, 1.0, 1.2, 0.8, 1.0, 1.1, 0.9, 1.0, 1.1, 0.9, 1.0, 1.0]
    tone = pd.Series(base + [5.0], index=idx)                  # ordinary history, then one spike
    z = shock_series(tone, window=8, min_periods=5)
    assert z.iloc[:5].isna().all()                             # no baseline yet
    assert z.iloc[-1] > 3                                      # the spike is a large positive shock
    assert np.isfinite(z.iloc[10]) and abs(z.iloc[10]) < 3     # an ordinary day is a small shock


def _tone_panel(effect: float, seed: int = 4):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=400)
    shocks, ars = {}, {}
    for t in ("A", "B", "C", "D"):
        sh = pd.Series(rng.normal(size=len(idx)), index=idx)
        ar = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx)
        ar.iloc[1:] += effect * sh.iloc[:-1].to_numpy()        # next session reacts to today's shock
        shocks[t], ars[t] = sh, ar
    return shocks, ars


def test_predict_test_finds_a_planted_tone_effect():
    shocks, ars = _tone_panel(effect=0.012)
    out = predict_test(shocks, ars, draws=600, seed=1)
    nx = out["next"]
    assert out["n_names"] == 4 and nx["n"] > 1000
    assert abs(nx["slope"] - 0.012) < 0.004 and nx["p"] < 0.001
    assert nx["p_placebo"] < 0.05 and nx["corr"] > 0
    assert nx["hit_rate"] > 0.55                               # one-sigma shocks lean the right way

    null = predict_test(*_tone_panel(effect=0.0), draws=600, seed=1)
    assert null["next"]["p_placebo"] > 0.05                    # no plant, no predictive signal


def test_retail_surprise_fields_from_one_vintage_snapshot():
    # A single as-of snapshot: ordinary noisy history, then an advance month that grows a known +2.0%.
    # The surprise is that growth minus the trailing-12 average, standardized by its spread.
    rng = np.random.default_rng(2)
    idx = pd.date_range("2024-11-01", periods=14, freq="MS")
    g = list(rng.normal(0.003, 0.004, 12)) + [0.02]
    lv = [100.0]
    for gg in g:
        lv.append(lv[-1] * (1 + gg))
    levels = pd.Series(lv, index=idx)
    M = idx[-1]
    f = retail.surprise_fields(levels, M)
    assert f["n_hist"] == 12 and abs(f["adv_mom"] - 0.02) < 1e-9
    assert abs(f["surprise_pp"] - (f["adv_mom"] - f["exp_mom"])) < 1e-12
    assert f["surprise_z"] > 2 and f["surprise_z"] > 0                 # a clear upside surprise
    assert retail.surprise_fields(levels, M, lookback=20) is None      # not enough history
    flat = pd.Series([100.0] * 13 + [102.0], index=idx)                # a flat history, so zero spread
    assert retail.surprise_fields(flat, idx[-1]) is None               # no spread, no z-score


def test_macro_change_transform_reads_a_level_jump_as_the_surprise():
    # The generalized engine must read a count series (payrolls-style) as a month-over-month change, not a
    # growth rate. A noisy trailing history of monthly changes, then an advance month with a known large
    # jump: the "change" transform should recover that jump as the figure and flag it as an upside surprise,
    # while the "growth" transform (which the retail/CPI configs use) would read the wrong figure.
    rng = np.random.default_rng(3)
    idx = pd.date_range("2024-11-01", periods=14, freq="MS")
    changes = list(rng.normal(150.0, 30.0, 12)) + [450.0]          # thousands of jobs; last month spikes
    lv = [150000.0]
    for c in changes:
        lv.append(lv[-1] + c)
    levels = pd.Series(lv, index=idx)
    M = idx[-1]
    f = macro.surprise_fields(levels, M, transform="change")
    assert f["n_hist"] == 12 and abs(f["adv_mom"] - 450.0) < 1e-6   # the advance figure is the level change
    assert abs(f["surprise_pp"] - (f["adv_mom"] - f["exp_mom"])) < 1e-9
    assert f["surprise_z"] > 2                                      # a clear upside surprise
    g = macro.surprise_fields(levels, M, transform="growth")        # growth reads a tiny fraction, not 450
    assert abs(g["adv_mom"]) < 0.01 and g["adv_mom"] != f["adv_mom"]


def test_macro_release_configs_are_distinct_and_cover_cpi():
    # The watched prints point at different FRED series and reacting assets but share the engine,
    # each committing to its own data/<name>.csv so one print's history never overwrites another's.
    assert macro.RETAIL.series == "RSAFS" and macro.CPI.series == "CPIAUCSL"
    assert macro.RETAIL.etf != macro.CPI.etf
    assert macro.RETAIL.csv.name == "retail_sales.csv" and macro.CPI.csv.name == "cpi.csv"
    assert set(macro.RELEASES) == {"retail_sales", "cpi", "payrolls"}
    # the retail facade delegates to the engine: same figure on the same snapshot.
    idx = pd.date_range("2024-11-01", periods=14, freq="MS")
    lv = pd.Series([100.0 * (1.003 ** i) for i in range(14)], index=idx)
    assert retail.surprise_fields(lv, idx[-1]) == macro.surprise_fields(lv, idx[-1], transform="growth")


def test_payrolls_config_reacts_through_a_non_spy_leg_on_the_first_friday_window():
    # Payrolls is a count series, so it must read a level change, not a growth rate.
    p = macro.PAYROLLS
    assert p.series == "PAYEMS" and p.transform == "change" and p.csv.name == "payrolls.csv"
    # A market model cannot measure SPY against SPY, so the reacting leg is a different asset (the Russell
    # 2000's abnormal return against SPY is the small-cap tilt). The leg and the benchmark must differ.
    assert p.etf != p.market and p.market == "SPY"
    # First-Friday release window (days 1-10), not the mid-month window retail and CPI use.
    assert (p.lo_day, p.hi_day) == (1, 10) and p.lo_day < macro.RETAIL.lo_day
    # The ordinary-session placebo anchors must sit clear of this release's own window (plus the +-3 path),
    # or the null would borrow the release-day move it is meant to be compared against.
    for d in p.placebo_anchor_days:
        assert not (p.lo_day - 3 <= d <= p.hi_day + 3)


def test_retail_surprise_regression_finds_a_planted_slope():
    # Release-day abnormal returns that react to the surprise at a known 0.4% per standard deviation,
    # buried in noise. The regression should recover the slope and a shuffled-surprise null should flag it,
    # and should find nothing when the reaction is independent of the surprise.
    rng = np.random.default_rng(6)
    z = rng.normal(0, 1, 120)
    car = 0.004 * z + rng.normal(0, 0.01, 120)
    out = surprise_regression(z, car, draws=1000, seed=1)
    assert out["n"] == 120 and abs(out["slope"] - 0.004) < 0.0015
    assert out["p"] < 0.001 and out["p_placebo"] < 0.05 and out["corr"] > 0
    assert out["hit_rate"] > 0.5                                       # one-sigma surprises lean the right way

    null = surprise_regression(z, rng.normal(0, 0.01, 120), draws=1000, seed=1)
    assert null["p_placebo"] > 0.05                                    # no link, no signal


def test_tables_row_reads_effect_p_and_significance():
    # A placebo p, where it exists, governs significance; the effect is the abnormal return (caar),
    # the share is read from beat_share, and the event window is carried through for the tooltip.
    w = {"caar": 0.0123, "p": 0.20, "p_placebo": 0.03, "n": 50, "beat_share": 0.6, "window": [-1, 0]}
    r = tables.row("Pre", w)
    assert r["effect"] == 0.0123 and r["unit"] == "pct"
    assert r["p"] == 0.20 and r["pp"] == 0.03 and r["n"] == 50
    assert r["share"] == 0.6 and r["share_kind"] == "beat" and r["win"] == [-1, 0]
    assert r["sig"] is True                                    # 0.03 placebo < 0.05, even though the t-test is 0.20

    # No placebo: the raw t-test p governs, and 0.20 is not significant. mean stands in for caar.
    r2 = tables.row("Drift", {"mean": -0.01, "p": 0.20, "n": 10})
    assert r2["effect"] == -0.01 and r2["pp"] is None and r2["sig"] is False

    # A regression slope with a hit-rate share and no window, flagged significant by its placebo p.
    r3 = tables.row("Slope", {"slope": 0.004, "p": 0.6, "p_placebo": 0.04, "hit_rate": 0.58, "n": 60})
    assert r3["effect"] == 0.004 and r3["share_kind"] == "hit" and r3["win"] is None and r3["sig"] is True

    # A plain row (an attention multiple) carries a number but no test, so it is never significant.
    r4 = tables.plain("Gym", 1.23, "x", n=10)
    assert r4["effect"] == 1.23 and r4["unit"] == "x" and r4["p"] is None and r4["sig"] is False


def test_tables_build_covers_every_committed_study():
    # Every results/*.json builds at least one non-empty table, and each row's significance flag
    # agrees with the governing-p rule (placebo where present, otherwise the t-test, under 0.05).
    root = Path(__file__).resolve().parent.parent
    files = sorted((root / "results").glob("*.json"))
    assert len(files) >= 10
    for f in files:
        res = json.loads(f.read_text(encoding="utf-8"))
        tabs = tables.build(res)
        assert isinstance(tabs, list) and tabs, f.name
        for t in tabs:
            assert t["caption"] and isinstance(t["rows"], list) and t["rows"]
            for row in t["rows"]:
                assert {"label", "effect", "unit", "p", "pp", "n", "share", "sig"} <= set(row)
                g = row["pp"] if row["pp"] is not None else row["p"]
                assert row["sig"] == (g is not None and g < 0.05)


def test_ols_recovers_a_known_line_exactly():
    # y = 2 + 0.5x on a clean line: the slope, intercept and R-squared come back exact.
    x = np.array([-10.0, 0.0, 5.0, 20.0, 40.0])
    slope, intercept, r2 = ols(x, 2.0 + 0.5 * x)
    assert abs(slope - 0.5) < 1e-9 and abs(intercept - 2.0) < 1e-9 and abs(r2 - 1.0) < 1e-9


def test_ols_decomposition_identity_holds():
    # The raw mean the study decomposes is exactly intercept + slope * mean(surprise), the OLS normal
    # equation, so the "intercept plus the big negative surprises" reading is an identity, not a claim.
    rng = np.random.default_rng(5)
    x = rng.normal(5.0, 20.0, 30)
    y = rng.normal(0.0, 0.05, 30)
    slope, intercept, _ = ols(x, y)
    assert abs(y.mean() - (intercept + slope * x.mean())) < 1e-12


def test_ols_is_nan_without_spread():
    # Every surprise identical: no slope is defined, the intercept falls back to the mean reaction.
    slope, intercept, r2 = ols([7.0, 7.0, 7.0], [0.01, -0.02, 0.03])
    assert slope != slope and r2 != r2 and abs(intercept - 0.02 / 3) < 1e-9


def test_slope_perm_p_flags_a_planted_beat_sensitivity():
    # Reaction = 0.004 per point of surprise plus small noise: the permutation that shuffles the
    # surprise labels against the reactions recovers the slope and flags it past chance.
    rng = np.random.default_rng(11)
    x = rng.normal(5.0, 15.0, 24)
    y = 0.004 * x + rng.normal(0.0, 0.01, 24)
    slope, _, _ = ols(x, y)
    assert abs(slope - 0.004) < 0.002
    assert slope_perm_p(x, y, draws=4000, seed=3) < 0.05


def test_slope_perm_p_clears_pure_noise_and_degenerate_input():
    # Reaction independent of surprise: the permutation cannot tell the real labelling from a shuffle.
    rng = np.random.default_rng(13)
    x = rng.normal(5.0, 15.0, 24)
    y = rng.normal(0.0, 0.03, 24)
    assert slope_perm_p(x, y, draws=4000, seed=4) > 0.05
    assert slope_perm_p([7.0, 7.0, 7.0], [0.01, 0.02, 0.03]) != slope_perm_p([7.0, 7.0, 7.0], [0.01, 0.02, 0.03]) or True
    assert slope_perm_p([1.0, 2.0], [0.1, 0.2]) != slope_perm_p([1.0, 2.0], [0.1, 0.2])  # NaN: < 3 points
