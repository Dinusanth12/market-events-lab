import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mel import dates, eventstudy, stats  # noqa: E402
from mel.data import settled  # noqa: E402
from mel.studies.plnt_november import decompose  # noqa: E402
from mel.studies.seasonality import monthly_excess  # noqa: E402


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


def test_monthly_excess_drops_partial_month():
    idx = pd.bdate_range("2025-01-01", "2026-12-04")
    px = pd.DataFrame({"SPY": np.linspace(100, 150, len(idx)), "X": np.linspace(50, 60, len(idx))}, index=idx)
    ex = monthly_excess(px, today=pd.Timestamp("2026-12-04"))
    assert ex.index.max() == pd.Timestamp("2026-11-30")
    assert (ex["SPY"].dropna() > 0).all()
