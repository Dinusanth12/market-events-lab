"""Does the pre-FOMC bond rally predict the decision, or is it just a hedge into the event?

Study 6 (the pre-FOMC drift) shows long Treasuries (TLT) drift up into scheduled Fed announcements.
A rally into the meeting has two very different readings:

  prediction - the bond market leans the way the decision lands, rallying harder before cuts than
               before hikes, so the run-up carries information about the outcome; or
  hedge      - duration gets bid up into the uncertainty of any decision, the same whether the Fed
               cuts, holds or hikes, so the run-up is a risk-off reflex with no directional content.

To tell them apart, each scheduled decision is tagged a cut, a hold or a hike from the change in the
Federal Reserve's own target rate across the announcement (FRED series DFEDTAR through 2008, the target
range's upper limit DFEDTARU after, spliced; policy rates are never revised, so the latest vintage is
the decision as it happened). The classification is cached to data/fomc_decisions.csv so results are
reproducible and auditable offline, and extend themselves as new meetings are decided.

The pre-decision move is TLT's cumulative log return over the five sessions BEFORE the announcement
(day -5 to -1), which excludes day 0: a daily close cannot split the hours before the 2pm release from
the reaction after it, and the reaction moves bonds toward the decision by construction, so only the
pre-announcement window is a clean read on what the market leaned before it knew. The headline is the
cut-minus-hike gap in that run-up, with a label-permutation null that reshuffles which decisions were
cuts and which were hikes (as study 13 tests Planet Fitness's November gap), so a lone divergence in a
short sample is held to what chance delivers. The announcement-day reaction by group is reported too,
as a validity check that the cut/hold/hike labels line up with how bonds actually moved on the news.

In sample and descriptive: the decision label is the realized outcome, so this measures how far the
pre-announcement move anticipated it in this history, not a tradeable signal.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from .. import charts
from ..data import data_date, fred_series, prices
from ..dates import first_on_or_after
from ..stats import bootstrap_ci, tstat
from . import fomc
from .plnt_quarters import label_permutation

DECISIONS_CSV = Path(__file__).resolve().parent.parent.parent / "data" / "fomc_decisions.csv"
TLT_START = "2006-01-01"                 # match study 6: do not deepen the shared TLT cache
# The pre-decision move is the session before the announcement, the clean uncontaminated bar where
# study 6 documents the TLT rally (day 0 bundles the pre-2pm hours with the reaction). That is a
# window fixed in advance by the earlier study, not chosen from this data, so testing "does the
# documented rally lean toward the decision" on exactly that bar avoids fishing across windows.
PRE = (-1, -1)
PATH = list(range(-5, 1))                # event-time path offsets for the chart: day -5 through day 0
GROUPS = ["cut", "hold", "hike"]
EASE = {"cut": 1, "hold": 0, "hike": -1}  # +1 = more dovish; a rally that leans dovish is positive here
GNAME = {"cut": "cuts", "hold": "holds", "hike": "hikes"}
GCOLOR = {"cut": charts.SERIES[2], "hold": charts.INK2, "hike": charts.SERIES[1]}


def target_rate() -> pd.Series:
    """The Fed's policy target as a daily step series: the single target (DFEDTAR) through its 2008
    discontinuation, the target range's upper limit (DFEDTARU) after. The two never overlap, so a
    straight splice gives one series whose change across any meeting is that meeting's decision."""
    lo = fred_series("DFEDTAR")
    hi = fred_series("DFEDTARU")
    s = pd.concat([lo, hi]).sort_index()
    return s[~s.index.duplicated(keep="last")]


def classify_decisions(target: pd.Series, meetings: list[dt.date],
                       before_days: int = 1, after_days: int = 7) -> dict:
    """Tag each meeting a cut, hold or hike from the target-rate step across the announcement.

    The rate just before the meeting (as-of `before_days` before) is compared with the rate once the
    decision has taken effect (as-of `after_days` after). Scheduled meetings are six to eight weeks
    apart, so the forward look only ever captures this meeting's own move."""
    if not len(target):
        return {}
    last = target.index.max()                    # the post-decision rate must be genuinely observed,
    out = {}                                     # so a meeting whose after-window runs past the data
    for d in meetings:                           # (a future meeting, or one past a stale snapshot) is
        ts = pd.Timestamp(d)                     # left unclassified rather than read as a phantom hold.
        if ts + pd.Timedelta(days=after_days) > last:
            continue
        before = target.asof(ts - pd.Timedelta(days=before_days))
        after = target.asof(ts + pd.Timedelta(days=after_days))
        if pd.isna(before) or pd.isna(after):
            continue
        change = round(float(after) - float(before), 4)
        out[d] = {"old": float(before), "new": float(after), "change": change,
                  "decision": "hike" if change > 1e-9 else "cut" if change < -1e-9 else "hold"}
    return out


def _load_cached() -> dict:
    """The committed decisions snapshot, read when FRED is unreachable."""
    if not DECISIONS_CSV.exists():
        return {}
    df = pd.read_csv(DECISIONS_CSV)
    out = {}
    for row in df.itertuples():
        d = pd.to_datetime(row.announcement_date).date()
        out[d] = {"old": float(row.old_target), "new": float(row.new_target),
                  "change": round(float(row.new_target) - float(row.old_target), 4),
                  "decision": str(row.decision)}
    return out


def _save_cached(decisions: dict) -> None:
    rows = [{"announcement_date": d.isoformat(), "old_target": v["old"], "new_target": v["new"],
             "decision": v["decision"]} for d, v in sorted(decisions.items())]
    df = pd.DataFrame(rows, columns=["announcement_date", "old_target", "new_target", "decision"])
    df.to_csv(DECISIONS_CSV, index=False)


def decisions_for(meetings: list[dt.date]) -> dict:
    """Classified decisions, refreshed from FRED when reachable and otherwise from the committed
    snapshot. A successful FRED read rewrites the snapshot, so it extends over daily refreshes."""
    live = classify_decisions(target_rate(), meetings)
    if live:
        cached = _load_cached()
        cached.update(live)                          # keep any older rows FRED no longer spans
        _save_cached(cached)
        return cached
    return _load_cached()


def _returns() -> tuple[pd.Series, str]:
    px = prices(["TLT"], start=TLT_START)
    s = px["TLT"].dropna() if "TLT" in px.columns else pd.Series(dtype=float)
    return np.log(s).diff().dropna(), data_date(px)


def event_rows(ret: pd.Series, decisions: dict) -> list[dict]:
    """One row per meeting whose full day -5..0 window has TLT data: its decision and the window sums."""
    r = ret.to_numpy()
    idx = ret.index
    rows = []
    for d, info in sorted(decisions.items()):
        p = first_on_or_after(idx, d)
        if p is None or p + PATH[0] < 0 or p + PATH[-1] >= len(r):
            continue
        seg = r[p + np.array(PATH)]
        if np.isnan(seg).any():
            continue
        po = np.array(PATH)
        rows.append({"date": d, "decision": info["decision"], "ease": EASE[info["decision"]],
                     "pre": float(seg[(po >= PRE[0]) & (po <= PRE[1])].sum()),
                     "path": np.cumsum(seg).tolist()})
    return rows


def _leg(vals: np.ndarray, window: list) -> dict:
    """Mean, t-test against zero, positive share and a bootstrap band for one group's window returns."""
    vals = np.asarray(vals, dtype=float)
    t, p = tstat(vals)
    lo, hi = bootstrap_ci(vals) if len(vals) >= 3 else (float("nan"), float("nan"))
    return {"mean": float(vals.mean()) if len(vals) else float("nan"), "t": t, "p": p,
            "n": int(len(vals)), "beat_share": float((vals > 0).mean()) if len(vals) else float("nan"),
            "ci90": [lo, hi], "window": window}


def _perm_corr(x: np.ndarray, ease: np.ndarray, draws: int = 20000, seed: int = 6) -> dict:
    """Correlation of the pre-decision move with how dovish the decision was, and a permutation p that
    reshuffles the decision labels. A positive, reliable correlation is the run-up leaning the right way."""
    x, ease = np.asarray(x, dtype=float), np.asarray(ease, dtype=float)
    if len(x) < 5 or x.std() == 0 or ease.std() == 0:
        return {"rho": float("nan"), "p": float("nan"), "n": int(len(x))}
    obs = float(np.corrcoef(x, ease)[0, 1])
    rng = np.random.default_rng(seed)
    perm = np.array([np.corrcoef(x, rng.permutation(ease))[0, 1] for _ in range(draws)])
    p = (1 + int(np.sum(np.abs(perm) >= abs(obs)))) / (1 + draws)
    return {"rho": obs, "p": float(p), "n": int(len(x))}


def run() -> dict:
    meetings = fomc.load_fomc_dates()
    decisions = decisions_for(meetings)
    ret, through = _returns()
    rows = event_rows(ret, decisions)

    by = {g: np.array([row["pre"] for row in rows if row["decision"] == g]) for g in GROUPS}
    groups = {g: _leg(by[g], list(PRE)) for g in GROUPS}

    pre_all = np.array([row["pre"] for row in rows])
    pooled = _leg(pre_all, list(PRE))

    # Headline: do bonds rally more into cuts than into hikes? Label-permutation on the cut/hike split.
    ch = [row for row in rows if row["decision"] in ("cut", "hike")]
    ch_vals = np.array([row["pre"] for row in ch])
    is_cut = np.array([row["decision"] == "cut" for row in ch])
    perm = label_permutation(ch_vals, is_cut, draws=20000, seed=6)
    gap = {"diff": perm["gap"], "cut_mean": perm["nov_mean"], "hike_mean": perm["rest_mean"],
           "n_cut": perm["n_nov"], "n_hike": perm["n_rest"], "p": perm["p"]}

    corr = _perm_corr(pre_all, np.array([row["ease"] for row in rows]))

    counts = {g: int(len(by[g])) for g in GROUPS}
    years = sorted({row["date"].year for row in rows})
    span = f"{years[0]}-{years[-1]}" if years else "n/a"
    path = {"days": PATH, **{g: (np.mean([row["path"] for row in rows if row["decision"] == g], axis=0).tolist()
                                 if counts[g] else []) for g in GROUPS}}

    out = {"name": "fomc_predict", "title": "Does the pre-FOMC bond rally predict the decision?",
           "data_through": through, "span": span, "n_events": len(rows), "counts": counts,
           "pre_window": list(PRE), "groups": groups,
           "pooled": pooled, "gap": gap, "corr": corr, "path": path}
    out["img_path"] = _path_chart(out)
    out["img_bars"] = _bar_chart(out)
    return out


def _path_chart(r: dict) -> str:
    f, ax = charts.fig()
    days = r["path"]["days"]
    for g in GROUPS:
        y = r["path"][g]
        if y:
            ax.plot(days, [v * 100 for v in y], color=GCOLOR[g], lw=2, marker="o", ms=4,
                    label=f"{GNAME[g]} ({r['counts'][g]})")
    ax.axvline(-0.5, color=charts.INK2, lw=0.8, ls=(0, (3, 3)))
    ax.axhline(0, color=charts.GRID, lw=1)
    ax.set_xticks(days)
    ax.set_xlabel("trading days from the announcement (day 0)", color=charts.INK2, fontsize=9)
    ax.set_ylabel("cumulative TLT return from 5 sessions before (%)", color=charts.INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=charts.INK2, title="FOMC decision",
              title_fontsize=8.5)
    charts.title(ax, "Long Treasuries into Fed decisions, by what the Fed did",
                 "Left of the dashed line is before the announcement (the prediction); day 0 is the reaction.")
    return charts.save(f, "fomc_predict_path.png")


def _bar_chart(r: dict) -> str:
    f, ax = charts.fig(9.5, 4.0)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    gs = [g for g in GROUPS if r["counts"][g]]
    y = np.arange(len(gs))[::-1]
    for yi, g in zip(y, gs):
        leg = r["groups"][g]
        m = leg["mean"] * 100
        lo, hi = leg["ci90"][0] * 100, leg["ci90"][1] * 100
        ax.barh(yi, m, height=0.6, color=GCOLOR[g], zorder=3)
        if lo == lo and hi == hi:
            ax.plot([lo, hi], [yi, yi], color=charts.INK, lw=1.3, zorder=4)
        ha = "left" if m >= 0 else "right"
        edge = (hi if m >= 0 else lo)
        ax.annotate(f"{m:+.2f}%  (n={leg['n']})", (edge if edge == edge else m, yi),
                    xytext=(6 if m >= 0 else -6, 0), textcoords="offset points",
                    va="center", ha=ha, fontsize=9, color=charts.INK)
    ax.axvline(0, color=charts.INK2, lw=0.9)
    ax.set_yticks(y, [GNAME[g].capitalize() for g in gs])
    ax.set_xlabel("TLT the session before the announcement, day -1, log return (%)",
                  color=charts.INK2, fontsize=9)
    lows = [r["groups"][g]["ci90"][0] * 100 for g in gs if r["groups"][g]["ci90"][0] == r["groups"][g]["ci90"][0]]
    highs = [r["groups"][g]["ci90"][1] * 100 for g in gs if r["groups"][g]["ci90"][1] == r["groups"][g]["ci90"][1]]
    pad = max(abs(v) for v in lows + highs) * 0.3 if lows + highs else 1
    ax.set_xlim(min(0, min(lows or [0])) - pad - 0.6, max(0, max(highs or [0])) + pad + 0.9)
    charts.title(ax, "The session-before bond move, by what the Fed went on to do",
                 "Whiskers are 90% bootstrap intervals. The headline test is the cut-minus-hike gap. In sample.")
    return charts.save(f, "fomc_predict_bars.png")
