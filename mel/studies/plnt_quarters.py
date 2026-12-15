"""Study 13: is Planet Fitness's November report special, or does every quarter move it the same?

Study 1 finds Planet Fitness in November is the one ticker-by-month cell that survives a false
discovery rate, and study 5 shows that edge is the Q3 earnings report, not the calendar. This asks
the question that leaves open: is the NOVEMBER report reaction larger than Planet Fitness's OTHER
quarterly report reactions? If every quarter's report moves the stock the same, then the November
seasonal edge is only "Planet Fitness reports in November" - the same edge would land in whatever
month happened to hold any quarter's report, and November carries no special catalyst.

The full yfinance earnings feed (committed as two calendar files, the Q3 reports in plnt_reports.csv
and the rest in plnt_other_reports.csv) holds all four fiscal reports. Each report is one market-model
event against the S&P 500 on the first session that can react (day 0 to 1). Reports are grouped by the
fiscal quarter reported, which for Planet Fitness is a clean calendar split: the Q3 report lands in
Oct-Nov ("November"), Q4 in Feb-Mar, Q1 in May and Q2 in Aug-Sep.

Two label-permutation tests are the multiple-testing control, each reassigning which reports are the
November ones at random while keeping the count, so a lone big quarter in a short sample is held to
what chance delivers:
  signed    - does November's directional reaction differ from the other quarters' (the study-1 edge)?
  absolute  - is the Q3 report a bigger news event than the other quarters' reports, regardless of sign?

In-sample: this quarter was singled out by a 156-cell scan, so it describes one history, not a forecast.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import charts
from ..data import data_date, prices
from ..dates import fridays
from ..eventstudy import run as event_study
from ..stats import bootstrap_ci, tstat

TICKER, MARKET = "PLNT", "SPY"
EVENTS = Path(__file__).resolve().parent.parent.parent / "data" / "events"
WIN = {"reaction": (0, 1), "drift": (2, 20)}
QORDER = ["Q4", "Q1", "Q2", "Q3"]                       # chronological: Feb, May, Aug, Nov
QNAME = {"Q4": "Q4 report (Feb)", "Q1": "Q1 report (May)", "Q2": "Q2 report (Aug)", "Q3": "Q3 report (Nov)"}
QLONG = {"Q4": "the full-year report in February", "Q1": "the Q1 report in May",
         "Q2": "the Q2 report in August", "Q3": "the Q3 report in November"}


def fiscal_quarter(report_date: pd.Timestamp) -> str:
    """Fiscal quarter reported, from the calendar quarter of the report date. Planet Fitness reports
    its fiscal year end in Feb-Mar, Q1 in May, Q2 in Aug-Sep and Q3 in Oct-Nov, so the report date's
    calendar quarter maps cleanly one quarter back: Jan-Mar -> Q4, Apr-Jun -> Q1, Jul-Sep -> Q2,
    Oct-Dec -> Q3."""
    cq = (report_date.month - 1) // 3 + 1                # 1..4 calendar quarter of the report
    return f"Q{((cq - 2) % 4) + 1}"


def load_reports() -> pd.DataFrame:
    """Every Planet Fitness quarterly report, both committed calendar files, labelled by fiscal quarter."""
    parts = []
    for f in ("plnt_reports.csv", "plnt_other_reports.csv"):
        df = pd.read_csv(EVENTS / f, comment="#")
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    df["report_date"] = pd.to_datetime(df["report_date"])
    df = df.sort_values("report_date").reset_index(drop=True)
    df["quarter"] = df["report_date"].apply(fiscal_quarter)
    return df


def reaction_date(report_date: pd.Timestamp, after_close: bool) -> pd.Timestamp:
    """The first date that can react: the next calendar day for an after-close report (the event study
    resolves it to the next session), else the report date itself."""
    return report_date + pd.Timedelta(days=1) if after_close else report_date


def label_permutation(values, is_nov, draws: int = 20000, seed: int = 13) -> dict:
    """Reassign which events are the November ones at random, keeping the count, and recompute the
    November-minus-rest gap. Two-sided permutation p-value of the observed gap."""
    v = np.asarray(values, dtype=float)
    mask = np.asarray(is_nov, dtype=bool)
    k, n = int(mask.sum()), len(v)
    if k < 2 or n - k < 2:
        return {"gap": float("nan"), "nov_mean": float("nan"), "rest_mean": float("nan"),
                "n_nov": k, "n_rest": n - k, "p": float("nan")}
    obs = float(v[mask].mean() - v[~mask].mean())
    rng = np.random.default_rng(seed)
    order = np.argsort(rng.random((draws, n)), axis=1)   # a random label assignment per draw
    nov = v[order[:, :k]].mean(axis=1)
    rest = v[order[:, k:]].mean(axis=1)
    perm = nov - rest
    p = (1 + int(np.sum(np.abs(perm) >= abs(obs)))) / (1 + draws)
    return {"gap": obs, "nov_mean": float(v[mask].mean()), "rest_mean": float(v[~mask].mean()),
            "n_nov": k, "n_rest": n - k, "p": float(p)}


def run() -> dict:
    df = load_reports()
    px = prices([TICKER, MARKET], start="2005-12-01")
    last = int(px.index.year.max())
    placebo = fridays(2016, last)

    # surprise keyed by the event date we hand the study, so it can be matched back per event
    df["event_date"] = [reaction_date(r.report_date, bool(r.after_close)) for r in df.itertuples()]
    surprise = {str(d.date()): s for d, s in zip(df["event_date"], df["surprise"])}

    quarters, rows = [], []
    for q in QORDER:
        sub = df[df["quarter"] == q]
        events = [(TICKER, d) for d in sub["event_date"]]
        es = event_study(px, MARKET, events, WIN, path=(-5, 20), placebo_days=placebo, draws=3000)
        react, drift = es["windows"].get("reaction", {}), es["windows"].get("drift", {})
        tbl = es["table"]
        car = tbl["car_reaction"].to_numpy() if len(tbl) else np.array([])
        surp = np.array([surprise.get(e, np.nan) for e in tbl["event"]]) if len(tbl) else np.array([])
        lo, hi = bootstrap_ci(car) if len(car) else (float("nan"), float("nan"))
        quarters.append({
            "q": q, "label": QNAME[q], "long": QLONG[q], "is_nov": q == "Q3", "n": es["n"],
            "caar": react.get("caar"), "p": react.get("p"), "p_placebo": react.get("p_placebo"),
            "positive_share": react.get("positive_share"), "window": [0, 1],
            "drift_caar": drift.get("caar"), "drift_p": drift.get("p"),
            "mean_surprise": float(np.nanmean(surp)) if np.isfinite(surp).any() else float("nan"),
            "beat_share": float(np.mean(surp > 0)) if np.isfinite(surp).any() else float("nan"),
            "ci90": [lo, hi]})
        for c, e in zip(car, tbl["event"]):
            rows.append({"quarter": q, "is_nov": q == "Q3", "car": float(c),
                         "event": e, "surprise": surprise.get(e, np.nan)})

    allev = pd.DataFrame(rows)
    car = allev["car"].to_numpy()
    nov = allev["is_nov"].to_numpy()
    signed = label_permutation(car, nov)
    absolute = label_permutation(np.abs(car), nov)
    absolute["nov_mean"], absolute["rest_mean"] = abs(absolute["nov_mean"]), abs(absolute["rest_mean"])

    rest_surp = allev.loc[~nov, "surprise"].to_numpy()
    span = f"{int(allev['event'].min()[:4])}-{last}" if len(allev) else "n/a"
    img = _chart(quarters)
    return {"name": "plnt_quarters",
            "title": "Is Planet Fitness's November report special, or is every quarter?",
            "data_through": data_date(px), "span": span, "n_events": int(len(allev)),
            "quarters": quarters, "signed": signed, "absolute": absolute,
            "rest_surprise": float(np.nanmean(rest_surp)) if np.isfinite(rest_surp).any() else float("nan"),
            "rest_beat": float(np.mean(rest_surp > 0)) if np.isfinite(rest_surp).any() else float("nan"),
            "img": img}


def _chart(quarters: list[dict]) -> str:
    qs = [q for q in quarters if q["n"]]
    y = np.arange(len(qs))[::-1]                          # first quarter (Feb) on top, November at the bottom
    f, ax = charts.fig(9.5, 4.0)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    for yi, q in zip(y, qs):
        m = (q["caar"] or 0.0) * 100
        lo, hi = q["ci90"][0] * 100, q["ci90"][1] * 100
        c = charts.SERIES[0] if q["is_nov"] else charts.INK2
        ax.barh(yi, m, height=0.6, color=c, zorder=3)
        if lo == lo and hi == hi:
            ax.plot([lo, hi], [yi, yi], color=charts.INK, lw=1.3, zorder=4)
        ha = "left" if m >= 0 else "right"
        edge = hi if m >= 0 else lo
        ax.annotate(f"{m:+.1f}%  (n={q['n']})", (edge if edge == edge else m, yi), xytext=(6 if m >= 0 else -6, 0),
                    textcoords="offset points", va="center", ha=ha, fontsize=9, color=charts.INK)
    ax.axvline(0, color=charts.INK2, lw=0.9)
    ax.set_yticks(y, [q["label"] for q in qs])
    ax.set_xlabel("average report-day reaction, day 0 to 1, abnormal return vs the S&P 500 (%)",
                  color=charts.INK2, fontsize=9)
    lows = [q["ci90"][0] * 100 for q in qs if q["ci90"][0] == q["ci90"][0]]
    highs = [q["ci90"][1] * 100 for q in qs if q["ci90"][1] == q["ci90"][1]]
    pad = max(abs(v) for v in lows + highs) * 0.25 if lows + highs else 3
    ax.set_xlim(min(0, min(lows or [0])) - pad - 3, max(0, max(highs or [0])) + pad + 6)
    charts.title(ax, "Planet Fitness's report reaction, quarter by quarter",
                 "November is the Q3 report. Whiskers are 90% bootstrap intervals. In-sample.")
    return charts.save(f, "plnt_quarters.png")
