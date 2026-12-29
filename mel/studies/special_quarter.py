"""Study: does any consumer name have a "special quarter" like Planet Fitness's November?

Study 13 (plnt_quarters) finds Planet Fitness's Q3 report, which lands in November, moves the stock
far harder than its other three quarterly reports - a bigger news event, not just a report that
happens to fall in November. This asks whether a dominant-reacting quarter is special to Planet
Fitness or something most consumer stocks show by luck: it runs the same quarter-by-quarter split
across the universe (Amazon, Walmart, Target, Costco, Nike, Lululemon) and counts how many names have
one quarter that clears a label-permutation null, against how many a false discovery rate expects.

Each name's quarterly reports (yfinance earnings dates, cached, never committed) are grouped by the
calendar quarter of the first session that can react. Each report is one market-model abnormal return
over the day-0-to-1 reaction window vs the S&P 500. A name's "special quarter" statistic is the
largest gap, over the quarters it reports in, between one quarter's mean absolute reaction and the
other quarters' - how far the biggest-reacting quarter out-moves the name's typical report. A label
permutation that reshuffles which reports fall in which quarter (keeping each quarter's count) builds
the null for that max-over-quarters gap, so choosing the biggest of (up to) four quarters is paid for
inside each name's own one-sided p-value.

The six comparison names' per-name p-values then go through a 10% Benjamini-Hochberg false discovery
rate; the count that survives is read against the ~0.3 (0.05 x 6) a pure-noise universe expects, and
Planet Fitness is reported alongside as the reference the question is built on.

In-sample: Planet Fitness's November was singled out by a 156-cell scan, so its row describes one
history, not a forecast; the six comparison names are a pre-specified universe.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import charts
from ..data import data_date, prices
from ..eventstudy import run as event_study
from ..stats import bh
from .earnings import earnings_dates, reaction_day

MARKET = "SPY"
WIN = {"reaction": (0, 1)}
# The six-name comparison universe the roadmap specifies; Planet Fitness is the reference the
# question is built on and is reported but kept out of the count/FDR over the comparison names.
PEERS = {"AMZN": "Amazon", "WMT": "Walmart", "TGT": "Target", "COST": "Costco",
         "NKE": "Nike", "LULU": "Lululemon"}
REFERENCE = {"PLNT": "Planet Fitness"}
NAMES = {**PEERS, **REFERENCE}
QLABEL = {1: "Jan-Mar", 2: "Apr-Jun", 3: "Jul-Sep", 4: "Oct-Dec"}


def calendar_quarter(event_date: str) -> int:
    """Calendar quarter (1..4) of the first session that can react."""
    return (pd.Timestamp(event_date).month - 1) // 3 + 1


def special_quarter_test(cars, quarters, draws: int = 20000, seed: int = 29) -> dict:
    """Largest gap, over the quarters present, between one quarter's mean absolute reaction and the
    other quarters', with a label permutation over which reports fall in which quarter as the null.

    The permutation keeps each quarter's count and reshuffles which reports carry which quarter label,
    so choosing the biggest-reacting of up to four quarters is charged for inside the p-value. One
    sided: a special quarter shows a gap larger than reshuffled labels deliver. Returns the winning
    quarter, its gap, and the p-value, or NaNs when the sample is too thin to split (fewer than six
    reports, or fewer than two quarters with at least two reports each)."""
    a = np.abs(np.asarray(cars, dtype=float))
    q = np.asarray(quarters)
    n = len(a)
    present = sorted({int(x) for x in q.tolist()})
    sizes = {x: int((q == x).sum()) for x in present}
    nan = {"gap": float("nan"), "quarter": None, "quarter_mean": float("nan"),
           "rest_mean": float("nan"), "n": n, "n_quarter": 0, "p": float("nan")}
    if n < 6 or sum(1 for x in present if sizes[x] >= 2) < 2:
        return nan
    usable = [x for x in present if 0 < sizes[x] < n]

    def max_gap(labels) -> tuple[float, int]:
        best, arg = -np.inf, present[0]
        for x in usable:
            mask = labels == x
            gap = a[mask].mean() - a[~mask].mean()
            if gap > best:
                best, arg = gap, x
        return float(best), arg

    obs_gap, obs_q = max_gap(q)
    rng = np.random.default_rng(seed)
    perm = q[np.argsort(rng.random((draws, n)), axis=1)]      # each row relabels, same counts
    gaps = []
    for x in usable:
        k = sizes[x]
        mask = perm == x                                      # draws x n
        gaps.append((a * mask).sum(axis=1) / k - (a * ~mask).sum(axis=1) / (n - k))
    null = np.vstack(gaps).max(axis=0)
    p = (1 + int(np.sum(null >= obs_gap))) / (1 + draws)
    m = q == obs_q
    return {"gap": obs_gap, "quarter": obs_q, "quarter_mean": float(a[m].mean()),
            "rest_mean": float(a[~m].mean()), "n": n, "n_quarter": int(m.sum()), "p": float(p)}


def _name_result(tk: str, label: str, px: pd.DataFrame) -> dict:
    events, min_year = [], None
    for _, r in earnings_dates(tk).iterrows():
        day = reaction_day(r["when"])
        if px.index.min() <= day <= px.index.max():
            events.append((tk, day))
    out = {"ticker": tk, "label": label, "is_reference": tk in REFERENCE,
           "n": 0, "quarters": [], "span": None}
    if events:
        tbl = event_study(px, MARKET, events, WIN, path=(0, 1))["table"]
        if len(tbl):
            car = tbl["car_reaction"].to_numpy()
            qs = np.array([calendar_quarter(e) for e in tbl["event"]])
            out["n"] = int(len(car))
            out["span"] = f"{tbl['event'].min()[:4]}-{tbl['event'].max()[:4]}"
            out["quarters"] = [{"q": int(x), "label": QLABEL[int(x)], "n": int((qs == x).sum()),
                                "mean_abs": float(np.abs(car[qs == x]).mean()),
                                "caar": float(car[qs == x].mean())}
                               for x in sorted({int(v) for v in qs.tolist()})]
            out["test"] = special_quarter_test(car, qs)
    out.setdefault("test", special_quarter_test([], []))
    t = out["test"]
    t["quarter_label"] = QLABEL.get(t["quarter"]) if t["quarter"] is not None else None
    return out


def run() -> dict:
    px = prices(list(NAMES) + [MARKET], start="2005-01-01")
    names = [_name_result(tk, label, px) for tk, label in NAMES.items()]

    peers = [x for x in names if not x["is_reference"]]
    for x, keep in zip(peers, bh([x["test"]["p"] for x in peers], q=0.10)):
        x["survives_fdr"] = bool(keep)
    for x in names:
        x.setdefault("survives_fdr", False)

    tested = [x for x in peers if x["test"]["p"] == x["test"]["p"]]
    raw05 = sum(1 for x in tested if x["test"]["p"] < 0.05)
    years = [int(x["span"][:4]) for x in names if x["span"]] + [int(px.index.year.max())]
    img = _chart(names)
    return {"name": "special_quarter",
            "title": "Does any consumer name have a 'special quarter' like Planet Fitness's November?",
            "data_through": data_date(px), "span": f"{min(years)}-{int(px.index.year.max())}",
            "names": names, "peers_tested": len(tested), "raw_p05": raw05,
            "expected_by_chance": round(0.05 * len(tested), 1),
            "n_fdr": sum(1 for x in peers if x["survives_fdr"]),
            "reference": next(x for x in names if x["ticker"] == "PLNT"), "img": img}


def _chart(names: list[dict]) -> str:
    rows = sorted([x for x in names if x["test"]["gap"] == x["test"]["gap"]],
                  key=lambda x: x["test"]["gap"])
    y = np.arange(len(rows))
    f, ax = charts.fig(9.5, 4.8)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    gaps = [x["test"]["gap"] * 100 for x in rows]
    for yi, x, g in zip(y, rows, gaps):
        sig = x["test"]["p"] == x["test"]["p"] and x["test"]["p"] < 0.05
        c = charts.SERIES[0] if x["is_reference"] else (charts.SERIES[1] if sig else charts.INK2)
        ax.barh(yi, g, height=0.62, color=c, zorder=3)
        t = x["test"]
        ax.annotate(f"{t['quarter_label']}  {g:+.1f} pp  (p={t['p']:.2f}, n={t['n']})", (g, yi),
                    xytext=(6, 0), textcoords="offset points", va="center", ha="left",
                    fontsize=9, color=charts.INK)
    ax.axvline(0, color=charts.INK2, lw=0.9)
    ax.set_yticks(y, [f"{x['label']}{' (reference)' if x['is_reference'] else ''}" for x in rows])
    ax.set_xlabel("biggest quarter's mean |reaction| minus the other quarters', day 0 to 1 (percentage points)",
                  color=charts.INK2, fontsize=9)
    ax.set_xlim(min(0, min(gaps) - 0.3), max(gaps) * 1.65 + 1.5)
    charts.title(ax, "Does any name have a dominant-reacting quarter?",
                 "Largest quarter-vs-rest gap in report-reaction size. Planet Fitness is the reference. In-sample.")
    return charts.save(f, "special_quarter.png")
