"""Study 8: does Amazon's Prime Day move the stock, or is it already priced in?

Prime Day is Amazon's engineered shopping holiday, announced weeks ahead and run every year since
2015 (pushed to October in 2020 by the pandemic, moved to June in 2021, stretched to four days in
2025). A pre-announced, recurring promotion is public information, so the efficient-market prior is
no abnormal return. This is a market-model event study of AMZN against the S&P 500 around each Prime
Day, with the same ordinary-session placebo null the holiday study uses, plus a basket of competing
retailers (Walmart, Target, Best Buy, eBay) that launch rival sales the same week.

Day 0 is the first trading session on or after the announced start date. Windows: the run-up
(-5..-1), the event itself (0..1), and the three weeks after (2..10). Dates are committed in
data/events/prime_day.csv from Amazon's public announcements. Everything here is in sample.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

from .. import charts
from ..data import ROOT, data_date, prices
from ..eventstudy import run as event_study

AMZN = "AMZN"
PEERS = {"WMT": "Walmart", "TGT": "Target", "BBY": "Best Buy", "EBAY": "eBay"}
WIN = {"run_up": (-5, -1), "event": (0, 1), "after": (2, 10)}
PATH = (-10, 20)
# Ordinary non-event months for the placebo null: away from Prime Day (June, July, October),
# Black Friday (November), the December holidays and the turn of the year.
PLACEBO_MONTHS = [2, 3, 4, 5, 8, 9]


def load_prime_days() -> list[dt.date]:
    df = pd.read_csv(ROOT / "data" / "events" / "prime_day.csv", parse_dates=["start"])
    return sorted(df["start"].dt.date)


def placebo_days(years: range) -> list[dt.date]:
    """The 15th of each ordinary non-event month across the sample (mapped to the next session)."""
    return [dt.date(y, m, 15) for y in years for m in PLACEBO_MONTHS]


def run() -> dict:
    px = prices([AMZN] + list(PEERS) + ["SPY"], start="2005-01-01")
    days = [d for d in load_prime_days() if d <= px.index.max().date()]
    years = range(min(d.year for d in days), max(d.year for d in days) + 1)
    pool = placebo_days(years)
    amzn = event_study(px, "SPY", [(AMZN, d) for d in days], WIN, path=PATH, placebo_days=pool)
    peers = event_study(px, "SPY", [(t, d) for d in days for t in PEERS], WIN, path=PATH, placebo_days=pool)
    out = {"name": "prime_day", "title": "Amazon Prime Day", "data_through": data_date(px),
           "span": f"{years.start}-{years.stop - 1}", "n_events": len(days),
           "amzn": _strip(amzn), "peers": _strip(peers), "peer_names": list(PEERS.values()),
           "per_ticker": _per_ticker(peers, "event")}
    out["img"] = _chart(amzn, peers, out["span"])
    return out


def _strip(r: dict) -> dict:
    return {k: v for k, v in r.items() if k != "table"}


def _per_ticker(r: dict, win: str) -> list[dict]:
    t = r["table"]
    if t.empty:
        return []
    g = t.groupby("ticker")[f"car_{win}"]
    return [{"ticker": k, "mean": float(v.mean()), "n": int(v.count()), "positive_share": float((v > 0).mean())}
            for k, v in g]


def _chart(amzn: dict, peers: dict, span: str) -> str:
    f, ax = charts.fig()
    days = amzn["path_days"]
    if "placebo_band" in amzn:
        ax.fill_between(days, [x * 100 for x in amzn["placebo_band"]["lo"]], [x * 100 for x in amzn["placebo_band"]["hi"]],
                        color=charts.NEUTRAL, edgecolor="none", label="ordinary sessions (90% range)")
    ax.plot(days, [x * 100 for x in amzn["caar_path"]], color=charts.SERIES[0], lw=2, label=f"Amazon (n={amzn['n']})")
    if peers["caar_path"]:
        ax.plot(peers["path_days"], [x * 100 for x in peers["caar_path"]], color=charts.SERIES[1], lw=2,
                label=f"rival retailers (n={peers['n']})")
    ax.axvline(0, color=charts.INK2, lw=0.8, ls=(0, (3, 3)))
    ax.axhline(0, color=charts.GRID, lw=1)
    ax.set_xlabel("trading days from day 0 (first session on or after Prime Day's start)", color=charts.INK2, fontsize=9)
    ax.set_ylabel("cumulative abnormal return (%)", color=charts.INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=charts.INK2)
    charts.title(ax, "Amazon and rival retailers around Prime Day (day 0)",
                 f"{amzn['n']} Prime Days, {span}. Market-model abnormal returns vs the S&P 500. "
                 "Shaded: 90% range on ordinary sessions.")
    return charts.save(f, "prime_day.png")
