"""Study 8: does Amazon's Prime Day move the stock, or is it already priced in?

Prime Day is Amazon's engineered shopping holiday, announced weeks ahead and run every year since
2015 (pushed to October in 2020 by the pandemic, moved to June in 2021 and again in 2026, stretched
to four days in 2025). Since 2022 Amazon also runs a second, fall sale in October (the Prime Early
Access Sale in 2022, Prime Big Deal Days since). A pre-announced, recurring promotion is public
information, so the efficient-market prior is no abnormal return. This is a market-model event study
of AMZN against the S&P 500 around each sale, with the same ordinary-session placebo null the holiday
study uses, plus a basket of competing retailers (Walmart, Target, Best Buy, eBay) that launch rival
sales the same week. The flagship (summer) Prime Day and the fall Prime Big Deal Days are run as two
separate event studies so the fall event is not pooled with a different promotion.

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


def load_prime_days(season: str = "main") -> list[dt.date]:
    """Committed sale start dates for one season: "main" (the flagship Prime Day) or "fall"."""
    df = pd.read_csv(ROOT / "data" / "events" / "prime_day.csv", parse_dates=["start"])
    return sorted(df.loc[df["season"] == season, "start"].dt.date)


def placebo_days(years: range) -> list[dt.date]:
    """The 15th of each ordinary non-event month across the sample (mapped to the next session)."""
    return [dt.date(y, m, 15) for y in years for m in PLACEBO_MONTHS]


def _season(px: pd.DataFrame, days: list[dt.date], pool: list[dt.date]) -> tuple[dict, dict]:
    """The AMZN and rival-retailer event studies for one set of sale start dates."""
    amzn = event_study(px, "SPY", [(AMZN, d) for d in days], WIN, path=PATH, placebo_days=pool)
    peers = event_study(px, "SPY", [(t, d) for d in days for t in PEERS], WIN, path=PATH, placebo_days=pool)
    return amzn, peers


def run() -> dict:
    px = prices([AMZN] + list(PEERS) + ["SPY"], start="2005-01-01")
    last = px.index.max().date()
    main = [d for d in load_prime_days("main") if d <= last]
    fall = [d for d in load_prime_days("fall") if d <= last]
    years = range(min(d.year for d in main), max(d.year for d in main) + 1)
    pool = placebo_days(years)
    a_main, p_main = _season(px, main, pool)
    a_fall, p_fall = _season(px, fall, pool)
    main_span = f"{min(d.year for d in main)}-{max(d.year for d in main)}"
    fall_span = f"{min(d.year for d in fall)}-{max(d.year for d in fall)}"
    out = {"name": "prime_day", "title": "Amazon Prime Day", "data_through": data_date(px),
           "span": main_span, "n_events": len(main),
           "amzn": _strip(a_main), "peers": _strip(p_main), "peer_names": list(PEERS.values()),
           "per_ticker": _per_ticker(p_main, "event"),
           "fall_span": fall_span, "fall_n": len(fall),
           "fall_amzn": _strip(a_fall), "fall_peers": _strip(p_fall),
           "fall_per_ticker": _per_ticker(p_fall, "event")}
    out["img"] = _chart(a_main, p_main, main_span, "Prime Day", "prime_day.png")
    out["img_fall"] = _chart(a_fall, p_fall, fall_span, "Prime Big Deal Days", "prime_day_fall.png")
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


def _chart(amzn: dict, peers: dict, span: str, event_name: str, fname: str) -> str:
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
    ax.set_xlabel(f"trading days from day 0 (first session on or after {event_name}'s start)", color=charts.INK2, fontsize=9)
    ax.set_ylabel("cumulative abnormal return (%)", color=charts.INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=charts.INK2)
    plural = event_name if event_name.endswith("s") else event_name + "s"
    charts.title(ax, f"Amazon and rival retailers around {event_name} (day 0)",
                 f"{amzn['n']} {plural}, {span}. Market-model abnormal returns vs the S&P 500. "
                 "Shaded: 90% range on ordinary sessions.")
    return charts.save(f, fname)
