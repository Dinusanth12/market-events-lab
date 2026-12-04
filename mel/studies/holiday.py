"""Study 2: does the holiday shopping weekend move retail stocks?

US: Amazon, Walmart, Target, Best Buy, Costco and the retail ETF around Black Friday, measured against
the S&P 500 with a market model. Canada: Loblaw, Canadian Tire, Dollarama and Aritzia around Boxing Day,
against the TSX (XIC.TO). The null is not "zero": it is the same statistic on random Fridays from
February to October, so a result has to beat an ordinary weekend, not just be positive.
"""
from __future__ import annotations

import datetime as dt

from .. import charts
from ..data import data_date, prices
from ..dates import black_friday, boxing_day, fridays
from ..eventstudy import run as event_study

US = {"AMZN": "Amazon", "WMT": "Walmart", "TGT": "Target", "BBY": "Best Buy", "COST": "Costco", "XRT": "Retail ETF"}
CA = {"L.TO": "Loblaw", "CTC-A.TO": "Canadian Tire", "DOL.TO": "Dollarama", "ATZ.TO": "Aritzia"}
US_WIN = {"run_up": (-10, -1), "weekend": (0, 2), "after": (3, 20)}
CA_WIN = {"run_up": (-10, -1), "boxing_week": (0, 4), "after": (5, 20)}


def _years(px) -> range:
    last = px.dropna(how="all").index.max()
    return range(2006, last.year + (1 if last.date() > black_friday(last.year) + dt.timedelta(days=40) else 0))


def run() -> dict:
    us_px = prices(list(US) + ["SPY"], start="2005-01-01")
    yrs = _years(us_px)
    us = event_study(us_px, "SPY", [(t, black_friday(y)) for y in yrs for t in US], US_WIN,
                     placebo_days=fridays(yrs.start, yrs.stop - 1))
    ca_px = prices(list(CA) + ["XIC.TO"], start="2005-01-01")
    ca_years = range(2006, _years(ca_px).stop)
    ca = event_study(ca_px, "XIC.TO", [(t, boxing_day(y)) for y in ca_years for t in CA], CA_WIN,
                     placebo_days=fridays(ca_years.start, ca_years.stop - 1))
    out = {"name": "holiday", "title": "Black Friday and Boxing Day", "data_through": data_date(us_px),
           "us": _strip(us), "ca": _strip(ca),
           "per_ticker_us": _per_ticker(us, "weekend"), "per_ticker_ca": _per_ticker(ca, "boxing_week")}
    out["img_us"] = _path_chart(us, "US retailers around Black Friday (day 0)",
                                f"{us['n']} ticker-years, {yrs.start}-{yrs.stop - 1}. Shaded: 90% range of the same "
                                "average on random ordinary Fridays.", "holiday_us.png")
    out["img_ca"] = _path_chart(ca, "Canadian retailers around Boxing Day (day 0)",
                                f"{ca['n']} ticker-years vs the TSX. Shaded: 90% range on random ordinary Fridays.",
                                "holiday_ca.png")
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


def _path_chart(r: dict, head: str, sub: str, name: str) -> str:
    f, ax = charts.fig()
    days = r["path_days"]
    if "placebo_band" in r:
        ax.fill_between(days, [x * 100 for x in r["placebo_band"]["lo"]], [x * 100 for x in r["placebo_band"]["hi"]],
                        color=charts.NEUTRAL, edgecolor="none", label="ordinary Fridays (90% range)")
    ax.plot(days, [x * 100 for x in r["caar_path"]], color=charts.SERIES[0], lw=2, label="holiday events")
    ax.axvline(0, color=charts.INK2, lw=0.8, ls=(0, (3, 3)))
    ax.axhline(0, color=charts.GRID, lw=1)
    ax.set_xlabel("trading days from day 0", color=charts.INK2, fontsize=9)
    ax.set_ylabel("cumulative abnormal return (%)", color=charts.INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=charts.INK2)
    charts.title(ax, head, sub)
    return charts.save(f, name)
