"""Study 3: the New Year's resolution trade.

Step 1, attention: do people actually look up gyms in January? Monthly Wikipedia pageviews for
"New Year's resolution", "Gym" and "Planet Fitness" (a free, legal stand-in for search trends).
Step 2, prices: does that predictable January surge show up in fitness stocks, or is it already priced?
Each year, the equal-weight basket of fitness names that were listed that year is measured against the
S&P 500 in every calendar month. If January demand were a surprise, January (or the report season
after it) would stand out; an efficient market should have priced a known calendar effect in already.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import charts
from ..data import data_date, pageviews, prices
from ..stats import bootstrap_ci, tstat
from .seasonality import MONTHS, monthly_excess

FITNESS = {"PLNT": "Planet Fitness", "LTH": "Life Time", "XPOF": "Xponential Fitness", "PTON": "Peloton",
           "NKE": "Nike", "LULU": "Lululemon"}
ATTENTION = {"New_Year's_resolution": "New Year's resolution", "Gym": "Gym", "Planet_Fitness": "Planet Fitness"}


def attention_profile() -> dict:
    """Average views per calendar month as a multiple of that year's monthly average (1.0 = typical)."""
    out = {}
    for art, label in ATTENTION.items():
        s = pageviews(art)
        if s.empty:
            continue
        df = pd.DataFrame({"v": s, "y": s.index.year, "m": s.index.month})
        full = df.groupby("y")["m"].transform("count") == 12
        df = df[full]
        df["rel"] = df["v"] / df.groupby("y")["v"].transform("mean")
        prof = df.groupby("m")["rel"].mean()
        out[label] = {"profile": [float(prof.get(m, np.nan)) for m in range(1, 13)],
                      "jan_multiple": float(prof.get(1, np.nan)), "years": int(df["y"].nunique())}
    return out


def run() -> dict:
    px = prices(list(FITNESS) + ["SPY"], start="2005-12-01")
    ex = monthly_excess(px).drop(columns="SPY")
    basket = ex.mean(axis=1, skipna=True).dropna()               # names join the basket once listed
    months = []
    for mo in range(1, 13):
        x = basket[basket.index.month == mo].to_numpy()
        t, p = tstat(x)
        months.append({"month": MONTHS[mo - 1], "mean": float(x.mean()), "t": t, "p": p, "n": int(len(x)),
                       "ci90": list(bootstrap_ci(x)), "beat_share": float((x > 0).mean())})
    ranked = sorted(months, key=lambda m: m["mean"], reverse=True)
    jan = months[0]
    att = attention_profile()
    out = {"name": "resolution", "title": "The New Year's resolution trade", "data_through": data_date(px),
           "basket": FITNESS, "months": months, "jan_rank": [m["month"] for m in ranked].index("Jan") + 1,
           "jan": jan, "dec": months[11], "attention": att}
    out["img_attention"] = _attention_chart(att)
    out["img_months"] = _month_chart(months)
    return out


def _attention_chart(att: dict) -> str:
    f, ax = charts.fig()
    for i, (label, a) in enumerate(att.items()):
        ax.plot(range(12), a["profile"], color=charts.SERIES[i], lw=2, marker="o", ms=4.5,
                label=f"{label} (January {a['jan_multiple']:.1f}x)")
    ax.axhline(1, color=charts.INK2, lw=0.8, ls=(0, (3, 3)))
    ax.set_xticks(range(12), MONTHS)
    ax.set_ylabel("views vs that year's monthly average", color=charts.INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", labelcolor=charts.INK2)
    charts.title(ax, "Attention to gyms and resolutions peaks in January",
                 "English Wikipedia pageviews by people, full years since 2016. 1.0 = an average month.")
    return charts.save(f, "resolution_attention.png")


def _month_chart(months: list[dict]) -> str:
    f, ax = charts.fig()
    means = [m["mean"] * 100 for m in months]
    lo = [m["ci90"][0] * 100 for m in months]
    hi = [m["ci90"][1] * 100 for m in months]
    colors = [charts.SERIES[0] if i in (0, 11) else "#b7d3f6" for i in range(12)]
    ax.bar(range(12), means, color=colors, width=0.62, linewidth=0)
    ax.errorbar(range(12), means, yerr=[np.subtract(means, lo), np.subtract(hi, means)], fmt="none",
                ecolor=charts.INK2, elinewidth=0.9, capsize=0)
    ax.axhline(0, color=charts.INK2, lw=0.8)
    ax.set_xticks(range(12), MONTHS)
    ax.set_ylabel("basket return minus S&P 500 (%)", color=charts.INK2, fontsize=9)
    charts.title(ax, "Fitness stocks vs the S&P 500, by month",
                 "Equal-weight basket of listed names each year. Lines: 90% bootstrap interval. Dec and Jan highlighted.")
    return charts.save(f, "resolution_months.png")
