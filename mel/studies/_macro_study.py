"""Shared release-day event study for a watched macro print (mel.macro.Release).

Retail sales and CPI are the same study with a different series and reacting asset: does a model-based
surprise move the asset on the release session, and does the signed surprise predict the signed reaction.
Both cases call run(rel); the retail-sales and cpi study modules are thin wrappers that pass their config,
so the statistic and the charts are written once.

The reaction is the ETF's market-model abnormal return against its market benchmark on day 0 (the release
session) and over day 0 to 1. We test two things: whether there is any average abnormal move on release
days (a cross-sectional t and an ordinary-session placebo null), and whether the signed surprise predicts
the signed reaction (a cross-sectional regression with a permutation null that shuffles the surprises to
break the link). Short samples are labelled in sample and preliminary; build() extends history over daily
refreshes.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
from scipy import stats as st

from .. import charts, macro
from ..data import data_date, prices
from ..eventstudy import run as event_study
from ..stats import empirical_p

WIN = {"day0": (0, 0), "day0_1": (0, 1)}
PATH = (-3, 3)
MATURE_EVENTS = 24


def surprise_regression(z: np.ndarray, car: np.ndarray, draws: int = 2000, seed: int = 11) -> dict:
    """Slope of abnormal return on the standardized surprise, its t-test p, and a shuffled-surprise p."""
    z, car = np.asarray(z, float), np.asarray(car, float)
    ok = ~(np.isnan(z) | np.isnan(car))
    z, car = z[ok], car[ok]
    out = {"n": int(len(z)), "slope": float("nan"), "corr": float("nan"), "p": float("nan"),
           "p_placebo": float("nan"), "hit_rate": float("nan"), "n_strong": 0}
    if len(z) < 5 or np.std(z) == 0:
        return out
    lr = st.linregress(z, car)
    out.update(slope=float(lr.slope), corr=float(lr.rvalue), p=float(lr.pvalue))
    strong = np.abs(z) >= 1.0
    out["n_strong"] = int(strong.sum())
    if strong.sum():
        out["hit_rate"] = float((np.sign(z[strong]) == np.sign(car[strong])).mean())
    rng = np.random.default_rng(seed)
    null = np.array([np.polyfit(rng.permutation(z), car, 1)[0] for _ in range(draws)])
    out["p_placebo"] = empirical_p(out["slope"], null)
    return out


def placebo_days(rel: macro.Release, years: range) -> list[dt.date]:
    """Ordinary sessions for the mean-reaction null, on month-days kept clear of this release's own window."""
    return [dt.date(y, m, d) for y in years for m in range(1, 13) for d in rel.placebo_anchor_days]


def run(rel: macro.Release) -> dict:
    px = prices([rel.etf, rel.market], start="2015-01-01")
    try:
        macro.build(rel)                               # newest release + a little backfill, network-safe
    except Exception:
        pass
    pan = macro.panel(rel)
    out = {"name": rel.name, "title": f"Do {rel.headline} surprises move {rel.asset_label}?",
           "headline": rel.headline, "asset_label": rel.asset_label, "surprise_desc": rel.surprise_desc,
           "data_through": data_date(px), "etf": rel.etf, "coverage": macro.coverage(rel, pan),
           "mature_events": MATURE_EVENTS, "mature": False, "n": 0,
           "windows": {}, "reg": {}, "scatter": {"z": [], "car": []}, "img_scatter": "", "img_path": ""}
    if not len(pan) or rel.etf not in px.columns or px[rel.etf].dropna().empty:
        return out
    pan = pan[pan["release_date"] <= px[rel.etf].dropna().index.max()]
    events = [(rel.etf, d) for d in pan["release_date"]]
    years = range(pan["release_date"].min().year, pan["release_date"].max().year + 1)
    pool = placebo_days(rel, years)
    es = event_study(px, rel.market, events, WIN, path=PATH, placebo_days=pool, draws=2000)
    out["n"] = es["n"]
    out["windows"] = es["windows"]
    if es["n"] < 5:
        return out
    z_by_day = {str(pd.Timestamp(d).date()): float(zz)
                for d, zz in zip(pan["release_date"], pan["surprise_z"])}
    tab = es["table"]
    z = np.array([z_by_day.get(e, np.nan) for e in tab["event"]])
    reg = {w: surprise_regression(z, tab[f"car_{w}"].to_numpy()) for w in WIN}
    out["reg"] = reg
    out["mature"] = es["n"] >= MATURE_EVENTS
    out["scatter"] = {"z": [round(float(v), 4) for v in z],
                      "car": [round(float(v), 6) for v in tab["car_day0"].to_numpy()]}
    out["img_scatter"] = _scatter_chart(rel, z, tab["car_day0"].to_numpy(), reg["day0"])
    out["img_path"] = _path_chart(rel, px, pool, pan, es)
    return out


def _scatter_chart(rel: macro.Release, z: np.ndarray, car: np.ndarray, reg: dict) -> str:
    x = np.asarray(z, float)
    y = np.asarray(car, float) * 100
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    f, ax = charts.fig()
    ax.axhline(0, color=charts.INK2, lw=0.8)
    ax.axvline(0, color=charts.INK2, lw=0.8)
    ax.scatter(x, y, s=26, color=charts.SERIES[0], alpha=0.6, linewidths=0)
    if len(x) >= 2 and np.std(x) > 0 and np.isfinite(reg.get("slope", np.nan)):
        xs = np.linspace(float(x.min()), float(x.max()), 50)
        b, a = np.polyfit(x, y, 1)
        ax.plot(xs, a + b * xs, color=charts.SERIES[1], lw=2)
    ax.set_xlabel(f"{rel.headline} surprise (standard deviations above the trailing 12-month pace)",
                  color=charts.INK2, fontsize=9)
    ax.set_ylabel(f"{rel.etf} abnormal return on the release day (%)", color=charts.INK2, fontsize=9)
    sub = (f"{reg.get('n', 0)} releases. A flat cloud means the print is already in the price, or the "
           "model surprise is too noisy to read.")
    charts.title(ax, f"{rel.headline} surprise vs {rel.asset_label}'s release-day move", sub)
    return charts.save(f, f"{rel.name}_scatter.png")


def _path_chart(rel: macro.Release, px: pd.DataFrame, pool, pan: pd.DataFrame, es: dict) -> str:
    """Mean abnormal-return path around the release, split into upside and downside surprises."""
    up = [(rel.etf, d) for d in pan.loc[pan["surprise_z"] > 0, "release_date"]]
    dn = [(rel.etf, d) for d in pan.loc[pan["surprise_z"] < 0, "release_date"]]
    es_up = event_study(px, rel.market, up, WIN, path=PATH, placebo_days=pool, draws=1)
    es_dn = event_study(px, rel.market, dn, WIN, path=PATH, placebo_days=pool, draws=1)
    f, ax = charts.fig()
    days = es["path_days"]
    if "placebo_band" in es:
        ax.fill_between(days, [v * 100 for v in es["placebo_band"]["lo"]],
                        [v * 100 for v in es["placebo_band"]["hi"]],
                        color=charts.NEUTRAL, edgecolor="none", label="ordinary sessions (90% range)")
    if es_up["caar_path"]:
        ax.plot(es_up["path_days"], [v * 100 for v in es_up["caar_path"]], color=charts.SERIES[2], lw=2,
                marker="o", ms=3.5, label=f"upside surprise (n={es_up['n']})")
    if es_dn["caar_path"]:
        ax.plot(es_dn["path_days"], [v * 100 for v in es_dn["caar_path"]], color=charts.SERIES[1], lw=2,
                marker="o", ms=3.5, label=f"downside surprise (n={es_dn['n']})")
    ax.axvline(0, color=charts.INK2, lw=0.8, ls=(0, (3, 3)))
    ax.axhline(0, color=charts.GRID, lw=1)
    ax.set_xlabel("trading days from the release (day 0 = the release session)", color=charts.INK2, fontsize=9)
    ax.set_ylabel("cumulative abnormal return (%)", color=charts.INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=charts.INK2)
    charts.title(ax, f"{rel.etf} around the {rel.headline} release, by surprise sign",
                 f"{es['n']} releases vs the {rel.market} market model. If the print carried news, the two "
                 "lines would split at day 0.")
    return charts.save(f, f"{rel.name}_path.png")
