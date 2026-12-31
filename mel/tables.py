"""Structured result tables for the docs site (roadmap: interactive charts).

report.py turns each study's result dict into the prose bullet lines; this module turns the SAME
numbers into tidy tables, so the site can show the figures behind every chart and not just the
picture. There is one uniform row schema across every study (effect, p, n, share, significance),
assembled by small per-study builders that mirror report.LINES: a new study gets a table the same
way it gets lines.

Every value is read straight from the result dict, which is exactly what results/<name>.json holds,
so a table can never drift from the numbers the charts and prose are built from.

Row schema (every field always present):
  label        the slice or window tested
  effect       the effect size, or None
  unit         "pct" | "corr" | "x" | "count"  (how report.py formats effect)
  p            the cross-sectional t-test p, or None
  pp           the randomization / placebo p, or None
  n            sample size, or None
  share        fraction of events on the expected side, or None
  share_kind   "beat" | "pos" | "hit" | None
  win          event-time window [a, b], or None
  sig          governing p (placebo where it exists, else t-test) is below 0.05
  note         extra context for the tooltip, or None
  flag         a short badge for the label cell (e.g. "FDR"), or None
"""
from __future__ import annotations


def _effect(d: dict):
    for k in ("caar", "mean", "slope"):
        v = d.get(k)
        if v is not None:
            return v
    return None


def _share(d: dict):
    for k, kind in (("beat_share", "beat"), ("positive_share", "pos"), ("hit_rate", "hit")):
        v = d.get(k)
        if v is not None:
            return v, kind
    return None, None


def row(label: str, d: dict, unit: str = "pct", note: str | None = None, flag: str | None = None) -> dict:
    """One table row, pulled from a stat dict (a windows child, a month cell, a regression)."""
    p, pp = d.get("p"), d.get("p_placebo")
    gov = pp if pp is not None else p
    share, kind = _share(d)
    return {"label": label, "effect": _effect(d), "unit": unit,
            "p": p, "pp": pp, "n": d.get("n"),
            "share": share, "share_kind": kind, "win": d.get("window"),
            "sig": gov is not None and gov < 0.05, "note": note, "flag": flag}


def plain(label: str, effect, unit: str, n=None, note: str | None = None) -> dict:
    """A row that carries a number but no hypothesis test (attention multiples, article counts)."""
    return {"label": label, "effect": effect, "unit": unit, "p": None, "pp": None, "n": n,
            "share": None, "share_kind": None, "win": None, "sig": False, "note": note, "flag": None}


def seasonality(r: dict) -> list[dict]:
    rows = [row(f"{c['ticker']} in {c['month']}", c, flag=("FDR" if c.get("survives_fdr") else None))
            for c in r["cells"]]
    return [{"caption": "Every ticker and month, abnormal return vs the S&P 500. FDR marks the cells "
                        "that survive the 10% false discovery rate. Click a header to sort.",
             "rows": rows, "sort": True, "scroll": True}]


def plnt_november(r: dict) -> list[dict]:
    a, e = r["decomp"], r["event"]
    rows = [row("Report window, two sessions", a["earn"]),
            row("Rest of November", a["rest"]),
            row("Whole November, report-dated years", a["total"])]
    if e.get("reaction"):
        rows += [row("Report reaction, market model", e["reaction"]),
                 row("Ten sessions after the report", e["drift"])]
    return [{"caption": "Planet Fitness in November, split into the earnings report and the rest of the month",
             "rows": rows}]


def plnt_quarters(r: dict) -> list[dict]:
    rows = []
    for q in r["quarters"]:
        note = (f"mean EPS surprise {q['mean_surprise']:+.1f}%, beat {q['beat_share'] * 100:.0f}% of {q['n']}"
                if q["mean_surprise"] == q["mean_surprise"] else None)
        rows.append(row(q["label"], q, note=note, flag=("November" if q["is_nov"] else None)))
    tabs = [{"caption": "Planet Fitness report-day reaction by quarter, day 0 to 1, market model vs the "
                        "S&P 500. November is the Q3 report. Click a header to sort.", "rows": rows, "sort": True}]
    sg, ag = r["signed"], r["absolute"]
    gap = [row("November minus other quarters, signed", {"mean": sg["gap"], "p": sg["p"], "n": r["n_events"]},
               note=f"{sg['nov_mean'] * 100:+.1f}% November vs {sg['rest_mean'] * 100:+.1f}% the rest, "
                    f"{sg['n_nov']} vs {sg['n_rest']} reports, label-permutation p"),
           row("November minus other quarters, absolute size", {"mean": ag["gap"], "p": ag["p"], "n": r["n_events"]},
               note=f"{ag['nov_mean'] * 100:.1f}% November vs {ag['rest_mean'] * 100:.1f}% the rest, "
                    f"label-permutation p")]
    tabs.append({"caption": "Is November's reaction different from the other quarters'? A label permutation "
                            "reshuffles which reports are the November ones.", "rows": gap})
    return tabs


def plnt_beat(r: dict) -> list[dict]:
    rows = []
    for q in r["quarters"]:
        note = (f"in-line reaction (intercept) {q['intercept'] * 100:+.1f}%, mean surprise "
                f"{q['mean_surprise']:+.1f}%, beat {q['beat_share'] * 100:.0f}% of {q['n']}; "
                f"surprise-label permutation p")
        rows.append(row(q["label"], {"slope": q["slope"], "p": q["p"], "n": q["n"],
                                     "beat_share": q["beat_share"]}, unit="pp", note=note,
                        flag=("FDR" if q["survives_fdr"] else ("November" if q["is_q3"] else None))))
    tabs = [{"caption": "Beat sensitivity by quarter: the OLS slope of Planet Fitness's report-day "
                        "reaction (day 0 to 1, market model vs the S&P 500) on the reported EPS surprise, "
                        "in percentage points of reaction per point of surprise. Click a header to sort.",
             "rows": rows, "sort": True}]
    po = r["pooled"]
    gb = [row("Non-November beat (surprise > 0)", po["beat"],
              note="mean report-day reaction to a beat outside November; placebo p vs non-event Fridays"),
          row("November beat (surprise > 0)", po["q3_beat"],
              note="mean report-day reaction to a November beat; placebo p vs non-event Fridays")]
    tabs.append({"caption": "The decisive give-back test, on beats only so the pandemic misses drop out: "
                            "does beating still lose money on the report day outside November?", "rows": gb})
    return tabs


def special_quarter(r: dict) -> list[dict]:
    named = [x for x in r["names"] if x["test"]["gap"] == x["test"]["gap"]]
    named.sort(key=lambda x: x["test"]["gap"], reverse=True)
    rows = []
    for x in named:
        t = x["test"]
        flag = "reference" if x["is_reference"] else ("FDR" if x.get("survives_fdr") else None)
        note = (f"biggest quarter {t['quarter_label']}: {t['quarter_mean'] * 100:.1f}% mean |reaction| vs "
                f"{t['rest_mean'] * 100:.1f}% the other quarters, over {t['n']} reports; label-permutation p")
        rows.append(row(x["label"], {"mean": t["gap"], "p": t["p"], "n": t["n"]}, note=note, flag=flag))
    return [{"caption": "Each name's biggest-reacting quarter minus its other quarters, in mean absolute "
                        "day-0-to-1 reaction. Planet Fitness is the reference the question is built on. "
                        "Click a header to sort.", "rows": rows, "sort": True}]


_EVC_FLAG = {"earnings": "earnings", "survives": "calendar", "no_report": "no report", "index": "index"}
_EVC_NOTE = {"earnings": "significant over the month, but not once the two report sessions are stripped",
             "survives": "still significant outside the report window",
             "no_report": "no earnings report in this month, so nothing to strip",
             "index": "the S&P 500 or a sector ETF, so no single company to report"}


def earnings_vs_calendar(r: dict) -> list[dict]:
    cells = r["cells"]
    summary = [row(f"{c['ticker']} in {c['month']}",
                   {"mean": c["cell_mean"], "p": c["cell_p"], "n": c["cell_n"], "beat_share": c.get("cell_beat")},
                   flag=_EVC_FLAG.get(c["verdict"]), note=_EVC_NOTE.get(c["verdict"]))
               for c in cells]
    tabs = [{"caption": "Every cell study 1 flags at p < 0.05, and whether an earnings date explains it. "
                        "Click a header to sort.", "rows": summary, "sort": True}]
    split = [c for c in cells if c["kind"] == "single" and c["n_report_years"] > 0]
    if split:
        rows = []
        for c in split:
            tag = f"{c['ticker']} {c['month']}"
            rows += [row(f"{tag}: full month", c["total"]),
                     row(f"{tag}: outside the report window", c["rest"]),
                     row(f"{tag}: the two report sessions", c["earn"])]
        tabs.append({"caption": "The report-window split for each single-stock cell that reports that month",
                     "rows": rows})
    return tabs


def holiday(r: dict) -> list[dict]:
    us, ca = r["us"]["windows"], r["ca"]["windows"]
    return [
        {"caption": f"US retailers vs the market model, {r['us']['n']} ticker-years",
         "rows": [row("Ten sessions before Black Friday", us["run_up"]),
                  row("Black Friday weekend, day 0 to 2", us["weekend"]),
                  row("The four weeks after, day 3 to 20", us["after"])]},
        {"caption": f"Canadian retailers vs the TSX, {r['ca']['n']} ticker-years",
         "rows": [row("Ten sessions before Boxing Day", ca["run_up"]),
                  row("Boxing week, day 0 to 4", ca["boxing_week"]),
                  row("The weeks after, day 5 to 20", ca["after"])]},
    ]


def resolution(r: dict) -> list[dict]:
    tabs = [{"caption": "Fitness basket vs the S&P 500, by calendar month. Click a header to sort.",
             "rows": [row(c["month"], c) for c in r["months"]], "sort": True}]
    att = r.get("attention") or {}
    if att:
        tabs.append({"caption": "January English Wikipedia pageviews vs the average month",
                     "rows": [plain(k, v["jan_multiple"], "x", n=v.get("years")) for k, v in att.items()]})
    return tabs


def earnings(r: dict) -> list[dict]:
    b, m = r["beats"]["windows"], r["misses"]["windows"]
    tabs = [{"caption": "Market-model abnormal return after the report",
             "rows": [row(f"Beats, first two sessions (n={r['beats']['n']})", b["reaction"]),
                      row("Beats, next 19 sessions", b["drift"]),
                      row(f"Misses, first two sessions (n={r['misses']['n']})", m["reaction"]),
                      row("Misses, next 19 sessions", m["drift"])]}]
    s = r.get("surprise_slope")
    if s:
        tabs.append({"caption": "How far the two-day move scales with the size of the beat or miss",
                     "rows": [plain("Per 10 points of EPS surprise", s["car_per_10pct_surprise"], "pct",
                                    n=s["n"], note=f"correlation {s['correlation']:.2f}")]})
    return tabs


def fomc(r: dict) -> list[dict]:
    def wr(w):
        return [row("Session before, day minus 1", w["pre"]),
                row("Announcement day, day 0", w["announce"]),
                row("Through the decision, day minus 1 to 0", w["run"]),
                row("Day after, day 1", w["post"])]
    tabs = [{"caption": f"SPY around {r['spy']['n']} scheduled Fed decisions, {r['span']}",
             "rows": wr(r["spy"]["windows"])}]
    e = r.get("eras")
    if e:
        tabs.append({"caption": f"The session before the decision, SPY split at {e['split_year']}",
                     "rows": [row(f"{e['pre']['span']} ({e['pre']['n']} announcements)", e["pre"]["windows"]["pre"]),
                              row(f"{e['post']['span']} ({e['post']['n']} announcements)", e["post"]["windows"]["pre"])]})
    tabs.append({"caption": f"Long Treasuries, TLT, around {r['tlt']['n']} of the same decisions",
                 "rows": wr(r["tlt"]["windows"])})
    return tabs


def fomc_predict(r: dict) -> list[dict]:
    g, c = r["groups"], r["counts"]
    pre = [row("Before cuts", g["cut"]), row("Before holds", g["hold"]), row("Before hikes", g["hike"]),
           row("All decisions", r["pooled"])]
    tabs = [{"caption": f"TLT the session before the decision (day -1), by what the Fed did, {r['span']} "
                        f"({c['cut']} cuts, {c['hold']} holds, {c['hike']} hikes)", "rows": pre}]
    gap, corr = r["gap"], r["corr"]
    test = [row("Cuts minus hikes, day before", {"mean": gap["diff"], "p": gap["p"], "n": r["n_events"]},
                note=f"{gap['cut_mean'] * 100:+.2f}% before cuts vs {gap['hike_mean'] * 100:+.2f}% before hikes, "
                     f"{gap['n_cut']} vs {gap['n_hike']} decisions, label-permutation p"),
            row("Move vs how dovish, correlation",
                {"slope": corr["rho"], "p": corr["p"], "n": corr["n"]}, unit="corr",
                note="correlation of the day-before move with the decision scored +1 cut, 0 hold, -1 hike; "
                     "permutation p against reshuffled labels")]
    tabs.append({"caption": "Does the pre-decision move lean toward the outcome? The cut-minus-hike gap and "
                            "the correlation with how dovish the decision turned out.", "rows": test})
    return tabs


def turn_of_year(r: dict) -> list[dict]:
    s = r["santa"]["windows"]
    tabs = [
        {"caption": f"SPY, Santa Claus window, {r['santa']['n']} years, {r['span_santa']}",
         "rows": [row("Santa window, last 5 December plus first 2 January sessions", s["santa"]),
                  row("The five sessions after", s["after"])]},
    ]
    split = r["split_year"]
    for leg in r["legs"]:
        f = leg["full"]["windows"]
        tabs.append({
            "caption": f"{leg['label']} less large caps, {leg['ticker']} minus SPY, "
                       f"{leg['full']['n']} turns, {leg['span']}",
            "rows": [row("Turn window, last December session to day 4", f["turn"]),
                     row("The next five January sessions", f["rest"]),
                     row(f"Turn window, before {split}", leg["pre"]["windows"]["turn"],
                         note=f"the {leg['ticker']} spread over {leg['pre']['span']}"),
                     row(f"Turn window, {split} on", leg["post"]["windows"]["turn"],
                         note=f"the {leg['ticker']} spread over {leg['post']['span']}")]})
    return tabs


def _prime_tables(amzn: dict, peers: dict, peer_names: list, per_ticker: list, label: str) -> list[dict]:
    a, p = amzn["windows"], peers["windows"]
    tabs = [
        {"caption": f"Amazon around {amzn['n']} {label}, market model vs the S&P 500",
         "rows": [row("Run-up, five sessions before", a["run_up"]),
                  row("The sale, day 0 to 1", a["event"]),
                  row("The three weeks after, day 2 to 20", a["after"])]},
        {"caption": f"Rival retailers ({', '.join(peer_names)}) vs the S&P 500, {peers['n']} ticker-events",
         "rows": [row("Run-up", p["run_up"]), row("The sale", p["event"]), row("After", p["after"])]},
    ]
    if per_ticker:
        tabs.append({"caption": f"{label} window average per retailer, day 0 to 1. Click a header to sort.",
                     "rows": [row(c["ticker"], c) for c in per_ticker], "sort": True})
    return tabs


def prime_day(r: dict) -> list[dict]:
    return (_prime_tables(r["amzn"], r["peers"], r["peer_names"], r.get("per_ticker"), "summer Prime Days") +
            _prime_tables(r["fall_amzn"], r["fall_peers"], r["peer_names"], r.get("fall_per_ticker"),
                          "fall Prime Big Deal Days"))


def macro_surprise(r: dict) -> list[dict]:
    tabs = []
    w = r.get("windows")
    if w:
        tabs.append({"caption": f"{r.get('etf', '')} release-day abnormal return, "
                                f"{r.get('n', 0)} on-schedule releases",
                     "rows": [row("Release day, day 0", w["day0"]),
                              row("Release day plus the next, day 0 to 1", w["day0_1"])]})
    reg = r.get("reg")
    if reg:
        tabs.append({"caption": "Abnormal return per one-standard-deviation upside surprise",
                     "rows": [row("Day 0", reg["day0"], note=f"correlation {reg['day0']['corr']:.2f}"),
                              row("Day 0 to 1", reg["day0_1"], note=f"correlation {reg['day0_1']['corr']:.2f}")]})
    return tabs


def news_tone(r: dict) -> list[dict]:
    cov = r.get("coverage", {})
    per = cov.get("per_ticker", {})
    names = r.get("names", {})
    tabs = []
    if per:
        tabs.append({"caption": f"GDELT article coverage, {cov.get('span', '')}",
                     "rows": [plain(names.get(t, t), per[t]["mean_per_day"], "count",
                                    n=per[t].get("days_with_news"),
                                    note=f"{per[t]['total']} articles over {cov.get('n_days', 0)} days")
                              for t in per]})
    res = r.get("result") or {}
    srows = []
    for key, lab in (("same", "Same session, tone vs that day's return"),
                     ("next", "Next session, tone vs tomorrow's return")):
        d = res.get(key)
        if d and d.get("n"):
            srows.append(row(lab, d, note=f"correlation {d['corr']:.2f}, {d.get('n_shock', 0)} one-sigma shocks"))
    if srows:
        tabs.append({"caption": "Tone shock to abnormal return (preliminary, in sample)", "rows": srows})
    return tabs


def _loading_note(c: dict) -> str | None:
    """The size and value tilt the three-factor fit removes, read straight off the mean loadings."""
    ld = c.get("loadings") or {}
    smb, hml = ld.get("SMB"), ld.get("HML")
    if smb is None or hml is None:
        return None
    return f"size (SMB) loading {smb:+.2f}, value (HML) loading {hml:+.2f}"


def robustness(r: dict) -> list[dict]:
    cases = r["cases"]
    return [
        {"caption": "Each headline window against the one-factor market model (S&P 500)",
         "rows": [row(c["label"], c["mm"]) for c in cases]},
        {"caption": f"The same windows against the Fama-French three-factor model, through {r.get('ff_through', '')}",
         "rows": [row(c["label"], c["ff"], note=_loading_note(c)) for c in cases]},
    ]


BUILD = {"seasonality": seasonality, "plnt_november": plnt_november,
         "earnings_vs_calendar": earnings_vs_calendar, "plnt_quarters": plnt_quarters,
         "special_quarter": special_quarter, "plnt_beat": plnt_beat, "holiday": holiday,
         "resolution": resolution, "earnings": earnings, "fomc": fomc, "fomc_predict": fomc_predict,
         "turn_of_year": turn_of_year, "prime_day": prime_day,
         "retail_sales": macro_surprise, "cpi": macro_surprise,
         "news_tone": news_tone, "robustness": robustness}


def build(result: dict) -> list[dict]:
    """Every table for one study's result dict, newest schema. Unknown studies get no tables."""
    fn = BUILD.get(result.get("name"))
    return fn(result) if fn else []
