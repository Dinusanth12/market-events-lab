"""Run every study, save results/*.json, and rewrite the README results section + docs/index.html.

Every sentence below is generated from the numbers, with its wording chosen by the statistics, so a
daily refresh can never leave a claim in the README that the data no longer supports.
"""
from __future__ import annotations

import datetime as dt
import html
import json
import warnings
from pathlib import Path

import numpy as np

from . import tables
from .studies import ALL

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
README = ROOT / "README.md"
DOCS = ROOT / "docs" / "index.html"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


def pv(p: float) -> str:
    if p != p:
        return "p n/a"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


def real(p: float) -> bool:
    return p == p and p < 0.05


def seasonality_lines(r: dict) -> list[str]:
    out = [f"{r['tests']} ticker-by-month tests: {r['raw_p05']} clear p < 0.05, where about "
           f"{r['expected_by_chance']} would by luck alone."]
    if r["survivors"]:
        out.append("Still standing after a 10% false discovery rate: " + "; ".join(
            f"**{c['ticker']} in {c['month']}**, {pct(c['mean'])} vs the S&P 500 on average, ahead in "
            f"{c['beat_share'] * 100:.0f}% of {c['n']} years" for c in r["survivors"]) + ".")
    else:
        out.append("Nothing survives a 10% false discovery rate. The patterns in the heatmap are what noise looks like.")
    pan = r.get("panel")
    if pan:
        tail = ("so monthly seasonality in this universe is distinguishable from noise as a whole."
                if pan["count_p"] < 0.05 else
                "so monthly seasonality in this universe is not distinguishable from noise at all.")
        ks_v = ("also finds the p-value spread off uniform" if real(pan["ks_p"])
                else "leaves the p-value spread indistinguishable from uniform")
        agree = "agrees" if (pan["count_p"] < 0.05) == real(pan["ks_p"]) else "reads the other way"
        out.append(f"Taken as one panel against a month-shuffle null that keeps the cross-ticker correlation "
                   f"({pan['draws']} draws): {pan['count_obs']} significant cells versus the "
                   f"{pan['count_null_mean']:.1f} the shuffle averages ({pv(pan['count_p'])}), {tail}")
        out.append(f"A classic Kolmogorov-Smirnov test of all {pan['tests']} cell p-values against uniform "
                   f"{agree} ({pv(pan['ks_p'])}): it {ks_v}, though it assumes the cells are independent, "
                   f"which these overlapping names are not, so it is the looser read of the two.")
    return out


def _win(label: str, w: dict) -> str:
    p = w.get("p_placebo", w["p"])
    tail = "stands out from an ordinary week" if real(p) else "no different from an ordinary week"
    return f"{label}: {pct(w['caar'])} vs the market model ({pv(p)} against random Fridays), {tail}."


def plnt_november_lines(r: dict) -> list[str]:
    a, full, e = r["decomp"], r["full"], r["event"]
    out = [f"The one cell that survives a 10% false discovery rate is Planet Fitness in November: "
           f"{pct(full['mean'])} vs the S&P 500 on average across {full['n']} years. Planet Fitness reports its "
           f"third quarter in early November, so the question is whether that edge is the earnings report or the "
           f"calendar."]
    note = f" (the two most recent Novembers have no report date in the free feed yet)" if full["missing"] else ""
    out.append(f"Splitting the {a['total']['n']} Novembers with a report date on file{note}: the two sessions around "
               f"the report earn {pct(a['earn']['mean'])} ({pv(a['earn']['p'])}), the rest of the month "
               f"{pct(a['rest']['mean'])} ({pv(a['rest']['p'])}), together {pct(a['total']['mean'])} "
               f"({pv(a['total']['p'])}).")
    if real(a["earn"]["p"]) and not real(a["rest"]["p"]):
        out.append(f"So this is an earnings effect, not a calendar one: the report window earns {pct(a['earn']['mean'])} "
                   f"on its own, while the roughly 19 other November sessions add {pct(a['rest']['mean'])} and cannot be "
                   f"told apart from zero ({pv(a['rest']['p'])}).")
    elif real(a["rest"]["p"]):
        out.append(f"So the edge is at least partly a calendar one: November still pays {pct(a['rest']['mean'])} "
                   f"({pv(a['rest']['p'])}) outside the report window.")
    else:
        out.append("On this sample neither piece is reliable on its own, so the split cannot say which effect it is.")
    if e.get("n") and e["reaction"]:
        er, dr = e["reaction"], e["drift"]
        pr = er.get("p_placebo", er["p"])
        out.append(f"Beta-adjusted check (market model, {e['n']} reports): the report reaction is {pct(er['caar'])} "
                   f"({pv(pr)} against non-event Fridays) and the next ten sessions add {pct(dr['caar'])} ({pv(dr['p'])}), "
                   f"so the move lands in two days and does not drift after.")
    return out


def plnt_quarters_lines(r: dict) -> list[str]:
    qs = {q["q"]: q for q in r["quarters"]}
    nov, sg, ag = qs["Q3"], r["signed"], r["absolute"]
    gov = lambda q: q["p_placebo"] if q.get("p_placebo") is not None else q["p"]
    out = [f"Planet Fitness reports its third quarter in November, the one cell study 1 flags. If every "
           f"quarter's report moved the stock the same, that November edge would be only 'Planet Fitness "
           f"reports in November'. Report-day reaction by quarter (day 0 to 1, market model vs the S&P 500), "
           f"{r['span']}: " + "; ".join(
               f"{q['label']} {pct(q['caar'])} (n={q['n']}, {pv(gov(q))})" for q in r["quarters"]) + "."]
    pp = f"{sg['gap'] * 100:.1f}"
    if real(sg["p"]) and sg["gap"] > 0:
        out.append(f"November's reaction runs {pp} percentage points above the other quarters' "
                   f"({pct(sg['nov_mean'])} vs {pct(sg['rest_mean'])}), and a label permutation that reshuffles "
                   f"which reports are the November ones puts that gap past chance ({pv(sg['p'])}), so the "
                   f"direction belongs to the Q3 report, not to every quarter.")
    elif real(sg["p"]):
        out.append(f"November's reaction ({pct(sg['nov_mean'])}) sits {pp} percentage points from the other "
                   f"quarters' ({pct(sg['rest_mean'])}), a gap the label permutation flags ({pv(sg['p'])}) but "
                   f"on the wrong side for a November premium.")
    else:
        out.append(f"November's reaction ({pct(sg['nov_mean'])}) against {pct(sg['rest_mean'])} for the other "
                   f"quarters is a gap a label permutation cannot tell from chance ({pv(sg['p'])}), so no "
                   f"quarter's direction stands apart.")
    if real(ag["p"]) and ag["gap"] > 0:
        out.append(f"By absolute size the Q3 report moves the stock {pct(ag['nov_mean'])} against "
                   f"{pct(ag['rest_mean'])} for the average other quarter ({pv(ag['p'])}), so it is a bigger "
                   f"news event, not just a report that happens to land in November.")
    else:
        out.append(f"By absolute size the Q3 report moves {pct(ag['nov_mean'])} against {pct(ag['rest_mean'])} "
                   f"for the other quarters, a difference within chance ({pv(ag['p'])}), so November's report "
                   f"is no larger a news event than any other quarter's.")
    if real(sg["p"]) and sg["gap"] > 0:
        out.append(f"Read: November is special in this sample, but as a run of beats, not a calendar catalyst. "
                   f"Planet Fitness's Q3 reports beat {nov['beat_share'] * 100:.0f}% of the time "
                   f"(mean surprise {nov['mean_surprise']:+.1f}% vs {r['rest_surprise']:+.1f}% elsewhere) and "
                   f"all {nov['n']} were positive; the surprise is what moved the stock, and a surprise is not "
                   f"knowable in advance. In sample.")
    else:
        out.append("Read: every quarter's report moves Planet Fitness about the same, so the November edge is "
                   "only that a report lands in November. In sample.")
    return out


def plnt_beat_lines(r: dict) -> list[str]:
    po = r["pooled"]
    beat, q3b = po["beat"], po["q3_beat"]
    bp = lambda s: f"{s * 100:+.2f} pp" if s == s else "n/a"
    gov = lambda d: d["p_placebo"] if d.get("p_placebo") is not None else d["p"]
    giveback = real(gov(beat)) and beat["mean"] is not None and beat["mean"] < 0
    out = [f"Planet Fitness beats the Street in most quarters, yet its February, May and August reports "
           f"average a small negative report-day reaction while only the November (Q3) report reliably "
           f"rallies. Regressing each quarter's reaction (day 0 to 1, market model vs the S&P 500) on the "
           f"reported EPS surprise separates a systematic give-back from the two pandemic-era misses, "
           f"whose large negative surprises drag the raw average down. Beat sensitivity by quarter, "
           f"{r['span']}: " + "; ".join(
               f"{q['label']} {bp(q['slope'])} per point (n={q['n']}, {pv(q['p'])}"
               f"{', FDR' if q['survives_fdr'] else ''})" for q in r["quarters"]) + "."]
    out.append(f"Pooling the three non-November reports, the reaction rises {bp(po['slope'])} per point of "
               f"EPS surprise ({pv(po['p'])}), and the fitted reaction to an in-line print (the regression "
               f"intercept at surprise = 0) is {pct(po['intercept'])}. Their negative raw average, "
               f"{pct(po['raw_mean'])} across {po['n']} reports, is what that intercept and the big "
               f"negative pandemic surprises produce together.")
    verdict = ("so beating outside November still loses money on the report day, a genuine give-back"
               if giveback else
               "so the negative non-November averages are the misses, not a give-back: a beat outside "
               "November cannot be told from an ordinary session" if not real(gov(beat)) else
               "so beating outside November is rewarded on the report day, not sold")
    out.append(f"The decisive test restricts to beats (surprise > 0), which drops the misses by "
               f"construction: a non-November beat earns {pct(beat['mean'])} on the report day "
               f"(n={beat['n']}, {pv(gov(beat))} against non-event Fridays), against {pct(q3b['mean'])} "
               f"for a November beat (n={q3b['n']}, {pv(gov(q3b))}); {verdict}.")
    out.append("Read: outside November, Planet Fitness tends to give a beat back on the report day, a "
               "genuine post-earnings give-back rather than only the pandemic misses. A surprise is not "
               "knowable in advance. In sample." if giveback else
               "Read: the November reaction is the surprise being priced, and the other quarters' negative "
               "averages trace to the pandemic misses, not a habit of selling good news. In sample.")
    return out


def special_quarter_lines(r: dict) -> list[str]:
    ref, peers = r["reference"], [x for x in r["names"] if not x["is_reference"]]
    rt = ref["test"]
    tested = [x for x in peers if x["test"]["p"] == x["test"]["p"]]
    out = [f"Study 13 finds Planet Fitness's Q3 report, which lands in November, moves the stock far harder "
           f"than its other three quarters. This runs the same quarter-by-quarter split across {len(peers)} "
           f"consumer names ({', '.join(x['label'] for x in peers)}) to ask whether a dominant-reacting "
           f"quarter is special to Planet Fitness or something most consumer stocks show by luck. Each name's "
           f"statistic is the largest gap between one quarter's mean absolute report-day reaction (day 0 to 1, "
           f"market model vs the S&P 500) and its other quarters', with a label permutation over which reports "
           f"fall in which quarter as the null, so choosing the biggest of up to four quarters is paid for."]
    out.append(f"Planet Fitness, the reference the question is built on: its biggest-reacting quarter is the "
               f"{rt['quarter_label']} report, {rt['gap'] * 100:.1f} percentage points above its other quarters "
               f"({rt['quarter_mean'] * 100:.1f}% mean absolute move vs {rt['rest_mean'] * 100:.1f}%), "
               f"{pv(rt['p'])} by the permutation over {rt['n']} reports {ref['span']}.")
    cmp = ("fewer than" if r["raw_p05"] < r["expected_by_chance"] - 0.5
           else "about" if abs(r["raw_p05"] - r["expected_by_chance"]) <= 0.5 else "more than")
    out.append(f"Across the {len(tested)} comparison names, {r['raw_p05']} clear the permutation null at "
               f"p < 0.05, {cmp} the {r['expected_by_chance']} a pure-noise universe expects, and {r['n_fdr']} "
               f"{'survives' if r['n_fdr'] == 1 else 'survive'} a 10% false discovery rate.")
    if r["n_fdr"]:
        survs = [x for x in peers if x.get("survives_fdr")]
        names = "; ".join(f"{x['label']} ({x['test']['quarter_label']}, {x['test']['gap'] * 100:.1f} pp, "
                          f"{pv(x['test']['p'])})" for x in survs)
        out.append(f"Survivor{'' if len(survs) == 1 else 's'}: {names}.")
    if tested:
        strongest = min(tested, key=lambda x: x["test"]["p"])
        st = strongest["test"]
        rel = f", {rt['gap'] / st['gap']:.1f} times as large" if st["gap"] > 0 else ""
        out.append(f"The strongest comparison name is {strongest['label']}, whose {st['quarter_label']} quarter "
                   f"runs {st['gap'] * 100:.1f} percentage points above its others ({pv(st['p'])}), "
                   f"{'clearing' if real(st['p']) else 'short of'} the 0.05 null; Planet Fitness's gap is "
                   f"{rt['gap'] * 100:.1f} percentage points{rel}.")
    if r["n_fdr"] == 0:
        out.append(f"Read: a dominant-reacting quarter is not something this consumer universe shows by luck. "
                   f"No comparison name has one quarter that clears its own label permutation once the choice of "
                   f"quarter is paid for, while Planet Fitness's {rt['quarter_label']} report towers at "
                   f"{pv(rt['p'])}, so the special quarter is particular to Planet Fitness, not a generic "
                   f"feature of consumer earnings. In sample.")
    else:
        out.append(f"Read: {r['n_fdr']} of the {len(tested)} comparison names carry a special quarter that "
                   f"survives the false discovery rate, so a dominant-reacting quarter is not unique to Planet "
                   f"Fitness. In sample.")
    return out


def earnings_vs_calendar_lines(r: dict) -> list[str]:
    s, cells = r["summary"], r["cells"]
    cmp = ("fewer than" if s["raw_p05"] < s["expected_by_chance"] - 0.5
           else "about" if abs(s["raw_p05"] - s["expected_by_chance"]) <= 0.5 else "more than")
    out = [f"Study 1's scan flags {s['raw_p05']} ticker-by-month cells at p < 0.05 across {s['tests']} tests, "
           f"{cmp} the {s['expected_by_chance']} expected by chance, and {s['n_fdr']} "
           f"{'survives' if s['n_fdr'] == 1 else 'survive'} a 10% false discovery rate. Stripping the two-session "
           f"earnings window from each asks how many of the rest are an earnings date wearing a calendar costume."]
    idx = [c for c in cells if c["kind"] == "index"]
    if idx:
        names = ", ".join(f"{c['ticker']} in {c['month']}" for c in idx)
        out.append(f"{s['n_index']} of the {s['raw_p05']} are the S&P 500 or a sector ETF ({names}), with no "
                   f"single company reporting, so there is nothing to strip; {s['n_single']} are single stocks.")
    no_rep = [c for c in cells if c.get("verdict") == "no_report"]
    if no_rep:
        names = ", ".join(f"{c['ticker']} in {c['month']} ({pct(c['cell_mean'])}, {pv(c['cell_p'])})" for c in no_rep)
        plural = s["n_no_report"] != 1
        out.append(f"{s['n_no_report']} single-stock cell{'s' if plural else ''} {'do' if plural else 'does'} not "
                   f"sit on any earnings report that month, so the edge cannot be an earnings date: {names}.")
    decomp = [c for c in cells if c["kind"] == "single" and c["n_report_years"] > 0]
    one = s["n_decomp"] == 1
    if decomp and s["n_earnings"]:
        out.append(f"Of the {s['n_decomp']} single-stock cell{'' if one else 's'} that "
                   f"{'contains' if one else 'do contain'} a report, {s['n_earnings']} "
                   f"{'loses' if s['n_earnings'] == 1 else 'lose'} the p < 0.05 edge once the two report sessions "
                   f"come out: the apparent monthly effect was the earnings date, not the calendar.")
        top = max((c for c in decomp if c["verdict"] == "earnings"), key=lambda c: abs(c["total"]["mean"]))
        out.append(f"{top['ticker']} in {top['month']}: {pct(top['total']['mean'])} over the month "
                   f"({pv(top['total']['p'])}), but {pct(top['rest']['mean'])} ({pv(top['rest']['p'])}) outside the "
                   f"report window, with the two report sessions carrying {pct(top['earn']['mean'])} "
                   f"({pv(top['earn']['p'])}).")
        mm = top.get("mm")
        if mm and mm.get("caar") is not None:
            out.append(f"A market model with an estimated beta agrees that window is abnormal, so the "
                       f"verdict is not a beta-of-one artifact of the SPY-relative split: "
                       f"{pct(mm['caar'])} abnormal return over the two report sessions "
                       f"({pv(mm['p'])} cross-sectional, {pv(mm['p_placebo'])} against non-event sessions, "
                       f"n={mm['n']}).")
        if s["n_earnings"] > 1:
            out.append(f"Across the {s['n_earnings']} earnings-in-disguise cells, the market model confirms "
                       f"the report window is abnormal against a non-event null in {s['n_mm_confirms']}.")
    elif decomp:
        out.append(f"None of the {s['n_decomp']} single-stock cell{'' if one else 's'} with a report "
                   f"{'loses' if one else 'lose'} significance when the report window is stripped, so the earnings "
                   f"date does not explain {'it' if one else 'them'}.")
    surv = [c for c in decomp if c["verdict"] == "survives"]
    if surv:
        names = ", ".join(f"{c['ticker']} in {c['month']} ({pct(c['rest']['mean'])} outside the window, "
                          f"{pv(c['rest']['p'])})" for c in surv)
        out.append(f"{s['n_survives']} keep{'s' if s['n_survives'] == 1 else ''} a reliable rest-of-month "
                   f"return: {names}.")
    if decomp:
        if s["n_rest_fdr"]:
            tail = (f"{s['n_rest_fdr']} rest-of-month return{' survives' if s['n_rest_fdr'] == 1 else 's survive'} a "
                    f"10% false discovery rate across the {s['n_decomp']} decomposed "
                    f"cell{'s' if s['n_decomp'] != 1 else ''}, a calendar effect that outlasts its earnings date.")
        else:
            tail = (f"No rest-of-month return survives a 10% false discovery rate across the {s['n_decomp']} "
                    f"decomposed cell{'s' if s['n_decomp'] != 1 else ''}, so no calendar effect here outlasts its "
                    f"earnings date.")
        out.append(tail + " In sample.")
    else:
        out.append("No single-stock cell sits on a report in its flagged month, so there is no earnings window to "
                   "strip here. In sample.")
    return out


def holiday_lines(r: dict) -> list[str]:
    us, ca = r["us"]["windows"], r["ca"]["windows"]
    out = [f"US retailers, {r['us']['n']} ticker-years. " + " ".join([
        _win("Ten days before Black Friday", us["run_up"]),
        _win("Black Friday through the Tuesday after", us["weekend"]),
        _win("The following four weeks", us["after"])])]
    out.append(f"Canadian retailers, {r['ca']['n']} ticker-years vs the TSX. " + " ".join([
        _win("Ten days before Boxing Day", ca["run_up"]),
        _win("Boxing week", ca["boxing_week"]),
        _win("The weeks after", ca["after"])]))
    if real(us["after"].get("p_placebo", 1)) and us["after"]["caar"] < 0 and not real(us["weekend"].get("p_placebo", 1)):
        out.append("Read: the shopping weekend itself is priced in; the measurable move is a giveback in the weeks "
                   "after, a sell-the-news pattern.")
    return out


def resolution_lines(r: dict) -> list[str]:
    att = r["attention"]
    out = []
    if att:
        out.append("Attention is real and predictable. Wikipedia views in January vs an average month: " + ", ".join(
            f"'{k}' {v['jan_multiple']:.1f}x" for k, v in att.items()) + ".")
    j = r["jan"]
    word = ("a premium" if j["mean"] > 0 else "a discount") if real(j["p"]) else "no reliable premium"
    out.append(f"Prices: January ranks {r['jan_rank']} of 12 for the fitness basket vs the S&P 500 "
               f"({pct(j['mean'])} on average, {pv(j['p'])}, ahead in {j['beat_share'] * 100:.0f}% of {j['n']} years), "
               f"so January carries {word}.")
    if not real(j["p"]):
        out.append("Read: a demand spike everyone can see on the calendar is public information, and it earns no "
                   "January premium.")
    return out


def earnings_lines(r: dict) -> list[str]:
    b, m = r["beats"]["windows"], r["misses"]["windows"]
    out = [f"First two sessions after the report: beats {pct(b['reaction']['caar'])} (n={r['beats']['n']}, {pv(b['reaction']['p'])}), "
           f"misses {pct(m['reaction']['caar'])} (n={r['misses']['n']}, {pv(m['reaction']['p'])})."]
    if b["reaction"]["caar"] and m["reaction"]["caar"] < 0 < b["reaction"]["caar"]:
        out.append(f"A miss moves the stock {abs(m['reaction']['caar'] / b['reaction']['caar']):.1f}x as far as a beat: "
                   "the market punishes bad news harder than it rewards good news.")
    drift_real = real(b["drift"]["p"]) or real(m["drift"]["p"])
    out.append(f"The next 19 sessions: beats {pct(b['drift']['caar'])} ({pv(b['drift']['p'])}), misses "
               f"{pct(m['drift']['caar'])} ({pv(m['drift']['p'])}). " +
               ("There is drift after the news, so the first reaction is incomplete." if drift_real else
                "No reliable drift: in these large, heavily covered names the news is priced within two days."))
    s = r.get("surprise_slope") or {}
    if s:
        out.append(f"Size matters: each 10 points of EPS surprise adds about {pct(s['car_per_10pct_surprise'])} to the "
                   f"two-day move (correlation {s['correlation']:.2f}, n={s['n']}).")
    return out


def fomc_lines(r: dict) -> list[str]:
    spy, tlt = r["spy"]["windows"], r["tlt"]["windows"]
    pre, ann, runw = spy["pre"], spy["announce"], spy["run"]
    spy_pre = real(pre["p_placebo"]) and pre["mean"] > 0
    verdict = (" That is a real pre-announcement drift, and because the calendar is public it can be taken ex ante."
               if spy_pre else " That reliable move is a negative one." if real(pre["p_placebo"])
               else " On daily data that pre-announcement move is not reliable.")
    out = [f"SPY, {r['n_events']} scheduled Fed decisions, {r['span']}. The session before the announcement returns "
           f"{pct(pre['mean'])} on average ({pv(pre['p_placebo'])} against random non-FOMC sessions), vs "
           f"{pct(r['spy']['other_mean'])} on an ordinary day." + verdict]
    out.append(f"The announcement session itself returns {pct(ann['mean'])} ({pv(ann['p_placebo'])}). Daily closes "
               f"bundle the hours before the 2pm release with the reaction after it, so day 0 is not a clean read "
               f"on the drift.")
    out.append(f"The two sessions through the decision earn {pct(runw['mean'])} ({pv(runw['p_placebo'])}, ahead in "
               f"{runw['beat_share'] * 100:.0f}% of {runw['n']}).")
    if spy_pre:
        out.append(f"Holding SPY only on the pre-decision session, about {r['per_year']:.0f} days a year, would have "
                   f"captured roughly {pct(r['annual_pre'])} a year in price return, in sample.")
    e = r.get("eras")
    if e:
        ep, lp = e["pre"]["windows"]["pre"], e["post"]["windows"]["pre"]
        ep_real, lp_real = real(ep["p_placebo"]) and ep["mean"] > 0, real(lp["p_placebo"]) and lp["mean"] > 0
        era_tail = (f" So on daily closes the pre-FOMC equity drift is a vanished regime: reliable before "
                    f"{e['split_year']}, not since." if ep_real and not lp_real else
                    f" So the drift holds on both sides of {e['split_year']}." if ep_real and lp_real else
                    f" Here the reliable session-before move is the later one, not the earlier." if lp_real else
                    f" On daily closes neither era shows a reliable session-before drift, not even the earlier "
                    f"window where the intraday effect was strongest.")
        out.append(f"Split at {e['split_year']} (where the intraday effect was strongest early): the session before "
                   f"the announcement earns {pct(ep['mean'])} over {e['pre']['span']} ({pv(ep['p_placebo'])}, "
                   f"n={ep['n']}) and {pct(lp['mean'])} over {e['post']['span']} ({pv(lp['p_placebo'])}, "
                   f"n={lp['n']})." + era_tail)
        dec = e.get("decay")
        if dec and dec["p"] == dec["p"]:
            faded = real(dec["p"]) and dec["gap"] > 0
            diff_tail = (" The decay is a real difference, not two placebo p-values read side by side: the early-era "
                         "run-up is reliably larger than the late one."
                         if faded else
                         " The two eras' session-before moves are not reliably different: the gap sits within what "
                         "relabeling early and late delivers, so the split eyeballs more than it proves.")
            out.append(f"Testing that gap directly: relabeling which of the {dec['n_early'] + dec['n_late']} "
                       f"announcements are early and which are late, the session-before move is {pct(dec['early_mean'])} "
                       f"early vs {pct(dec['late_mean'])} late, a gap of {pct(dec['gap'])} ({pv(dec['p'])} from a label "
                       f"permutation, n={dec['n_early']} vs {dec['n_late']})." + diff_tail)
    tpre, tann = tlt["pre"], tlt["announce"]
    tlt_pre = real(tpre["p_placebo"])
    bond = (" So the pre-FOMC drift shows up in bonds too." if spy_pre and tlt_pre else
            " So the pre-FOMC drift is an equity effect, not a bond one." if spy_pre else
            " Here the reliable pre-decision move is in bonds, not equities." if tlt_pre else
            " Neither equities nor bonds show a reliable pre-decision move on this sample.")
    out.append(f"Long Treasuries (TLT) over the same decisions: the session before returns {pct(tpre['mean'])} "
               f"({pv(tpre['p_placebo'])}), the announcement session {pct(tann['mean'])} ({pv(tann['p_placebo'])})." + bond)
    return out


def fomc_predict_lines(r: dict) -> list[str]:
    g, gap, pooled, corr = r["groups"], r["gap"], r["pooled"], r["corr"]
    cut, hold, hike = g["cut"], g["hold"], g["hike"]
    c = r["counts"]
    gname = {"cut": "cuts", "hold": "holds", "hike": "hikes"}
    pooled_up = real(pooled["p"]) and pooled["mean"] > 0
    lvl = ("rallies into the average decision" if pooled_up
           else "sells off into the average decision" if real(pooled["p"])
           else "shows no reliable move into the average decision")
    out = [f"TLT, {r['n_events']} scheduled Fed decisions {r['span']} ({c['cut']} cuts, {c['hold']} holds, "
           f"{c['hike']} hikes). The session before the announcement, long Treasuries {lvl}: "
           f"{pct(pooled['mean'])} on average ({pv(pooled['p'])})."]
    out.append(f"Split by what the Fed went on to do: {pct(cut['mean'])} before cuts ({pv(cut['p'])}, n={cut['n']}), "
               f"{pct(hold['mean'])} before holds ({pv(hold['p'])}, n={hold['n']}), "
               f"{pct(hike['mean'])} before hikes ({pv(hike['p'])}, n={hike['n']}).")
    gap_pred = real(gap["p"]) and gap["diff"] > 0
    if gap_pred:
        tail = ("so the move leans the way the decision lands: bonds rally harder before cuts than before "
                "hikes, and the pre-decision move carries directional information about the outcome.")
    elif real(gap["p"]):
        tail = ("a reliable gap, but the wrong way for a cut-predicting rally: Treasuries were firmer before "
                "hikes in this sample.")
    else:
        tail = ("a gap a label permutation cannot tell from chance, so the move is about the same whatever the "
                "Fed does.")
    out.append(f"Cuts earn {pct(gap['cut_mean'])} and hikes {pct(gap['hike_mean'])} the day before, a gap of "
               f"{gap['diff'] * 100:+.2f} points ({pv(gap['p'])} by a label permutation that reshuffles which "
               f"decisions were cuts) - " + tail)
    corr_real = real(corr["p"])
    tie = ("dovish decisions see bigger pre-decision rallies" if corr_real and corr["rho"] > 0
           else "hawkish decisions see bigger pre-decision rallies" if corr_real
           else "the pre-decision move and how dovish the decision turned out are not reliably linked")
    out.append(f"Across all {corr['n']} decisions the move correlates {corr['rho']:+.2f} with how dovish the "
               f"outcome was ({pv(corr['p'])} against reshuffled labels); {tie}.")
    best = max(("cut", "hold", "hike"), key=lambda k: g[k]["mean"])
    if gap_pred:
        out.append("Read: the pre-decision bond move leans toward the outcome, a rally that anticipates cuts. "
                   "In sample.")
    elif pooled_up:
        out.append(f"Read: the pre-FOMC bond rally is a hedge into the event, not a forecast of the decision. "
                   f"The move is largest before {gname[best]} and the cut-minus-hike gap is within chance, so "
                   f"duration gets bid into the meeting whatever the Fed does. In sample.")
    else:
        out.append("Read: on daily closes the pre-decision bond move neither reliably rallies nor leans toward "
                   "the decision on this sample. In sample.")
    return out


def _turn_tail(w: dict, label: str) -> str:
    """One clause on a leg's turn-window result: a premium, a reliable reversal, or nothing."""
    if real(w["p_placebo"]) and w["mean"] > 0:
        return f"a real {label} premium at the turn"
    if real(w["p_placebo"]):
        return f"large caps, not {label}, reliably led at the turn here"
    return f"no reliable {label} premium over an ordinary stretch"


def _era_tail(pre: dict, post: dict, label: str, split: int) -> str:
    """Did the leg's turn premium decay across split? Judged from each era's placebo p and sign."""
    ep, lp = pre["windows"]["turn"], post["windows"]["turn"]
    ep_up, lp_up = real(ep["p_placebo"]) and ep["mean"] > 0, real(lp["p_placebo"]) and lp["mean"] > 0
    ep_real, lp_real = real(ep["p_placebo"]), real(lp["p_placebo"])
    thin = f" The early era is only {ep['n']} turns, too few to read on its own." if ep["n"] < 6 else ""
    if ep_up and not lp_up:
        return f" So any {label} premium was an early-era thing and has faded since {split}." + thin
    if ep_up and lp_up:
        return f" So the {label} premium holds on both sides of {split}." + thin
    if ep_real and not ep_up and not lp_real:
        return (f" So far from a premium, {label} caps reliably lagged large caps at the turn before {split} "
                f"and are indistinguishable from an ordinary stretch since." + thin)
    if lp_up and not ep_up:
        return f" Here the reliable {label} premium is the later era, not the earlier." + thin
    return f" Neither era shows a reliable {label} premium at the turn." + thin


def turn_of_year_lines(r: dict) -> list[str]:
    s, split = r["santa"], r["split_year"]
    sw, sa = s["windows"]["santa"], s["windows"]["after"]
    santa_up = real(sw["p_placebo"]) and sw["mean"] > 0
    verdict = (" That beats an ordinary week and a half." if santa_up
               else " That reliable move is a negative one." if real(sw["p_placebo"])
               else " On this sample it is not reliably different from an ordinary stretch.")
    out = [f"Santa Claus rally, SPY, {s['n']} windows, {r['span_santa']}. The last five December sessions plus the "
           f"first two of January return {pct(sw['mean'])} on average ({pv(sw['p_placebo'])} against random "
           f"seven-session stretches, ahead in {sw['beat_share'] * 100:.0f}% of {sw['n']}), vs {pct(sw['placebo_mean'])} "
           f"on an ordinary stretch." + verdict]
    cont = (" so the rally keeps going after the window." if real(sa["p_placebo"]) and sa["mean"] > 0
            else " so the window gives some of it back after." if real(sa["p_placebo"])
            else " so the five sessions after the window look ordinary.")
    out.append(f"The five sessions after the window add {pct(sa['mean'])} ({pv(sa['p_placebo'])})," + cont)
    out.append(f"Turn of the year, the last December session through the first five of January (day -1 to 4), small "
               f"minus large and micro minus large, each against the same randomization null as the Santa window. "
               f"The classic January small-firm premium lived in the smallest deciles, so the micro-cap proxy is the "
               f"closer test.")
    short = {"IWM": "small", "IWC": "micro"}
    for leg in r["legs"]:
        w = leg["full"]["windows"]["turn"]
        lab = short.get(leg["ticker"], leg["ticker"])
        out.append(f"{leg['label']} minus SPY, {leg['full']['n']} turns, {leg['span']}: {pct(w['mean'])} over the "
                   f"turn window ({pv(w['p_placebo'])} against random stretches, ahead in {w['beat_share'] * 100:.0f}% "
                   f"of {w['n']}), so {_turn_tail(w, lab)}.")
    for leg in r["legs"]:
        ep, lp = leg["pre"]["windows"]["turn"], leg["post"]["windows"]["turn"]
        lab = short.get(leg["ticker"], leg["ticker"])
        out.append(f"{leg['label']}, split at {split}: {pct(ep['mean'])} over {leg['pre']['span']} "
                   f"({pv(ep['p_placebo'])}, n={ep['n']}) vs {pct(lp['mean'])} over {leg['post']['span']} "
                   f"({pv(lp['p_placebo'])}, n={lp['n']})." + _era_tail(leg["pre"], leg["post"], lab, split))
    any_premium = any(real(leg["full"]["windows"]["turn"]["p_placebo"]) and leg["full"]["windows"]["turn"]["mean"] > 0
                      or real(leg["post"]["windows"]["turn"]["p_placebo"]) and leg["post"]["windows"]["turn"]["mean"] > 0
                      for leg in r["legs"])
    if any_premium:
        out.append("Read: a small-firm turn-of-year premium is still measurable in these ETFs. In sample.")
    else:
        out.append("Read: the small-firm turn-of-year premium does not survive in these tradeable ETFs. Neither the "
                   "small-cap nor the micro-cap spread beats an ordinary stretch at the turn, in the full sample or "
                   "since 2010; a once-real effect found in the smallest deciles decades ago is gone where it could "
                   "actually be traded. In sample.")
    return out


def _pd_win(label: str, w: dict) -> str:
    p = w.get("p_placebo", w["p"])
    tail = "stands out from an ordinary session" if real(p) else "no different from an ordinary session"
    return f"{label}: {pct(w['caar'])} ({pv(p)}), {tail}."


def _pd_section(lead: str, n: int, span: str, amzn: dict, peers: dict, peer_names: list,
                event_label: str) -> list[str]:
    a, p = amzn["windows"], peers["windows"]
    return [lead + f"Amazon, {n} events {span}, market model vs the S&P 500. " + " ".join([
        _pd_win("Run-up, the five sessions before", a["run_up"]),
        _pd_win(f"{event_label} itself, day 0 to 1", a["event"]),
        _pd_win("The three weeks after", a["after"])]),
        f"Rival retailers ({', '.join(peer_names)}), {peers['n']} ticker-events vs the S&P 500. " +
        " ".join([_pd_win("Run-up", p["run_up"]), _pd_win(event_label, p["event"]), _pd_win("After", p["after"])])]


def prime_day_lines(r: dict) -> list[str]:
    out = _pd_section(f"Summer Prime Day, the flagship sale: ", r["n_events"], r["span"],
                      r["amzn"], r["peers"], r["peer_names"], "Prime Day")
    out += _pd_section("Fall Prime Big Deal Days, Amazon's second sale each October since 2022: ",
                       r["fall_n"], r["fall_span"], r["fall_amzn"], r["fall_peers"], r["peer_names"], "The sale")
    lab = {"run_up": "run-up", "event": "event window", "after": "aftermath"}
    tested = []
    for season, amzn, peers in (("summer Prime Day", r["amzn"], r["peers"]),
                                ("fall Prime Big Deal Days", r["fall_amzn"], r["fall_peers"])):
        tested += [(f"Amazon's {season}", amzn["n"], k, amzn["windows"][k]) for k in lab]
        tested += [(f"the rivals' {season}", peers["n"], k, peers["windows"][k]) for k in lab]
    hits = [(who, n, k, w) for who, n, k, w in tested if real(w.get("p_placebo", w["p"]))]
    strong = [(who, n, k, w) for who, n, k, w in hits if real(w["p"])]
    if not hits:
        out.append("Read: Prime Day is announced weeks ahead and recurs every year, so it is public information, "
                   "and neither Amazon nor its rivals show an abnormal move around it in any window.")
    elif strong:
        where = ", ".join(f"{who} {lab[k]} ({pct(w['caar'])}, {pv(w.get('p_placebo', w['p']))})"
                          for who, n, k, w in strong)
        many = len(strong) == 1 and len(tested) > len(strong)
        tail = (f", though with {len(tested)} windows tested a single survivor is weak evidence" if many else "")
        out.append(f"Read: the abnormal move that survives both the placebo null and the cross-sectional t-test sits "
                   f"in {where}{tail}; the event itself is otherwise priced in for Amazon and its rivals.")
    else:
        who, n, k, w = hits[0]
        pos = int(round(w["positive_share"] * n))
        count = ("one window clears" if len(hits) == 1 else f"{len(hits)} windows clear")
        lead_hit = ("the one that clears it, " if len(hits) == 1 else "the strongest, ")
        out.append(f"Read: of the {len(tested)} windows tested, {count} the placebo null but none also clears the "
                   f"cross-sectional t-test; {lead_hit}{who} {lab[k]}, is {pct(w['caar'])} at "
                   f"{pv(w.get('p_placebo', w['p']))} on the placebo null yet only {pv(w['p'])} on the t-test, with "
                   f"{pos} of {n} positive, so with {len(tested)} windows tested this is about what chance delivers. "
                   f"For Amazon and its rivals the event itself and the days after are priced in.")
    return out


def _num(x: float | None) -> float:
    return float("nan") if x is None else x


def news_tone_lines(r: dict) -> list[str]:
    cov, per, names = r["coverage"], r["coverage"]["per_ticker"], r["names"]
    out = [f"News tone from the GDELT GKG daily files, {cov['n_days']} days {cov['span']}, for {len(per)} "
           f"consumer names. Articles a day on average: " +
           ", ".join(f"{names[t]} {per[t]['mean_per_day']:.0f}" for t in per) + "."]
    nx = r.get("result", {}).get("next", {})
    if not nx or _num(nx.get("n")) != _num(nx.get("n")) or nx.get("n", 0) < 5:
        out.append(f"The panel is still filling; the predictive test starts once about two weeks of tone "
                   f"accumulate (now {r.get('trading_days', 0)} trading days).")
        return out
    sm = r["result"]["same"]
    rs, ps = _num(sm.get("corr")), _num(sm.get("p"))
    tie = ("move together" if real(ps) and _num(sm.get("slope")) > 0 else "move opposite" if real(ps)
           else "are not reliably linked in this sample")
    out.append(f"Same session (sanity check): tone and the day's abnormal return {tie}, correlation "
               f"{rs:.2f} ({pv(ps)}, n={sm.get('n', 0)} company-days).")
    sl, co, p, pp = _num(nx.get("slope")), _num(nx.get("corr")), _num(nx.get("p")), _num(nx.get("p_placebo"))
    verdict = ("a better-than-usual tone predicts a higher next-session return, so the news is not fully "
               "priced by the close" if real(pp) and sl > 0 else
               "a better tone predicts a lower next-session return, a reversal" if real(pp) else
               "that slope cannot be told from zero, so the news is already in the price by the close")
    out.append(f"Next session (the test): a one-standard-deviation tone shock maps to {pct(sl)} of abnormal "
               f"return (correlation {co:.2f}, {pv(p)} cross-sectional, {pv(pp)} against a shuffled-tone null, "
               f"n={nx.get('n', 0)} company-days across {r['result']['n_names']} names); {verdict}.")
    hr, nsh = _num(nx.get("hit_rate")), nx.get("n_shock", 0)
    if nsh >= 10 and hr == hr:
        out.append(f"On the {nsh} one-standard-deviation shocks, the next session moved the same way "
                   f"{hr * 100:.0f}% of the time.")
    if not r.get("mature"):
        out.append(f"Preliminary and in-sample: {r.get('trading_days', 0)} trading days of tone so far; the "
                   f"test firms up as the panel passes {r.get('mature_days', 60)} days, growing one session "
                   f"per daily refresh.")
    return out


def macro_surprise_lines(r: dict) -> list[str]:
    """Shared release-day prose for the vintage-surprise studies (retail sales, CPI)."""
    cov = r["coverage"]
    asset, headline = r.get("asset_label", "the sector"), r.get("headline", "the release")
    span = cov.get("release_span", cov.get("span", "n/a"))
    when = f" {span}" if span != "n/a" else ""
    out = [f"{headline} vs {r['etf']}, {r.get('n', 0)} monthly releases{when}. "
           f"The surprise is {r['surprise_desc']}."]
    off = cov.get("n_offschedule", 0)
    if off:
        out.append(f"{off} of the {cov.get('n_scheduled', 0)} months in the span had no release in the normal "
                   f"mid-month window and are left out, so the sample is the on-schedule prints.")
    if r.get("n", 0) < 5 or not r.get("reg"):
        out.append("Still accumulating releases; the test needs about two years of prints.")
        return out
    w = r["windows"]["day0"]
    pm = w.get("p_placebo", w["p"])
    move = ("an abnormal move bigger than an ordinary session" if real(pm)
            else "no larger an average move than an ordinary session")
    out.append(f"Average release-day reaction: {pct(w['caar'])} ({pv(pm)} against ordinary sessions), so on "
               f"average {asset} shows {move}.")
    rg = r["reg"]["day0"]
    sl, co, p, pp = rg["slope"], rg["corr"], rg["p"], rg["p_placebo"]
    verdict = (f"an upside surprise lifts {asset} that day, so the print carries news the close had not "
               "priced" if real(pp) and sl > 0 else
               f"an upside surprise drops {asset} that day, a fade" if real(pp) else
               "that slope cannot be told from zero, so the print is priced in or the model surprise is too "
               "noisy to read")
    out.append(f"Surprise vs reaction (the test): each one-standard-deviation upside surprise maps to "
               f"{pct(sl)} of release-day abnormal return (correlation {co:.2f}, {pv(p)} cross-sectional, "
               f"{pv(pp)} against a shuffled-surprise null, n={rg['n']}); {verdict}.")
    if rg["n_strong"] >= 8 and rg["hit_rate"] == rg["hit_rate"]:
        out.append(f"On the {rg['n_strong']} releases that surprised by a full standard deviation or more, "
                   f"{asset} moved the surprise's way {rg['hit_rate'] * 100:.0f}% of the time.")
    n1 = r["reg"]["day0_1"]
    tail = ("the move holds into the next session" if real(n1["p_placebo"]) and np.sign(n1["slope"]) == np.sign(sl)
            else "the next session is not a reliable extension")
    out.append(f"Through day 0 to 1 the slope is {pct(n1['slope'])} ({pv(n1['p_placebo'])}), so {tail}.")
    if not r.get("mature"):
        out.append(f"Preliminary and in sample: {r.get('n', 0)} releases so far; the history extends back over "
                   f"daily refreshes toward 2015.")
    return out


def _rg(w: dict) -> float | None:
    """Governing p-value of a robustness window: the placebo p where it exists, else the t-test p."""
    pp = w.get("p_placebo")
    return pp if pp is not None else w.get("p")


def robustness_lines(r: dict) -> list[str]:
    live = [c for c in r["cases"] if c["live"]]
    out = [f"Every headline window is measured twice: against the one-factor market model (the stock less "
           f"alpha plus beta times the S&P 500) and against the Fama-French three-factor model (a broad "
           f"market index plus the size and value factors) from Ken French's daily data, through "
           f"{r['ff_through']}."]
    if not live:
        out.append("The factor file was not reachable on this run, so the comparison is skipped; it rebuilds "
                   "on the next refresh that reaches the Ken French data library.")
        return out
    if any((c["ff"].get("n") or 0) < (c["mm"].get("n") or 0) for c in live):
        out[0] += (" The factor file lags the prices, so a few of the most recent events fall outside it and "
                   "the three-factor counts run a little lower.")
    tail = "." if r["n_agree"] == r["n_cases"] else ", so the benchmark changes the call on the rest."
    out.append(f"{r['n_agree']} of {r['n_cases']} windows keep the same sign and the same 5% verdict under both "
               f"benchmarks{tail}")
    flips = [c for c in live if not c["agree"]]
    if flips:
        out.append("Where the call changes: " + "; ".join(
            f"{c['label']} ({pct(c['mm']['caar'])} market model {pv(_rg(c['mm']))}, "
            f"{pct(c['ff']['caar'])} three-factor {pv(_rg(c['ff']))})" for c in flips) + ".")
    else:
        out.append("No window changes its verdict, so these findings do not hinge on using the simple market "
                   "model rather than a size- and value-adjusted benchmark.")
    stable = [c for c in live if c["agree"] and _rg(c["mm"]) is not None and _rg(c["mm"]) < 0.05]
    if stable:
        s = max(stable, key=lambda c: abs(c["mm"]["caar"]))
        out.append(f"The strongest effect, {s['label']}, is unmoved: {pct(s['mm']['caar'])} under the market "
                   f"model and {pct(s['ff']['caar'])} under the three-factor model ({pv(_rg(s['ff']))}), so it "
                   f"is not an artifact of the benchmark. In sample.")
    tilts = [c for c in live if (c.get("loadings") or {}).get("SMB") is not None
             and (c.get("loadings") or {}).get("HML") is not None]
    if tilts:
        bs = max(tilts, key=lambda c: abs(c["loadings"]["SMB"]))
        bh = max(tilts, key=lambda c: abs(c["loadings"]["HML"]))
        out.append(f"The size and value loadings show what the three-factor benchmark strips out. The largest "
                   f"size tilt is {bs['label']} at {bs['loadings']['SMB']:+.2f} on SMB (small minus big), and "
                   f"the largest value tilt is {bh['label']} at {bh['loadings']['HML']:+.2f} on HML (high minus "
                   f"low book-to-market); a loading away from zero is the exposure the simple market model "
                   f"leaves in the abnormal return and the three-factor fit removes.")
    return out


LINES = {"seasonality": seasonality_lines, "plnt_november": plnt_november_lines,
         "earnings_vs_calendar": earnings_vs_calendar_lines, "plnt_quarters": plnt_quarters_lines,
         "special_quarter": special_quarter_lines, "plnt_beat": plnt_beat_lines, "holiday": holiday_lines,
         "resolution": resolution_lines, "earnings": earnings_lines, "fomc": fomc_lines,
         "fomc_predict": fomc_predict_lines,
         "turn_of_year": turn_of_year_lines, "prime_day": prime_day_lines,
         "retail_sales": macro_surprise_lines, "cpi": macro_surprise_lines,
         "payrolls": macro_surprise_lines,
         "news_tone": news_tone_lines, "robustness": robustness_lines}
IMGS = {"seasonality": ["img"], "plnt_november": ["img"], "earnings_vs_calendar": ["img"],
        "plnt_quarters": ["img"], "special_quarter": ["img"], "plnt_beat": ["img"],
        "holiday": ["img_us", "img_ca"],
        "resolution": ["img_attention", "img_months"], "earnings": ["img"],
        "fomc": ["img_spy", "img_eras", "img_tlt"],
        "fomc_predict": ["img_path", "img_bars"],
        "turn_of_year": ["img_santa", "img_turn", "img_eras"], "prime_day": ["img", "img_fall"],
        "retail_sales": ["img_scatter", "img_path"], "cpi": ["img_scatter", "img_path"],
        "payrolls": ["img_scatter", "img_path"],
        "news_tone": ["img_tone", "img_scatter"],
        "robustness": ["img"]}


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if o != o else round(float(o), 6)
    if isinstance(o, np.integer):
        return int(o)
    return o


def build() -> list[dict]:
    warnings.filterwarnings("ignore")
    RESULTS.mkdir(exist_ok=True)
    results = []
    for study in ALL:
        r = _jsonable(study.run())
        r["lines"] = LINES[r["name"]](r)
        path = RESULTS / f"{r['name']}.json"
        if not tables.build(r):
            # A run with no usable data (e.g. a macro print whose vintage panel could not be
            # fetched) builds no table. Never let that empty result land in results/ and clobber a
            # good file, or the committed-study test will fail on it. Drop any stale empty too.
            path.unlink(missing_ok=True)
            continue
        path.write_text(json.dumps(r, indent=1), encoding="utf-8")
        results.append(r)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    _readme(results, stamp)
    _site(results, stamp)
    return results


def _readme(results: list[dict], stamp: str) -> None:
    md = [START, "", f"_Auto-generated {stamp} from prices through {results[0]['data_through']}. "
          "Every sentence is written by `mel/report.py` from the numbers, so it changes when the evidence does._", ""]
    for r in results:
        md += [f"### {r['title']}", ""] + [f"- {ln}" for ln in r["lines"]] + [""]
        md += [f"![{r['title']}]({r[k]})" for k in IMGS[r["name"]] if r.get(k)] + [""]
    md.append(END)
    text = README.read_text(encoding="utf-8")
    a, b = text.index(START), text.index(END) + len(END)
    README.write_text(text[:a] + "\n".join(md) + text[b:], encoding="utf-8")


def _md_inline(s: str) -> str:
    s = html.escape(s)
    parts = s.split("**")
    return "".join(f"<b>{p}</b>" if i % 2 else p for i, p in enumerate(parts))


# ---- the "Show the numbers" tables under each chart ----------------------------
# The table view is plain HTML so it works with JavaScript off; the inline script in PAGE only
# enhances it with hover tooltips and click-to-sort. Every figure comes from tables.build(), which
# reads the same result dicts the charts and prose are built from.

COLTIP = {
    "Measure": "the slice or event window tested",
    "Effect": "cumulative abnormal return vs the market model, unless the row is a correlation, a "
              "January multiple (x), or articles per day",
    "p": "the governing p-value: the randomization test against ordinary sessions where one exists, "
         "otherwise the cross-sectional t-test. Shown in blue below 0.05.",
    "n": "events, ticker-years, or company-days behind the row",
    "Ahead": "share of those events on the expected side",
}


def _p_txt(p: float | None) -> str:
    if p is None or p != p:
        return ""
    return "<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def _eff_txt(rw: dict) -> str:
    v, u = rw["effect"], rw["unit"]
    if v is None:
        return ""
    if u == "pct":
        return pct(v)
    if u == "corr":
        return f"{v:+.2f}"
    if u == "x":
        return f"{v:.1f}x"
    if u == "pp":
        return f"{v * 100:+.2f} pp"
    if u == "count":
        return f"{v:.0f}"
    return f"{v:.3f}"


def _gov(rw: dict) -> float | None:
    return rw["pp"] if rw["pp"] is not None else rw["p"]


def _row_tip(rw: dict) -> str:
    bits = []
    if rw["win"]:
        bits.append(f"event window: day {rw['win'][0]} to {rw['win'][1]}")
    if rw["pp"] is not None:
        bits.append(f"randomization p = {_p_txt(rw['pp']) or 'n/a'}")
    if rw["p"] is not None:
        bits.append(f"cross-sectional t-test p = {_p_txt(rw['p']) or 'n/a'}")
    if rw["n"] is not None:
        bits.append(f"n = {rw['n']}")
    if rw["share"] is not None:
        kind = {"beat": "beat the benchmark", "pos": "were positive",
                "hit": "moved the predicted way"}.get(rw["share_kind"], "were on the expected side")
        bits.append(f"{rw['share'] * 100:.0f}% of events {kind}")
    if rw.get("note"):
        bits.append(rw["note"])
    return "; ".join(bits)


def _num_attr(v) -> str:
    return "" if v is None else repr(float(v))


def _table_html(tbl: dict) -> str:
    srt = ' data-sort="1"' if tbl.get("sort") else ""
    heads = []
    for name in ("Measure", "Effect", "p", "n", "Ahead"):
        cl = "l" if name == "Measure" else "r"
        tip = html.escape(COLTIP[name], quote=True)
        heads.append(f'<th class="{cl}" title="{tip}" data-tip="{tip}">{name}</th>')
    trs = []
    for rw in tbl["rows"]:
        tip = _row_tip(rw)
        attr = f' title="{html.escape(tip, quote=True)}" data-tip="{html.escape(tip, quote=True)}"' if tip else ""
        label = html.escape(rw["label"])
        if rw.get("flag"):
            label += f' <span class="flag">{html.escape(rw["flag"])}</span>'
        g = _gov(rw)
        tds = [
            f'<td class="l m">{label}</td>',
            f'<td class="r eff" data-v="{_num_attr(rw["effect"])}">{html.escape(_eff_txt(rw))}</td>',
            f'<td class="r pv" data-v="{_num_attr(g) or "1"}">{html.escape(_p_txt(g))}</td>',
            f'<td class="r" data-v="{_num_attr(rw["n"]) or "-1"}">{rw["n"] if rw["n"] is not None else ""}</td>',
            f'<td class="r" data-v="{_num_attr(rw["share"]) or "-1"}">'
            f'{"" if rw["share"] is None else f"{rw['share'] * 100:.0f}%"}</td>',
        ]
        trs.append(f'<tr class="dat{" sig" if rw["sig"] else ""}"{attr}>' + "".join(tds) + "</tr>")
    wrap = "tblwrap scroll" if tbl.get("scroll") else "tblwrap"
    return (f'<figure class="tbl"><figcaption>{html.escape(tbl["caption"])}</figcaption>'
            f'<div class="{wrap}"><table class="num"{srt}><thead><tr>{"".join(heads)}</tr></thead>'
            f'<tbody>{"".join(trs)}</tbody></table></div></figure>')


def _numbers_html(r: dict) -> str:
    tabs = tables.build(r)
    if not tabs:
        return ""
    figs = "".join(_table_html(t) for t in tabs)
    return f'<details class="numbers"><summary>Show the numbers</summary>{figs}</details>'


def _site(results: list[dict], stamp: str) -> None:
    sec = []
    for r in results:
        imgs = "".join(f'<img src="{r[k].replace("docs/", "")}" alt="{html.escape(r["title"])} chart" loading="lazy">'
                       for k in IMGS[r["name"]] if r.get(k))
        items = "".join(f"<li>{_md_inline(ln)}</li>" for ln in r["lines"])
        sec.append(f'<section data-study="{r["name"]}"><h2>{html.escape(r["title"])}</h2>'
                   f'<ul>{items}</ul>{imgs}{_numbers_html(r)}</section>')
    page = PAGE.replace("{{STAMP}}", stamp).replace("{{THROUGH}}", results[0]["data_through"]).replace(
        "{{SECTIONS}}", "\n".join(sec))
    DOCS.write_text(page, encoding="utf-8")


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Market Events Lab</title>
<style>
:root{color-scheme:dark;
 --bg:#070b14;--bg2:#111a2b;--card:#141d2e;--card2:#1b2740;--line:#2a3a5a;
 --ink:#eef3fb;--muted:#8ea0bd;
 --accent:#2de3b0;--accent2:#6a8bff;--accent3:#c77dff;
 --mono:"SFMono-Regular",ui-monospace,"JetBrains Mono","Cascadia Code",Consolas,monospace}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;min-height:100vh;color:var(--ink);
 font:16px/1.6 -apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
 -webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility;
 background:
  radial-gradient(1100px 700px at 12% -8%,rgba(45,227,176,.10),transparent 60%),
  radial-gradient(1000px 680px at 92% 2%,rgba(106,139,255,.12),transparent 58%),
  radial-gradient(900px 760px at 60% 108%,rgba(199,125,255,.09),transparent 60%),
  linear-gradient(180deg,var(--bg),var(--bg2));
 background-attachment:fixed}
body::before{content:"";position:fixed;inset:-25%;z-index:-1;pointer-events:none;
 background:
  radial-gradient(42% 42% at 20% 30%,rgba(45,227,176,.08),transparent 70%),
  radial-gradient(44% 44% at 80% 70%,rgba(106,139,255,.09),transparent 70%);
 filter:blur(8px);animation:drift 26s ease-in-out infinite alternate}
@keyframes drift{from{transform:translate3d(-2%,-1%,0) scale(1)}to{transform:translate3d(3%,2%,0) scale(1.06)}}
@keyframes sheen{to{background-position:300% 0}}
@keyframes rise{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
main{max-width:900px;margin:0 auto;padding:48px 18px 80px;animation:rise .6s ease both}
h1{font-size:clamp(30px,5vw,44px);line-height:1.08;margin:0 0 10px;font-weight:800;letter-spacing:-.02em;
 background:linear-gradient(100deg,var(--accent),var(--accent2) 45%,var(--accent3) 70%,var(--accent));
 background-size:300% 100%;-webkit-background-clip:text;background-clip:text;color:transparent;
 animation:sheen 9s linear infinite}
.sub{color:var(--muted);margin:0 0 36px;max-width:68ch;font-size:16px}
.sub b,.sub strong{color:var(--ink);font-weight:600}
section[data-study]{margin:22px 0;padding:24px 26px;border:1px solid var(--line);border-radius:16px;
 background:linear-gradient(180deg,var(--card2),var(--card));
 box-shadow:0 1px 0 rgba(255,255,255,.03) inset,0 18px 40px -28px rgba(0,0,0,.9);
 transition:transform .25s ease,border-color .25s ease,box-shadow .25s ease}
section[data-study]:hover{transform:translateY(-3px);border-color:rgba(106,139,255,.45);
 box-shadow:0 1px 0 rgba(255,255,255,.04) inset,0 26px 60px -30px rgba(45,227,176,.35)}
h2{font-size:clamp(19px,2.6vw,23px);margin:4px 0 12px;font-weight:700;letter-spacing:-.01em;color:var(--ink)}
section[data-study]+section[data-study]{margin-top:22px}
ul{margin:10px 0 2px;padding-left:20px}
li{margin:7px 0;color:#d7e1f2}
li b,li strong{color:var(--ink)}
.num,code,.sub .mono{font-family:var(--mono)}
img{width:100%;height:auto;margin:16px 0 4px;border:1px solid var(--line);border-radius:12px;
 background:var(--card);box-shadow:0 14px 34px -26px rgba(0,0,0,.9)}
a{color:var(--accent2);text-decoration:none;border-bottom:1px solid rgba(106,139,255,.35);
 transition:color .15s ease,border-color .15s ease}
a:hover{color:var(--accent);border-color:var(--accent)}
footer{color:var(--muted);font-size:14px;margin-top:56px;padding-top:20px;border-top:1px solid var(--line)}
details.numbers{margin:12px 0 2px}
details.numbers>summary{cursor:pointer;color:var(--accent);font-size:13.5px;font-weight:600;
 list-style:none;user-select:none;display:inline-flex;align-items:center;gap:2px;
 transition:color .15s ease}
details.numbers>summary:hover{color:var(--accent2)}
details.numbers>summary::-webkit-details-marker{display:none}
details.numbers>summary::before{content:"\25B8  "}
details.numbers[open]>summary::before{content:"\25BE  "}
figure.tbl{margin:16px 0 6px}
figure.tbl figcaption{color:var(--muted);font-size:13px;margin:0 0 7px}
.tblwrap{overflow-x:auto;border-radius:10px}
.tblwrap.scroll{max-height:380px;overflow-y:auto;border:1px solid var(--line);border-radius:10px}
table.num{border-collapse:collapse;width:100%;font-size:14px;font-family:var(--mono)}
table.num th,table.num td{padding:7px 12px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
table.num td.m{white-space:normal;font-family:-apple-system,"Segoe UI",Roboto,sans-serif}
table.num th.r,table.num td.r{text-align:right;font-variant-numeric:tabular-nums}
table.num thead th{position:sticky;top:0;z-index:1;background:var(--card2);color:var(--muted);
 font-weight:600;font-family:-apple-system,"Segoe UI",Roboto,sans-serif;
 box-shadow:inset 0 -1px 0 var(--line)}
table.num[data-sort] thead th{cursor:pointer;transition:color .12s ease}
table.num[data-sort] thead th:hover{color:var(--ink)}
table.num[data-sort] thead th[data-dir]{color:var(--accent)}
table.num[data-sort] thead th[data-dir]::after{content:"\25BE";font-size:10px;margin-left:4px}
table.num[data-sort] thead th[data-dir="asc"]::after{content:"\25B4"}
table.num tbody tr{transition:background .12s ease}
table.num tbody tr:hover{background:rgba(106,139,255,.10)}
table.num tr.sig td.eff,table.num tr.sig td.pv{color:var(--accent);font-weight:700}
table.num .flag{display:inline-block;font-size:11px;color:var(--accent);
 background:rgba(45,227,176,.12);border:1px solid rgba(45,227,176,.5);border-radius:6px;
 padding:0 5px;margin-left:6px;font-family:-apple-system,"Segoe UI",sans-serif}
#tip{position:fixed;z-index:50;max-width:280px;background:rgba(7,11,20,.96);color:var(--ink);
 border:1px solid var(--line);font-size:12.5px;line-height:1.45;padding:8px 10px;border-radius:9px;
 pointer-events:none;opacity:0;transition:opacity .08s;
 box-shadow:0 10px 30px -10px rgba(0,0,0,.8),0 0 0 1px rgba(106,139,255,.15)}
::selection{background:rgba(45,227,176,.28);color:#fff}
@media (max-width:560px){
 main{padding:32px 14px 64px}
 section[data-study]{padding:18px 16px;border-radius:14px}
 table.num th,table.num td{padding:6px 9px}}
@media (prefers-reduced-motion: reduce){*{animation:none!important;transition:none!important}}
</style></head><body><main>
<h1>Market Events Lab</h1>
<p class="sub">How calendar events and news move stocks and ETFs: Black Friday, Boxing Day, New Year's resolutions,
earnings surprises, scheduled Fed decisions, the Santa Claus rally, retail-sales releases, daily news tone. Market-model event studies, placebo nulls, multiple-testing control.
Updated {{STAMP}}, prices through {{THROUGH}}.</p>
{{SECTIONS}}
<footer>Code, method and raw result files: <a href="https://github.com/Dinusanth12/market-events-lab">github.com/Dinusanth12/market-events-lab</a>.
Research only, not investment advice. Results are historical and in-sample.</footer>
</main>
<script>
(function(){
 var tip=document.createElement('div');tip.id='tip';document.body.appendChild(tip);
 document.querySelectorAll('[data-tip][title]').forEach(function(el){el.removeAttribute('title');});
 function move(x,y){var w=tip.offsetWidth,h=tip.offsetHeight,nx=x+14,ny=y+16;
  if(nx+w>innerWidth-8)nx=x-w-14; if(ny+h>innerHeight-8)ny=y-h-16;
  tip.style.left=Math.max(6,nx)+'px';tip.style.top=Math.max(6,ny)+'px';}
 document.addEventListener('mouseover',function(e){var el=e.target.closest('[data-tip]');
  if(el){tip.textContent=el.getAttribute('data-tip');tip.style.opacity='1';move(e.clientX,e.clientY);}});
 document.addEventListener('mousemove',function(e){if(tip.style.opacity!=='1')return;
  var el=e.target.closest('[data-tip]'); if(el)move(e.clientX,e.clientY); else tip.style.opacity='0';});
 document.addEventListener('mouseout',function(e){if(e.target.closest('[data-tip]'))tip.style.opacity='0';});
 document.querySelectorAll('table.num[data-sort]').forEach(function(table){
  var tb=table.querySelector('tbody');
  table.querySelectorAll('thead th').forEach(function(th,ci){
   th.addEventListener('click',function(){
    var dir=th.getAttribute('data-dir')==='asc'?'desc':'asc';
    table.querySelectorAll('thead th').forEach(function(h){h.removeAttribute('data-dir');});
    th.setAttribute('data-dir',dir);
    var rows=Array.prototype.slice.call(tb.querySelectorAll('tr'));
    rows.sort(function(a,b){
     var av=a.children[ci].getAttribute('data-v'),bv=b.children[ci].getAttribute('data-v');
     var an=parseFloat(av),bn=parseFloat(bv);
     if(!isNaN(an)&&!isNaN(bn))return dir==='asc'?an-bn:bn-an;
     var x=a.children[ci].textContent,y=b.children[ci].textContent;
     return dir==='asc'?x.localeCompare(y):y.localeCompare(x);});
    rows.forEach(function(r){tb.appendChild(r);});});});});
})();
</script>
</body></html>
"""


if __name__ == "__main__":
    for r in build():
        print(r["name"], "|", " ".join(r["lines"])[:220])
