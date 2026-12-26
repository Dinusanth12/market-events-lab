"""Market-model event study (MacKinlay 1997), with a placebo null instead of trusting normality.

For each event (ticker, date):
  day 0     = first trading day on or after the date
  fit       = OLS of the stock's log return on the market's over trading days [-250, -30]
  AR_t      = r_t - (alpha + beta * m_t) for every day in the path window
  CAR[a,b]  = sum of AR over days a..b
Across events: CAAR (mean CAR), a cross-sectional t-test, the Boehmer-Musumeci-Poulsen t on
standardized CARs (robust to event-induced variance), a sign test, a bootstrap CI, and an
empirical p-value from the same statistic computed on random non-event days ("placebo").
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dates import first_on_or_after
from .stats import bootstrap_ci, empirical_p, sign_test, tstat

EST = (-250, -30)
MIN_EST = 120


def log_returns(px: pd.DataFrame) -> pd.DataFrame:
    """Per-column log returns on each ticker's own trading days (so a foreign holiday is not a gap day)."""
    return px.apply(lambda s: np.log(s.dropna()).diff())


def _fit(ri: np.ndarray, rm: np.ndarray):
    ok = ~(np.isnan(ri) | np.isnan(rm))
    if ok.sum() < MIN_EST:
        return None
    x, y = rm[ok], ri[ok]
    beta = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    alpha = y.mean() - beta * x.mean()
    sigma = (y - alpha - beta * x).std(ddof=2)
    return alpha, beta, sigma


def abnormal_path(rets: pd.DataFrame, market: str, ticker: str, pos: int, path: tuple[int, int]):
    """AR for days path[0]..path[1] around index position `pos`, or None if the data can't support it."""
    lo, hi = pos + EST[0], pos + EST[1]
    a, b = pos + path[0], pos + path[1]
    if lo < 1 or b >= len(rets) or a <= hi:
        return None
    ri, rm = rets[ticker].to_numpy(), rets[market].to_numpy()
    fit = _fit(ri[lo:hi + 1], rm[lo:hi + 1])
    if fit is None:
        return None
    alpha, beta, sigma = fit
    ar = ri[a:b + 1] - (alpha + beta * rm[a:b + 1])
    if np.isnan(ar).any() or sigma <= 0:
        return None
    return ar, sigma


def _window(path: tuple[int, int], w: tuple[int, int]) -> slice:
    return slice(w[0] - path[0], w[1] - path[0] + 1)


def aggregate(rows: list[dict], paths: list, windows: dict[str, tuple[int, int]], path: tuple[int, int],
              null_paths: np.ndarray | None = None, draws: int = 2000, seed: int = 11,
              extra: dict | None = None) -> dict:
    """Shared tail of a market-model or factor-model event study.

    Both engines build the same per-event inputs - a CAR row per event (`rows`), the event-time AR
    path per event (`paths`) and, where a placebo is run, an event-free null pool (`null_paths`) - and
    differ only in the regression that produces them. Everything downstream is identical: the result
    dict, the placebo band, and the per-window cross-sectional t, BMP t, sign test, bootstrap CI and
    empirical placebo p. Keeping it here, with the RNG created and drawn in one place, is what lets the
    two engines stay numerically identical. `extra` merges study-specific fields (the factor model's
    mean loadings) into the result after the common keys and before the placebo band.
    """
    table = pd.DataFrame(rows)
    out = {"n": len(rows), "windows": {}, "table": table,
           "path_days": list(range(path[0], path[1] + 1)),
           "caar_path": (np.cumsum(np.mean(paths, axis=0)).tolist() if paths else [])}
    if extra:
        out.update(extra)
    rng = np.random.default_rng(seed)
    pick = None
    if null_paths is not None and len(null_paths) and len(rows):
        pick = rng.integers(0, len(null_paths), size=(draws, len(rows)))
        sims_path = np.cumsum(null_paths[pick].mean(axis=1), axis=1)       # draws x path days
        out["placebo_band"] = {"lo": np.quantile(sims_path, 0.05, axis=0).tolist(),
                               "hi": np.quantile(sims_path, 0.95, axis=0).tolist()}
    for name, w in windows.items():
        if not rows:
            break
        car = table[f"car_{name}"].to_numpy()
        t_cs, p_cs = tstat(car)
        t_bmp, p_bmp = tstat(table[f"scar_{name}"].to_numpy())
        pos_share, p_sign = sign_test(car)
        lo, hi = bootstrap_ci(car)
        res = {"window": list(w), "caar": float(car.mean()), "t": t_cs, "p": p_cs, "t_bmp": t_bmp, "p_bmp": p_bmp,
               "positive_share": pos_share, "p_sign": p_sign, "ci90": [lo, hi]}
        if pick is not None:
            sims = null_paths[pick][:, :, _window(path, w)].sum(axis=2).mean(axis=1)
            res["p_placebo"] = empirical_p(float(car.mean()), sims)
            res["placebo_mean"] = float(sims.mean())
        out["windows"][name] = res
    return out


def run(px: pd.DataFrame, market: str, events: list[tuple[str, object]], windows: dict[str, tuple[int, int]],
        path: tuple[int, int] = (-10, 20), placebo_days: list | None = None, draws: int = 2000,
        seed: int = 11) -> dict:
    """Event study over `events`; every window must sit inside `path`."""
    rets = log_returns(px)
    rows, paths = [], []
    for tk, day in events:
        if tk not in rets.columns:
            continue
        idx = rets[tk].dropna().index.union(rets[market].dropna().index)
        sub = rets.loc[idx]
        pos = first_on_or_after(sub.index, day)
        if pos is None:
            continue
        got = abnormal_path(sub, market, tk, pos, path)
        if got is None:
            continue
        ar, sigma = got
        row = {"ticker": tk, "event": str(pd.Timestamp(day).date()), "day0": str(sub.index[pos].date())}
        for name, w in windows.items():
            seg = ar[_window(path, w)]
            row[f"car_{name}"] = float(seg.sum())
            row[f"scar_{name}"] = float(seg.sum() / (sigma * np.sqrt(len(seg))))
        rows.append(row)
        paths.append(ar)
    null_paths = _placebo_pool(rets, market, sorted({t for t, _ in events}), placebo_days, path) if placebo_days else None
    return aggregate(rows, paths, windows, path, null_paths, draws, seed)


def _placebo_pool(rets, market, tickers, days, path) -> np.ndarray:
    pool = []
    for tk in tickers:
        idx = rets[tk].dropna().index.union(rets[market].dropna().index)
        sub = rets.loc[idx]
        for d in days:
            pos = first_on_or_after(sub.index, d)
            if pos is None:
                continue
            got = abnormal_path(sub, market, tk, pos, path)
            if got is not None:
                pool.append(got[0])
    return np.array(pool)
