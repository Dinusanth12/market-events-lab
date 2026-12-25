"""Fama-French multi-factor event study.

The same event-time machinery as eventstudy.py, with the single market regressor replaced by a set of
factor series (the daily Fama-French market, size and value factors from the Ken French data library)
and the dependent variable the stock's return over the risk-free rate:

    r_i - rf = alpha + b . factors + e,   AR_t = (r_i - rf)_t - (alpha + b . factors_t)

It is kept beside eventstudy.py rather than folded into it so the one-factor market-model results stay
byte-for-byte unchanged; robustness.py runs both engines on the same events and windows and sets the
two abnormal returns side by side. Factors and returns are aligned on the intersection of their trading
days, so a factor file that lags the prices simply drops the most recent, not-yet-covered events.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dates import first_on_or_after
from .eventstudy import EST, MIN_EST, _window, log_returns
from .stats import bootstrap_ci, empirical_p, sign_test, tstat


def _fit(y: np.ndarray, F: np.ndarray):
    """OLS of excess return y on an intercept plus the factor columns of F; None on too little data."""
    ok = ~(np.isnan(y) | np.isnan(F).any(axis=1))
    if ok.sum() < MIN_EST:
        return None
    X = np.column_stack([np.ones(int(ok.sum())), F[ok]])
    coef, *_ = np.linalg.lstsq(X, y[ok], rcond=None)
    sigma = (y[ok] - X @ coef).std(ddof=X.shape[1])
    return coef, sigma


def abnormal_path(exret: np.ndarray, F: np.ndarray, pos: int, path: tuple[int, int]):
    """AR, residual sigma and the fit coefficients (intercept then one loading per factor column) for
    days path[0]..path[1] around index position `pos`, or None if the data can't support it."""
    lo, hi = pos + EST[0], pos + EST[1]
    a, b = pos + path[0], pos + path[1]
    if lo < 1 or b >= len(exret) or a <= hi:
        return None
    fit = _fit(exret[lo:hi + 1], F[lo:hi + 1])
    if fit is None:
        return None
    coef, sigma = fit
    X = np.column_stack([np.ones(b - a + 1), F[a:b + 1]])
    ar = exret[a:b + 1] - X @ coef
    if np.isnan(ar).any() or sigma <= 0:
        return None
    return ar, sigma, coef


def _align(ri: pd.Series, fac: pd.DataFrame, rf: pd.Series):
    """Stock excess return and the factor matrix on the days the stock, the factors and rf all cover."""
    idx = ri.dropna().index.intersection(fac.dropna().index).intersection(rf.dropna().index).sort_values()
    ex = (ri.reindex(idx) - rf.reindex(idx)).to_numpy()
    return idx, ex, fac.reindex(idx).to_numpy()


def run(px: pd.DataFrame, factors: pd.DataFrame, rf: pd.Series, events: list[tuple[str, object]],
        windows: dict[str, tuple[int, int]], path: tuple[int, int] = (-10, 20),
        placebo_days: list | None = None, draws: int = 2000, seed: int = 11) -> dict:
    """Factor-model event study over `events`; same output shape as eventstudy.run."""
    rets = log_returns(px)
    fac_names = list(factors.columns)
    aligned = {t: _align(rets[t], factors, rf) for t in {tk for tk, _ in events} if t in rets.columns}
    rows, paths, betas = [], [], []
    for tk, day in events:
        if tk not in aligned:
            continue
        idx, ex, F = aligned[tk]
        pos = first_on_or_after(idx, day)
        if pos is None:
            continue
        got = abnormal_path(ex, F, pos, path)
        if got is None:
            continue
        ar, sigma, coef = got
        betas.append(coef[1:])                                  # drop the intercept; one per factor
        row = {"ticker": tk, "event": str(pd.Timestamp(day).date()), "day0": str(idx[pos].date())}
        for name, w in windows.items():
            seg = ar[_window(path, w)]
            row[f"car_{name}"] = float(seg.sum())
            row[f"scar_{name}"] = float(seg.sum() / (sigma * np.sqrt(len(seg))))
        rows.append(row)
        paths.append(ar)
    table = pd.DataFrame(rows)
    out = {"n": len(rows), "windows": {}, "table": table,
           "path_days": list(range(path[0], path[1] + 1)),
           "caar_path": (np.cumsum(np.mean(paths, axis=0)).tolist() if paths else []),
           "loadings": ({name: float(b) for name, b in zip(fac_names, np.mean(betas, axis=0))}
                        if betas else {})}
    null_paths = _placebo_pool(aligned, placebo_days, path) if placebo_days else None
    rng = np.random.default_rng(seed)
    pick = None
    if null_paths is not None and len(null_paths) and len(rows):
        pick = rng.integers(0, len(null_paths), size=(draws, len(rows)))
        sims_path = np.cumsum(null_paths[pick].mean(axis=1), axis=1)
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
        res = {"window": list(w), "caar": float(car.mean()), "t": t_cs, "p": p_cs, "t_bmp": t_bmp,
               "p_bmp": p_bmp, "positive_share": pos_share, "p_sign": p_sign, "ci90": [lo, hi]}
        if pick is not None:
            sims = null_paths[pick][:, :, _window(path, w)].sum(axis=2).mean(axis=1)
            res["p_placebo"] = empirical_p(float(car.mean()), sims)
            res["placebo_mean"] = float(sims.mean())
        out["windows"][name] = res
    return out


def _placebo_pool(aligned: dict, days, path) -> np.ndarray:
    pool = []
    for idx, ex, F in aligned.values():
        for d in days:
            pos = first_on_or_after(idx, d)
            if pos is None:
                continue
            got = abnormal_path(ex, F, pos, path)
            if got is not None:
                pool.append(got[0])
    return np.array(pool)
