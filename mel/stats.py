"""Small, dependency-light statistics used across the studies."""
from __future__ import annotations

import numpy as np
from scipy import stats as st


def clean(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x[~np.isnan(x)]


def tstat(x) -> tuple[float, float]:
    """One-sample t-test of mean = 0. Returns (t, two-sided p); NaN when there is too little data."""
    x = clean(x)
    if len(x) < 3 or x.std(ddof=1) == 0:
        return float("nan"), float("nan")
    t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
    return float(t), float(2 * st.t.sf(abs(t), len(x) - 1))


def sign_test(x) -> tuple[float, float]:
    """Share of positive values and the binomial p-value against a coin flip."""
    x = clean(x)
    x = x[x != 0]
    if not len(x):
        return float("nan"), float("nan")
    k = int((x > 0).sum())
    return k / len(x), float(st.binomtest(k, len(x), 0.5).pvalue)


def bootstrap_ci(x, n: int = 5000, alpha: float = 0.10, seed: int = 7) -> tuple[float, float]:
    x = clean(x)
    if len(x) < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def bh(pvals, q: float = 0.10) -> list[bool]:
    """Benjamini-Hochberg: which tests survive at false discovery rate q. NaN p-values never pass."""
    p = np.asarray(pvals, dtype=float)
    valid = ~np.isnan(p)
    m = int(valid.sum())
    passed = np.zeros(len(p), dtype=bool)
    if not m:
        return passed.tolist()
    order = np.argsort(np.where(valid, p, np.inf))
    k = 0
    for rank, idx in enumerate(order[:m], start=1):
        if p[idx] <= q * rank / m:
            k = rank
    passed[order[:k]] = True
    return passed.tolist()


def empirical_p(observed: float, null: np.ndarray) -> float:
    """Two-sided p-value of `observed` against a simulated null distribution."""
    null = clean(null)
    if not len(null):
        return float("nan")
    lo = (null <= observed).mean()
    hi = (null >= observed).mean()
    return float(min(1.0, 2 * min(lo, hi)))
