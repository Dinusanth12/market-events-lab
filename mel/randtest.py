"""Randomization test for an event-time return path (the generalization of the pre-FOMC drift).

Given one return series and a set of anchor dates, every event is lined up on an integer event-time
grid of `offsets` (day 0 is the first trading day on or after the anchor). The average cumulative
path is compared against a null built by dropping the same grid on random ordinary start positions
that do not overlap any event window, and each named sub-window is summed per event and scored with
a cross-sectional t-test plus an empirical p-value from that null.

This is the right null when there is no market model to difference against: an index is the market,
and a small-minus-large spread is already a difference of two indices, so an "abnormal return" would
be zero by construction. The randomization over ordinary sessions supplies the benchmark instead, so
a window has to beat an ordinary stretch of the same length, not merely come out positive.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dates import first_on_or_after
from .stats import empirical_p, tstat


def _cols(offsets: np.ndarray, w: tuple[int, int]) -> np.ndarray:
    return (offsets >= w[0]) & (offsets <= w[1])


def _event_matrix(r: np.ndarray, positions, offsets: np.ndarray) -> np.ndarray:
    """One row of returns across `offsets` for each position whose full window has data."""
    rows = []
    for p in positions:
        if p + offsets[0] >= 0 and p + offsets[-1] < len(r):
            seg = r[p + offsets]
            if not np.isnan(seg).any():
                rows.append(seg)
    return np.array(rows) if rows else np.empty((0, len(offsets)))


def path_test(returns: pd.Series, anchors: list, offsets, windows: dict[str, tuple[int, int]],
              draws: int = 4000, seed: int = 11, ban: list | None = None) -> dict:
    """Event-time return path around each anchor date, with a randomization null from ordinary windows.

    `ban` is the set of dates whose windows are kept out of the null pool; it defaults to the anchors
    themselves. An era sub-sample passes the full date list here, so every era is tested against the
    same event-free pool of ordinary sessions and the only thing that changes between eras is which
    anchors are scored (the pre-FOMC era split relies on this)."""
    r = returns.to_numpy()
    idx = returns.index
    offs = np.array(sorted(offsets))
    ev_pos = [p for d in anchors if (p := first_on_or_after(idx, d)) is not None]
    mat = _event_matrix(r, ev_pos, offs)
    out = {"n": int(len(mat)), "path_days": [int(o) for o in offs], "caar_path": [],
           "other_mean": float("nan"), "windows": {}}
    ban_pos = ev_pos if ban is None else [p for d in ban if (p := first_on_or_after(idx, d)) is not None]
    banned = {p + o for p in ban_pos for o in range(int(offs[0]), int(offs[-1]) + 1)}
    pool = [p for p in range(max(0, -int(offs[0])), len(r) - int(offs[-1])) if p not in banned]
    null_mat = _event_matrix(r, pool, offs)
    if not len(mat) or not len(null_mat):
        return out
    out["caar_path"] = np.cumsum(mat.mean(axis=0)).tolist()
    if offs[0] <= 0 <= offs[-1]:
        out["other_mean"] = float(null_mat[:, _cols(offs, (0, 0))].mean())
    rng = np.random.default_rng(seed)
    pick = null_mat[rng.integers(0, len(null_mat), size=(draws, len(mat)))]   # draws x n x offsets
    sims_path = np.cumsum(pick.mean(axis=1), axis=1)
    out["placebo_band"] = {"lo": np.quantile(sims_path, 0.05, axis=0).tolist(),
                           "hi": np.quantile(sims_path, 0.95, axis=0).tolist()}
    for name, w in windows.items():
        obs = mat[:, _cols(offs, w)].sum(axis=1)
        sims = pick[:, :, _cols(offs, w)].sum(axis=2).mean(axis=1)
        t, p = tstat(obs)
        out["windows"][name] = {"window": list(w), "mean": float(obs.mean()), "t": t, "p": p,
                                "p_placebo": empirical_p(float(obs.mean()), sims),
                                "placebo_mean": float(sims.mean()), "n": int(len(obs)),
                                "beat_share": float((obs > 0).mean())}
    return out
