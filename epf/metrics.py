"""Point / probabilistic metrics and the Diebold-Mariano test (multivariate,
day-level loss differential as in Lago et al. 2021, Applied Energy)."""
from __future__ import annotations

import numpy as np
from scipy import stats


def mae(y, f):
    return float(np.mean(np.abs(y - f)))


def rmse(y, f):
    return float(np.sqrt(np.mean((y - f) ** 2)))


def smape(y, f):
    return float(np.mean(2 * np.abs(y - f) / (np.abs(y) + np.abs(f))) * 100)


def rmae(y, f, f_naive):
    """MAE relative to the seasonal-naive benchmark (<1 = better than naive)."""
    return mae(y, f) / mae(y, f_naive)


def pinball(y, q_pred, q):
    e = y - q_pred
    return float(np.mean(np.maximum(q * e, (q - 1) * e)))


def mean_pinball(y, Q, quantiles):
    """Q: (..., n_q). Average pinball over quantiles (~ CRPS approximation)."""
    return float(np.mean([pinball(y, Q[..., k], q) for k, q in enumerate(quantiles)]))


def coverage(y, lo, hi):
    return float(np.mean((y >= lo) & (y <= hi)) * 100)


def dm_test(loss_a, loss_b, max_lag=7):
    """One-sided Diebold-Mariano test, H1: model B has lower expected loss than A.
    loss_a/loss_b: per-day average losses (overlapping 24h forecasts make daily
    differentials autocorrelated, so a Newey-West HAC variance is used)."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d); dc = d - d.mean()
    var = dc @ dc / n
    for L in range(1, max_lag + 1):
        w = 1 - L / (max_lag + 1)
        var += 2 * w * (dc[L:] @ dc[:-L]) / n
    stat = d.mean() / np.sqrt(var / n)
    return float(1 - stats.norm.cdf(stat))
