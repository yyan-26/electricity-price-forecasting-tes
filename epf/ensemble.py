"""Second-stage forecast combination and online interval calibration.

1) QRA (Quantile Regression Averaging, Nowotarski & Weron 2015): for every
   horizon k, linear quantile regressions of the target on the component point
   forecasts, all in asinh space. Fitted only on *out-of-sample* component
   forecasts from earlier walk-forward months (expanding window), so the
   combination weights are themselves never fitted on test data.
2) Online conformal calibration (quantile tracking, Angelopoulos et al. 2023):
   the P10-P90 band is widened/narrowed after every realised price so the
   long-run miss rate tracks the 20% target, even under regime shifts.
   Updates respect the forecast delay: an error for horizon k is only used
   k hours after the forecast was issued.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor

from .models import QUANTILES
from .transforms import AsinhScaler


def qra_walk_forward(D, R, comps, months, rows):
    """R[c]['point'] aligned with `rows` (OOS forecasts from earlier walk-forward)."""
    idx = D["index"]
    to = idx[D["origin"][rows]]
    tt = idx[D["origin"][rows] + D["k"][rows]]
    y, k = D["y"][rows], D["k"][rows]
    F = np.column_stack([R[c]["point"] for c in comps])
    Q = np.full((len(rows), len(QUANTILES)), np.nan)
    weights = {}
    for m in months:
        s = pd.Timestamp(m); e = s + pd.offsets.MonthBegin(1)
        cal = np.where(tt < s)[0]
        te = np.where((to >= s) & (to < e))[0]
        sc = AsinhScaler().fit(y[cal])
        Z, zy = sc.transform(F), sc.transform(y)
        for kk in range(1, 25):
            c, t = cal[k[cal] == kk], te[k[te] == kk]
            qs = []
            for qi, q in enumerate(QUANTILES):
                qr = QuantileRegressor(quantile=q, alpha=0.0, solver="highs").fit(Z[c], zy[c])
                qs.append(qr.predict(Z[t]))
                if q == 0.5:
                    weights[(m, kk)] = np.r_[qr.intercept_, qr.coef_]
            Q[t] = sc.inverse(np.sort(np.column_stack(qs), 1))
    return Q, weights


def online_conformal(D, rows, Q, target_miss=0.20, gamma=0.05, scaler=None):
    """Adjust Q[:,0] and Q[:,-1] online. Rows must be sorted origin-major."""
    sc = scaler
    k = D["k"][rows]; y = D["y"][rows]
    Z = sc.transform(Q)
    zy = sc.transform(y)
    out = Z.copy()
    for kk in range(1, 25):
        ii = np.where(k == kk)[0]           # consecutive hourly origins
        theta = 0.0
        miss = np.zeros(len(ii))
        for j, r in enumerate(ii):
            if j - kk >= 0:   # outcome of the forecast issued kk hours ago is now observed
                theta += gamma * (miss[j - kk] - target_miss)
            lo = min(Z[r, 0] - theta, Z[r, 1])
            hi = max(Z[r, -1] + theta, Z[r, 1])
            out[r, 0], out[r, -1] = lo, hi
            miss[j] = float(zy[r] < lo or zy[r] > hi)   # used only from step j+kk on
    return sc.inverse(out)
