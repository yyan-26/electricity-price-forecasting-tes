"""Forecasting models for the rolling-origin 24h-ahead task.

Interface:  model.fit(D, rows) -> self ;  model.predict(D, rows) -> (point, quant)
    D    : dict from data.build_rolling_features
    rows : integer row indices into D["X"]
    point: (n,) median / point forecast,  quant: (n, n_q) quantiles QUANTILES
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler

from .data import PRICE_COLS, SCALE_COLS, WEATHER_COLS
from .transforms import AsinhScaler

QUANTILES = (0.1, 0.5, 0.9)


def _col(D, name):
    return D["cols"].index(name)


def _per_k_resid_quantiles(res, k, q=QUANTILES):
    return {kk: np.quantile(res[k == kk], q) for kk in range(1, 25)}


# --------------------------------------------------------------------------
class Naive:
    """persistence = p_t ; seasonal = p_{t+k-24} ; weekly = p_{t+k-168} ;
    week_mean = mean of the same hour over the last 7 days.
    Probabilistic version: point + empirical per-horizon residual quantiles."""
    COL = dict(persistence="p_t", seasonal="p_tgt_24", weekly="p_tgt_168",
               week_mean="p_tgt_wkmean")

    def __init__(self, kind):
        self.kind = kind

    def _pt(self, D, rows):
        return D["X"][rows, _col(D, self.COL[self.kind])].astype(float)

    def fit(self, D, rows):
        self.rq = _per_k_resid_quantiles(D["y"][rows] - self._pt(D, rows), D["k"][rows])
        return self

    def predict(self, D, rows):
        pt = self._pt(D, rows)
        off = np.stack([self.rq[k] for k in D["k"][rows]])
        return pt, pt[:, None] + off


# --------------------------------------------------------------------------
def _transform_X(D, rows, sc, cols):
    X = D["X"][rows][:, [D["cols"].index(c) for c in cols]].astype(float).copy()
    for j, c in enumerate(cols):
        if c in PRICE_COLS:
            X[:, j] = sc.transform(X[:, j])
        elif c in SCALE_COLS:
            X[:, j] = np.arcsinh(X[:, j] / sc.mad)
    return X


class LEAR:
    """LASSO-estimated AR model (Lago et al. 2021 benchmark) adapted to rolling
    origins: one L1-regularised linear model per horizon k on asinh-transformed
    prices, with hour-of-target and day-of-week dummies. Penalty chosen by CV."""

    def __init__(self, use_weather=True):
        self.use_weather = use_weather

    def _design(self, D, rows):
        base = [c for c in D["cols"] if c in PRICE_COLS or c in SCALE_COLS
                or (self.use_weather and c in WEATHER_COLS)]
        X = _transform_X(D, rows, self.sc, base)
        h = D["X"][rows, _col(D, "hour_tgt")].astype(int)
        dow = D["X"][rows, _col(D, "dow_tgt")].astype(int)
        return np.hstack([X, np.eye(24)[h], np.eye(7)[dow]])

    def fit(self, D, rows):
        self.sc = AsinhScaler().fit(D["y"][rows])
        X = self._design(D, rows)
        self.xs = StandardScaler().fit(X)
        X = self.xs.transform(X)
        z = self.sc.transform(D["y"][rows])
        k = D["k"][rows]
        self.models, res = {}, np.empty_like(z)
        for kk in range(1, 25):
            m = k == kk
            self.models[kk] = LassoCV(alphas=30, cv=5, max_iter=3000, n_jobs=2).fit(X[m], z[m])
            res[m] = z[m] - self.models[kk].predict(X[m])
        self.rq = _per_k_resid_quantiles(res, k)
        return self

    def predict(self, D, rows):
        X = self.xs.transform(self._design(D, rows))
        k = D["k"][rows]
        z = np.empty(len(rows))
        for kk in range(1, 25):
            m = k == kk
            z[m] = self.models[kk].predict(X[m])
        off = np.stack([self.rq[kk] for kk in k])
        return self.sc.inverse(z), self.sc.inverse(z[:, None] + off)


# --------------------------------------------------------------------------
class GBMQuantile:
    """Proposed model: one global LightGBM per quantile across all 24 horizons
    (horizon is a feature), trained with pinball loss on asinh-transformed
    prices. Quantiles are invariant to the monotone transform, so inverting
    the predicted quantiles gives price quantiles directly."""

    def __init__(self, quantiles=QUANTILES, use_weather=True, anchor=True, params=None, seed=0):
        self.quantiles = tuple(quantiles)
        self.anchor = anchor
        self.use_weather = use_weather
        self.params = dict(n_estimators=500, learning_rate=0.05, num_leaves=31,
                           min_child_samples=100, subsample=0.7, subsample_freq=1,
                           colsample_bytree=0.7, reg_lambda=1.0, verbose=-1,
                           n_jobs=2, random_state=seed)
        if params:
            self.params.update(params)

    def _cols(self, D):
        return [c for c in D["cols"] if self.use_weather or c not in WEATHER_COLS]

    def _XA(self, D, rows):
        cols = self._cols(D)
        X = _transform_X(D, rows, self.sc, cols)
        a = X[:, cols.index("p_t")].copy()          # anchor = last observed price
        if self.anchor:
            for j, c in enumerate(cols):            # price inputs relative to anchor
                if c in PRICE_COLS and c != "p_t":
                    X[:, j] -= a
        return X, (a if self.anchor else 0.0)

    def fit(self, D, rows):
        import lightgbm as lgb
        self.sc = AsinhScaler().fit(D["y"][rows])
        X, a = self._XA(D, rows)
        z = self.sc.transform(D["y"][rows]) - a     # learn the move away from p_t
        self.models = [lgb.LGBMRegressor(objective="quantile", alpha=q, **self.params).fit(X, z)
                       for q in self.quantiles]
        return self

    def predict(self, D, rows):
        X, a = self._XA(D, rows)
        Z = np.sort(np.stack([m.predict(X) for m in self.models], -1), -1)
        Q = self.sc.inverse(Z + np.asarray(a).reshape(-1, 1))
        return Q[:, self.quantiles.index(0.5)], Q


# --------------------------------------------------------------------------
class HybridLEARGBM:
    """Two-stage hybrid: LEAR captures the (extrapolating) linear AR structure,
    then a LightGBM quantile model learns non-linear corrections on the LEAR
    residuals in asinh space. LEAR in-sample fits are produced with K-fold
    cross-fitting so the GBM sees honest (out-of-fold) residuals."""

    def __init__(self, quantiles=QUANTILES, n_splits=4, params=None, seed=0, use_weather=True):
        self.quantiles = tuple(quantiles)
        self.n_splits, self.seed, self.use_weather = n_splits, seed, use_weather
        self.params = dict(n_estimators=400, learning_rate=0.03, num_leaves=15,
                           min_child_samples=200, subsample=0.7, subsample_freq=1,
                           colsample_bytree=0.7, reg_lambda=5.0, verbose=-1,
                           n_jobs=2, random_state=seed)
        if params:
            self.params.update(params)

    def _gbm_X(self, D, rows, zl):
        cols = [c for c in D["cols"] if self.use_weather or c not in WEATHER_COLS]
        X = _transform_X(D, rows, self.sc, cols)
        return np.column_stack([X, zl])

    def fit(self, D, rows):
        import lightgbm as lgb
        self.sc = AsinhScaler().fit(D["y"][rows])
        z = self.sc.transform(D["y"][rows])
        # out-of-fold LEAR predictions (contiguous time blocks)
        zl = np.empty(len(rows))
        blocks = np.array_split(np.arange(len(rows)), self.n_splits)
        for b in blocks:
            mask = np.ones(len(rows), bool); mask[b] = False
            m = LEAR(self.use_weather).fit(D, rows[mask])
            zl[b] = m.sc.transform(m.predict(D, rows[b])[0])
            zl[b] = self.sc.transform(m.sc.inverse(zl[b]))
        self.lear = LEAR(self.use_weather).fit(D, rows)
        X = self._gbm_X(D, rows, zl)
        r = z - zl
        self.models = [lgb.LGBMRegressor(objective="quantile", alpha=q, **self.params).fit(X, r)
                       for q in self.quantiles]
        return self

    def predict(self, D, rows):
        zl = self.sc.transform(self.lear.predict(D, rows)[0])
        X = self._gbm_X(D, rows, zl)
        R = np.sort(np.stack([m.predict(X) for m in self.models], -1), -1)
        Q = self.sc.inverse(zl[:, None] + R)
        return Q[:, self.quantiles.index(0.5)], Q
