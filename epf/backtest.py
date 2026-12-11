"""Expanding-window walk-forward backtest with monthly re-training.

For test month m, a model is trained on every (origin, horizon) row whose
*target* hour lies strictly before the first hour of m, then predicts every
origin inside m. Nothing from month m (or later) is ever seen in training."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

VAL_MONTHS = ["2023-08-01", "2023-09-01", "2023-10-01"]  # model selection only
TEST_MONTHS = ["2023-11-01", "2023-12-01", "2024-01-01",
               "2024-02-01", "2024-03-01", "2024-04-01"]


def folds(D, months):
    idx = D["index"]
    t_origin = idx[D["origin"]]
    t_target = idx[D["origin"] + D["k"]]
    for m in months:
        start = pd.Timestamp(m)
        end = start + pd.offsets.MonthBegin(1)
        train = np.where(t_target < start)[0]
        test = np.where((t_origin >= start) & (t_origin < end))[0]
        yield m, train, test


def walk_forward(D, make_model, months, verbose=True, name=""):
    rows, pts, qs = [], [], []
    t0 = time.time()
    for m, tr, te in folds(D, months):
        model = make_model().fit(D, tr)
        p, q = model.predict(D, te)
        rows.append(te); pts.append(p); qs.append(q)
    rows = np.concatenate(rows)
    if verbose:
        print(f"  {name:<22s} done in {time.time() - t0:6.1f}s")
    return dict(rows=rows, point=np.concatenate(pts), quant=np.concatenate(qs))
