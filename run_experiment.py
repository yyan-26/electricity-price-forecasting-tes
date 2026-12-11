"""End-to-end experiment: walk-forward forecasting benchmark + TES MPC backtest.

    python run_experiment.py --data data/RTP.xlsx            # full run (~15 min, CPU)
    python run_experiment.py --data data/RTP.xlsx --reuse    # reuse cached base forecasts

Protocol
  * Task: at every hour t, forecast p[t+1..t+24] (rolling origin, 4,344 test origins).
  * Expanding-window walk-forward, models re-trained at the start of each month.
  * Aug-Oct 2023 = validation (model / controller selection, QRA warm-up).
  * Nov 2023 - Apr 2024 = held-out test, reported below. Never used for fitting.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

from epf import metrics as M
from epf import tes
from epf.backtest import TEST_MONTHS, VAL_MONTHS, walk_forward
from epf.data import build_rolling_features, load_hourly
from epf.ensemble import online_conformal, qra_walk_forward
from epf.lstm import QuantileLSTM
from epf.models import LEAR, QUANTILES, GBMQuantile, Naive
from epf.transforms import AsinhScaler

BASE = {
    "Persistence": lambda: Naive("persistence"),
    "Seasonal naive (24h)": lambda: Naive("seasonal"),
    "Weekly naive (168h)": lambda: Naive("weekly"),
    "7-day same-hour mean": lambda: Naive("week_mean"),
    "LEAR (LASSO-AR)": lambda: LEAR(),
    "Original quantile LSTM": lambda: QuantileLSTM(),
    "LightGBM quantile": lambda: GBMQuantile(),
}
QRA_COMPONENTS = ["Persistence", "Seasonal naive (24h)", "7-day same-hour mean",
                  "LEAR (LASSO-AR)", "LightGBM quantile"]
PROPOSED = "Proposed: QRA ensemble + online conformal"
STORM = ("2024-01-15", "2024-01-24")   # Winter-storm window, reported separately
CONFORMAL_GAMMA = 0.02
DISPATCH_FORECASTER = "LightGBM quantile"  # selected on Aug-Oct validation


def main(a):
    os.makedirs(a.out, exist_ok=True)
    hourly = load_hourly(a.data)
    D = build_rolling_features(hourly)
    idx = D["index"]
    cache = os.path.join(a.out, "base_forecasts.pkl")

    # ---------------- 1. base models, walk-forward over val + test -----------
    if a.reuse and os.path.exists(cache):
        R = pickle.load(open(cache, "rb"))
    else:
        print("Walk-forward training of base models ...")
        R = {n: walk_forward(D, f, VAL_MONTHS + TEST_MONTHS, name=n) for n, f in BASE.items()}
        pickle.dump(R, open(cache, "wb"))
    rows = R["Seasonal naive (24h)"]["rows"]
    assert all((r["rows"] == rows).all() for r in R.values())
    t_org = idx[D["origin"][rows]]
    t_tgt = idx[D["origin"][rows] + D["k"][rows]]

    # ---------------- 2. QRA combination + online conformal -------------------
    print("QRA combination (per horizon, expanding OOS calibration) ...")
    Q, qra_w = qra_walk_forward(D, R, QRA_COMPONENTS, TEST_MONTHS, rows)
    te = np.where(t_org >= pd.Timestamp(TEST_MONTHS[0]))[0]
    sc = AsinhScaler().fit(D["y"][rows][t_tgt < pd.Timestamp(TEST_MONTHS[0])])
    Qc_te = online_conformal(D, rows[te], Q[te], gamma=CONFORMAL_GAMMA, scaler=sc)

    # ---------------- 3. forecast evaluation on the test period --------------
    y = D["y"][rows[te]]
    k = D["k"][rows[te]]
    org = t_org[te]
    F = {n: (R[n]["point"][te], R[n]["quant"][te]) for n in BASE}
    F["QRA ensemble (no conformal)"] = (Q[te, 1], Q[te])
    F[PROPOSED] = (Qc_te[:, 1], Qc_te)
    naive = F["Seasonal naive (24h)"][0]
    storm = (org >= STORM[0]) & (org < STORM[1])
    day = org.normalize()

    def daily(err):
        return pd.Series(err).groupby(day).mean().values

    rows_out = []
    for n, (p, q) in F.items():
        rows_out.append({
            "model": n,
            "MAE": M.mae(y, p), "RMSE": M.rmse(y, p), "sMAPE_%": M.smape(y, p),
            "rMAE": M.rmae(y, p, naive),
            "pinball_avg": M.mean_pinball(y, q, QUANTILES),
            "PI80_coverage_%": M.coverage(y, q[:, 0], q[:, -1]),
            "PI80_median_width": float(np.median(q[:, -1] - q[:, 0])),
            "MAE_ex_storm": M.mae(y[~storm], p[~storm]),
            "sMAPE_ex_storm_%": M.smape(y[~storm], p[~storm]),
            "MAE_h1": M.mae(y[k == 1], p[k == 1]),
            "MAE_h24": M.mae(y[k == 24], p[k == 24]),
        })
    tab = pd.DataFrame(rows_out).set_index("model")
    tab.round(4).to_csv(os.path.join(a.out, "forecast_metrics_test.csv"))

    prop_p = F[PROPOSED][0]
    dm = {}
    for n in BASE:
        e_b, e_p = np.abs(y - F[n][0]), np.abs(y - prop_p)
        dm[n] = {"p_MAE_all": M.dm_test(daily(e_b), daily(e_p)),
                 "p_MAE_ex_storm": M.dm_test(daily(e_b)[~np.isin(np.unique(day), np.unique(day[storm]))],
                                             daily(e_p)[~np.isin(np.unique(day), np.unique(day[storm]))])}
    pd.DataFrame(dm).T.round(5).to_csv(os.path.join(a.out, "dm_tests.csv"))

    mon = org.to_period("M").astype(str)
    monthly = pd.DataFrame({n: pd.Series(np.abs(y - p)).groupby(mon).mean().values
                            for n, (p, _) in F.items()}, index=sorted(set(mon))).T
    monthly.round(4).to_csv(os.path.join(a.out, "monthly_mae.csv"))
    hz = pd.DataFrame({n: pd.Series(np.abs(y - p)).groupby(k).mean() for n, (p, _) in F.items()})
    hz.round(4).to_csv(os.path.join(a.out, "mae_by_horizon.csv"))

    # coverage sensitivity to the conformal step size
    sens = {}
    for g in [0.0, 0.01, 0.02, 0.05]:
        Qg = online_conformal(D, rows[te], Q[te], gamma=g, scaler=sc)
        sens[g] = dict(coverage=M.coverage(y, Qg[:, 0], Qg[:, -1]),
                       pinball=M.mean_pinball(y, Qg, QUANTILES))

    # ---------------- 4. TES: receding-horizon MPC backtest -------------------
    print("TES MPC backtests ...")
    tes_res = {}
    for label, a0, a1 in [("validation_Aug-Oct2023", VAL_MONTHS[0], TEST_MONTHS[0]),
                          ("test_Nov2023-Apr2024", TEST_MONTHS[0], "2100-01-01")]:
        sel = np.where((t_org >= pd.Timestamp(a0)) & (t_org < pd.Timestamp(a1)))[0]
        assert (D["k"][rows[sel]].reshape(-1, 24) == np.arange(1, 25)).all()
        oo = D["origin"][rows[sel]].reshape(-1, 24)[:, 0]
        hrs = oo + 1
        actual, hidx = D["p"][hrs], idx[hrs]
        dem = tes.cooling_demand(hidx, seed=0)
        fc = {n: R[n]["point"][sel].reshape(-1, 24) for n in BASE}
        if label.startswith("test"):
            fc[PROPOSED] = Qc_te[:, 1].reshape(-1, 24)
        fc["Perfect foresight (oracle)"] = np.stack([D["p"][o + 1:o + 25] for o in oo])
        base_cost = tes.no_tes_cost(actual, dem)
        out = {"No TES": base_cost,
               "Rule-based TOU schedule": tes.rule_based(actual, dem, hidx)["cost"]}
        traj = {}
        for n, f in fc.items():
            r = tes.simulate_mpc(actual, f, dem, hours=hidx.hour.values)
            out["MPC + " + n] = r["cost"]
            traj[n] = r
        orc = base_cost - out["MPC + Perfect foresight (oracle)"]
        tes_res[label] = {n: {"cost_usd": c / 100, "saving_%": (base_cost - c) / base_cost * 100,
                              "oracle_capture_%": (base_cost - c) / orc * 100}
                          for n, c in out.items()}
        if label.startswith("test"):
            storm_h = (hidx >= STORM[0]) & (hidx < STORM[1])
            traj["Rule-based TOU schedule"] = tes.rule_based(actual, dem, hidx)
            b = actual[~storm_h] @ (dem[~storm_h] / tes.TESParams().cop)
            sav = {n: b - actual[~storm_h] @ r["elec"][~storm_h] for n, r in traj.items()}
            o_ = sav["Perfect foresight (oracle)"]
            tes_res["test_ex_storm"] = {n: {"saving_%": v / b * 100, "oracle_capture_%": v / o_ * 100}
                                        for n, v in sav.items()}
            tes_traj = dict(hidx=hidx, actual=actual, dem=dem, traj=traj)
    json.dump(tes_res, open(os.path.join(a.out, "tes_results.json"), "w"), indent=2)

    summary = dict(n_test_origins=int(len(te) // 24), n_test_forecasts=int(len(te)),
                   test_period=f"{TEST_MONTHS[0]} .. 2024-04-30", conformal_sensitivity=sens,
                   qra_components=QRA_COMPONENTS)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2, default=str)
    pickle.dump(dict(y=y, k=k, org=org, F=F, tes=tes_traj), open(os.path.join(a.out, "eval_cache.pkl"), "wb"))

    pd.set_option("display.width", 220)
    print("\n=== Forecast accuracy, test Nov-2023..Apr-2024 ===")
    print(tab[["MAE", "RMSE", "sMAPE_%", "rMAE", "pinball_avg", "PI80_coverage_%",
               "MAE_ex_storm", "MAE_h1", "MAE_h24"]].round(3).to_string())
    print("\n=== DM test p-values (H1: proposed more accurate) ===")
    print(pd.DataFrame(dm).T.round(4).to_string())
    print("\n=== Monthly MAE ===")
    print(monthly.round(3).to_string())
    print("\n=== Conformal sensitivity ===", sens)
    print("\n=== TES ===")
    for lab, d in tes_res.items():
        print(lab)
        for n, v in d.items():
            print("   ", n, {kk: round(vv, 2) for kk, vv in v.items()} if isinstance(v, dict) else round(v, 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/RTP.xlsx")
    ap.add_argument("--out", default="results")
    ap.add_argument("--reuse", action="store_true")
    main(ap.parse_args())
