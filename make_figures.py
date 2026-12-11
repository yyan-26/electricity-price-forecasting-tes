"""Figures for the README (run after run_experiment.py)."""
import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "results"
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
INK, INK2, GRID = "#1f1f1e", "#5f5e58", "#e4e3dd"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
PROP = "Proposed: QRA ensemble + online conformal"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.titleweight": "bold", "axes.titlesize": 11})

E = pickle.load(open(os.path.join(OUT, "eval_cache.pkl"), "rb"))
tab = pd.read_csv(os.path.join(OUT, "forecast_metrics_test.csv"), index_col=0)

# 1 ---- MAE by horizon (excluding the storm week so the curves are readable)
y, k, org, F = E["y"], E["k"], E["org"], E["F"]
storm = (org >= "2024-01-15") & (org < "2024-01-24")
show = ["Persistence", "Seasonal naive (24h)", "Original quantile LSTM",
        "LEAR (LASSO-AR)", "LightGBM quantile", PROP]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for c, n in zip(SERIES, show):
    m = pd.Series(np.abs(y - F[n][0])[~storm]).groupby(k[~storm]).mean()
    ax.plot(m.index, m.values, color=c, lw=2.6 if n == PROP else 1.8,
            label=n.replace("Proposed: ", "Proposed – "))
ax.set_xlabel("Forecast horizon (hours ahead)")
ax.set_ylabel("MAE (¢/kWh)")
ax.set_title("Test MAE by horizon (Nov 2023 – Apr 2024, storm week excluded)", loc="left")
ax.set_xticks([1, 6, 12, 18, 24]); ax.set_ylim(bottom=0)
ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "mae_by_horizon.png"), dpi=160); plt.close(fig)

# 2 ---- headline bars: rMAE and pinball
order = ["Weekly naive (168h)", "Seasonal naive (24h)", "7-day same-hour mean", "Persistence",
         "Original quantile LSTM", "LightGBM quantile", "LEAR (LASSO-AR)", PROP]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
for ax, col, title in [(axes[0], "MAE", "MAE (¢/kWh) – lower is better"),
                       (axes[1], "pinball_avg", "Avg. pinball loss P10/P50/P90")]:
    v = tab.loc[order, col].values
    colors = [SERIES[0] if n == PROP else "#b9b8b0" for n in order]
    ax.barh(range(len(order)), v, color=colors, height=0.62)
    for i, val in enumerate(v):
        ax.text(val, i, f" {val:.3f}", va="center", fontsize=8.5, color=INK)
    ax.set_title(title, loc="left"); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, v.max() * 1.18)
axes[0].set_yticks(range(len(order)))
axes[0].set_yticklabels([n.replace("Proposed: ", "Proposed – ") for n in order], fontsize=8.5)
fig.suptitle("Held-out test, 4,344 rolling 24h forecasts", x=0.01, ha="left", fontsize=10, color=INK2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "headline_metrics.png"), dpi=160); plt.close(fig)

# 3 ---- example: midnight-issued 24h forecasts with 80% band, one week in March
sel_days = pd.date_range("2024-03-04", periods=7, freq="D")
fig, ax = plt.subplots(figsize=(10, 3.8))
pP, qP = F[PROP]
first = True
for d in sel_days:
    m = org == d
    tt = d + pd.to_timedelta(k[m], "h")
    ax.fill_between(tt, qP[m, 0], qP[m, -1], color=SERIES[0], alpha=0.18, lw=0,
                    label="Proposed 80% interval" if first else None)
    ax.plot(tt, pP[m], color=SERIES[0], lw=1.8, label="Proposed P50" if first else None)
    ax.plot(tt, F["Seasonal naive (24h)"][0][m], color=SERIES[1], lw=1.2, ls="--",
            label="Seasonal naive" if first else None)
    ax.plot(tt, y[m], color=INK, lw=1.4, label="Actual" if first else None)
    first = False
ax.set_ylabel("Price (¢/kWh)")
ax.set_title("24h-ahead forecasts issued at 00:00 each day (4–10 Mar 2024)", loc="left")
ax.legend(frameon=False, ncol=4, fontsize=8.5, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "forecast_example.png"), dpi=160); plt.close(fig)

# 4 ---- TES savings
T = json.load(open(os.path.join(OUT, "tes_results.json")))
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
names = ["Rule-based TOU schedule", "MPC + Persistence", "MPC + Seasonal naive (24h)",
         "MPC + LEAR (LASSO-AR)", "MPC + Original quantile LSTM", "MPC + LightGBM quantile",
         "MPC + Perfect foresight (oracle)"]
for ax, lab, title in [(axes[0], "validation_Aug-Oct2023", "Validation Aug–Oct 2023 (heatwave)"),
                       (axes[1], "test_Nov2023-Apr2024", "Test Nov 2023 – Apr 2024")]:
    v = [T[lab][n]["saving_%"] for n in names]
    colors = [SERIES[0] if "LightGBM" in n else (INK2 if "oracle" in n else "#b9b8b0") for n in names]
    ax.barh(range(len(names)), v, color=colors, height=0.62)
    for i, val in enumerate(v):
        ax.text(max(val, 0), i, f" {val:.1f}%", va="center", fontsize=8.5, color=INK)
    ax.set_title(title, loc="left"); ax.grid(axis="y", visible=False)
    ax.axvline(0, color=INK2, lw=0.8); ax.set_xlim(min(0, min(v)) - 1, max(v) * 1.2)
    ax.set_xlabel("Cooling electricity cost saving vs. no storage (%)")
axes[0].set_yticks(range(len(names))); axes[0].set_yticklabels([n.replace("MPC + ", "MPC · ") for n in names], fontsize=8.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "tes_savings.png"), dpi=160); plt.close(fig)
print("figures written to", FIG)
