from dataclasses import dataclass
from typing import Optional, Tuple

import matplotlib
import numpy as np
from scipy.optimize import linprog

matplotlib.use("Agg")
import matplotlib.pyplot as plt

@dataclass
class TESParams:
    capacity_kwh: float = 7_000.0
    charge_rate_kw: float = 500.0
    discharge_rate_kw: float = 500.0
    charge_efficiency: float = 0.92
    cop: float = 3.0
    soc_min_frac: float = 0.10
    soc_max_frac: float = 0.95
    soc_init_frac: float = 0.50
    soc_final_min_frac: float = 0.10

def synthetic_cooling_demand(n_hours: int = 24, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    hours = np.arange(n_hours)
    bump = 60.0 * np.sin(np.pi * (hours - 6) / 12) * ((hours >= 8) & (hours <= 20))
    return np.clip(420.0 + bump + rng.normal(0, 10, n_hours), 300.0, 600.0)

def _naive_cost(demand: np.ndarray, prices: np.ndarray, p: TESParams) -> float:
    SOC_MAX = p.capacity_kwh * p.soc_max_frac
    SOC_MIN = p.capacity_kwh * p.soc_min_frac
    soc = p.capacity_kwh * p.soc_init_frac
    night = set(list(range(0, 7)) + list(range(22, 24)))
    peak  = set(range(9, 22))
    charge = np.zeros(24)
    discharge = np.zeros(24)
    for t in range(24):
        if t in night:
            ch = min(p.charge_rate_kw, max(0.0, (SOC_MAX - soc) / p.charge_efficiency))
            charge[t] = ch
            soc += p.charge_efficiency * ch
        elif t in peak:
            dis = min(p.discharge_rate_kw, demand[t], max(0.0, soc - SOC_MIN))
            discharge[t] = dis
            soc -= dis
    elec = (demand - discharge + charge) / p.cop
    return float(np.dot(prices, elec))

def _solve_lp(prices: np.ndarray, demand: np.ndarray, p: TESParams) -> Optional[dict]:
    T = 24
    SOC_MAX       = p.capacity_kwh * p.soc_max_frac
    SOC_MIN       = p.capacity_kwh * p.soc_min_frac
    SOC_INIT      = p.capacity_kwh * p.soc_init_frac
    SOC_FINAL_MIN = p.capacity_kwh * p.soc_final_min_frac
    pe = prices / p.cop

    c = np.zeros(T + T + T + 1)
    c[0:T]   =  pe
    c[T:2*T] = -pe

    bounds = (
        [(0.0, p.charge_rate_kw)] * T
        + [(0.0, min(p.discharge_rate_kw, float(d))) for d in demand]
        + [(SOC_MIN, SOC_MAX)] * (T + 1)
    )

    A_eq = np.zeros((T + 1, T + T + T + 1))
    b_eq = np.zeros(T + 1)
    A_eq[0, 2 * T] = 1.0
    b_eq[0] = SOC_INIT
    for t in range(T):
        row = t + 1
        A_eq[row, t]              = -p.charge_efficiency
        A_eq[row, T + t]          =  1.0
        A_eq[row, 2 * T + t]      = -1.0
        A_eq[row, 2 * T + t + 1]  =  1.0

    A_ub = np.zeros((1, T + T + T + 1))
    A_ub[0, 2 * T + T] = -1.0
    b_ub = np.array([-SOC_FINAL_MIN])

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs")
    if not res.success:
        return None

    charge    = res.x[0:T]
    discharge = res.x[T:2*T]
    soc       = res.x[2*T:2*T+25]
    elec_opt  = (demand - discharge + charge) / p.cop
    elec_base = demand / p.cop
    cost_opt  = float(np.dot(prices, elec_opt))
    cost_base = float(np.dot(prices, elec_base))
    cost_naive = _naive_cost(demand, prices, p)

    return {
        "charge": charge, "discharge": discharge, "soc": soc,
        "demand": demand, "prices": prices,
        "elec_opt": elec_opt, "elec_base": elec_base,
        "cost_optimized":      cost_opt,
        "cost_baseline":       cost_base,
        "cost_naive":          cost_naive,
        "savings_vs_baseline": cost_base - cost_opt,
        "savings_vs_naive":    cost_naive - cost_opt,
        "savings_pct":         (cost_base - cost_opt) / cost_base * 100,
        "params": p,
    }

def optimize_tes_all_windows(
    preds_all: np.ndarray,
    params: Optional[TESParams] = None,
    seed: int = 0,
) -> dict:
    if params is None:
        params = TESParams()

    savings, base_costs, naive_costs, opt_costs = [], [], [], []
    for i in range(len(preds_all)):
        demand = synthetic_cooling_demand(seed=seed + i)
        r = _solve_lp(preds_all[i, :, 1], demand, params)
        if r is None:
            continue
        savings.append(r["savings_vs_baseline"])
        base_costs.append(r["cost_baseline"])
        naive_costs.append(r["cost_naive"])
        opt_costs.append(r["cost_optimized"])

    savings_arr = np.array(savings)

    mean_prices = preds_all[:, :, 1].mean(axis=0)
    mean_demand = synthetic_cooling_demand(seed=seed)
    mean_res = _solve_lp(mean_prices, mean_demand, params)

    return {
        "mean_day": mean_res,
        "all_savings": savings_arr,
        "aggregate": {
            "n_windows":             len(savings_arr),
            "mean_savings_cents":    float(savings_arr.mean()),
            "mean_savings_pct":      float(savings_arr.mean() / np.mean(base_costs) * 100),
            "mean_cost_baseline":    float(np.mean(base_costs)),
            "mean_cost_naive":       float(np.mean(naive_costs)),
            "mean_cost_optimized":   float(np.mean(opt_costs)),
            "mean_savings_vs_naive": float(np.mean(naive_costs) - np.mean(opt_costs)),
            "pct_lp_beats_naive":    float((np.array(opt_costs) < np.array(naive_costs)).mean() * 100),
        },
    }

def print_tes_summary(multi: dict) -> None:
    agg = multi["aggregate"]
    md  = multi["mean_day"]
    p   = md["params"]
    print("\n=== TES Optimization Results ===")
    print(f"  Windows evaluated:          {agg['n_windows']}")
    print(f"  Mean cost — no TES:       {agg['mean_cost_baseline']:>10.2f} ¢/day")
    print(f"  Mean cost — naive:        {agg['mean_cost_naive']:>10.2f} ¢/day")
    print(f"  Mean cost — LP optimized: {agg['mean_cost_optimized']:>10.2f} ¢/day")
    print(f"  Mean savings vs no-TES:   {agg['mean_savings_cents']:>10.2f} ¢/day"
          f"  ({agg['mean_savings_pct']:.1f}%)")
    print(f"  Mean savings vs naive:    {agg['mean_savings_vs_naive']:>10.2f} ¢/day")
    print(f"  LP beats naive:           {agg['pct_lp_beats_naive']:.0f}% of days")
    print(f"\n  TES capacity:    {p.capacity_kwh:,.0f} kWh thermal  |  COP: {p.cop:.1f}")
    print(f"  Charge rate:     {p.charge_rate_kw:.0f} kW  |  Efficiency: {p.charge_efficiency:.2f}")


def plot_tes_results(multi: dict, out_path: str = "tes_dispatch.png") -> None:
    md  = multi["mean_day"]
    agg = multi["aggregate"]
    hours = np.arange(24)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle("TES Optimal Dispatch — LP with P50 Price Forecast (mean over test set)", fontsize=12)

    ax = axes[0]
    ax.step(hours, md["prices"], where="post", color="darkorange",
            linewidth=1.6, label="Price (¢/kWh)", zorder=3)
    ax.set_ylabel("Price (¢/kWh)", color="darkorange")
    ax.tick_params(axis="y", labelcolor="darkorange")
    ax2 = ax.twinx()
    ax2.bar(hours - 0.2, md["charge"],    0.38, color="steelblue", alpha=0.75, label="Charge (kW th)")
    ax2.bar(hours + 0.2, md["discharge"], 0.38, color="tomato",    alpha=0.75, label="Discharge (kW th)")
    ax2.plot(hours, md["soc"][:-1], "k--", linewidth=1.4, label="SoC (kWh th)")
    ax2.axhline(md["params"].capacity_kwh * md["params"].soc_max_frac,
                color="gray", linewidth=0.7, linestyle=":")
    ax2.axhline(md["params"].capacity_kwh * md["params"].soc_min_frac,
                color="gray", linewidth=0.7, linestyle=":")
    ax2.set_ylabel("kW thermal / kWh thermal")
    lines1, lbl1 = ax.get_legend_handles_labels()
    lines2, lbl2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, lbl1 + lbl2, fontsize=7, loc="upper right")
    ax.set_title("Mean-Day Schedule: Price + Charge/Discharge + SoC")
    ax.set_xlabel("Hour of Day")
    ax.set_xlim(-0.5, 23.5); ax.set_xticks(range(0, 24, 3))
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(hours, md["elec_base"], "k-",  linewidth=1.6, label="No TES")
    ax.plot(hours, md["elec_opt"],  "b--", linewidth=1.6, label="LP Optimized")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Electrical Draw (kW)")
    ax.set_title(
        f"Electrical Load — Mean Day\n"
        f"Savings {md['savings_vs_baseline']:.0f}¢ ({md['savings_pct']:.1f}%) vs No-TES"
    )
    ax.legend(fontsize=9)
    ax.set_xlim(-0.5, 23.5); ax.set_xticks(range(0, 24, 3))
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    labels = ["No TES", "Naive\nSchedule", "LP\nOptimized"]
    costs  = [agg["mean_cost_baseline"], agg["mean_cost_naive"], agg["mean_cost_optimized"]]
    colors = ["dimgray", "seagreen", "steelblue"]
    bars = ax.bar(labels, costs, color=colors, alpha=0.85)
    for bar, val in zip(bars, costs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(costs) * 0.005,
                f"{val:.0f}¢", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Mean Daily Cost (¢)")
    ax.set_title(
        f"Mean Daily Cost ({agg['n_windows']} test windows)\n"
        f"LP saves {agg['mean_savings_pct']:.1f}% vs No-TES  |  "
        f"beats naive {agg['pct_lp_beats_naive']:.0f}% of days"
    )
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  TES dispatch figure saved → {out_path}")
