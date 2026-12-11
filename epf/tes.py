"""Thermal-energy-storage (TES) dispatch for data-centre cooling.

Receding-horizon MPC: at every hour t the controller solves a 24h linear
program using the *forecast* prices for t+1..t+24, executes only the first
hour, then re-plans with the next forecast. Realised cost is always computed
with the *actual* prices (the original project scored the schedule on its own
forecast prices, which overstates savings).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class TESParams:
    capacity_kwh: float = 7_000.0      # thermal
    charge_rate_kw: float = 500.0
    discharge_rate_kw: float = 500.0
    charge_efficiency: float = 0.92
    cop: float = 3.0
    soc_min_frac: float = 0.10
    soc_max_frac: float = 0.95
    soc_init_frac: float = 0.50
    soc_terminal_frac: float = 0.50    # end-of-window SoC target for every 24h plan


def cooling_demand(index, seed=0):
    """Synthetic data-centre cooling load (kW thermal), same shape as the
    original project: 420 kW base + daytime bump + noise. Assumed known."""
    rng = np.random.default_rng(seed)
    h = index.hour.values
    bump = 60.0 * np.sin(np.pi * (h - 6) / 12) * ((h >= 8) & (h <= 20))
    return np.clip(420.0 + bump + rng.normal(0, 10, len(h)), 300.0, 600.0)


def _lp_first_action(prices, demand, soc0, p: TESParams, anchor_idx=None):
    """Solve the 24h LP; return (charge, discharge) for the first hour.
    anchor_idx: position of the next midnight inside the window. The SoC
    target is enforced there (a fixed daily checkpoint) instead of only at the
    end of the sliding window; otherwise a receding-horizon controller can keep
    postponing the re-charge forever and run empty into a price spike."""
    T = len(prices)
    smin, smax = p.capacity_kwh * p.soc_min_frac, p.capacity_kwh * p.soc_max_frac
    s_term = p.capacity_kwh * p.soc_terminal_frac
    pe = prices / p.cop
    nv = 3 * T + 1
    c = np.zeros(nv); c[:T] = pe; c[T:2 * T] = -pe
    bounds = ([(0, p.charge_rate_kw)] * T
              + [(0, min(p.discharge_rate_kw, d)) for d in demand]
              + [(smin, smax)] * (T + 1))
    A = np.zeros((T + 1, nv)); b = np.zeros(T + 1)
    A[0, 2 * T] = 1; b[0] = soc0
    for t in range(T):
        A[t + 1, t] = -p.charge_efficiency
        A[t + 1, T + t] = 1
        A[t + 1, 2 * T + t] = -1
        A[t + 1, 2 * T + t + 1] = 1
    j = T if anchor_idx is None else anchor_idx
    reach = soc0 + j * p.charge_rate_kw * p.charge_efficiency
    Aub = np.zeros((1, nv)); Aub[0, 2 * T + j] = -1
    r = linprog(c, A_ub=Aub, b_ub=[-min(s_term, reach)],
                A_eq=A, b_eq=b, bounds=bounds, method="highs")
    if not r.success:
        return 0.0, 0.0
    return r.x[0], r.x[T]


def simulate_mpc(actual, forecasts, demand, p: TESParams = TESParams(), hours=None,
                 daily_anchor=True):
    """actual: (N,) realised prices for hours 1..N of the simulation.
    forecasts: (N, 24) where row i is the forecast issued at the end of hour
    i-1 for hours i..i+23 (i.e. issued before hour i is known).
    Returns realised total cost and per-hour trajectories."""
    N = len(actual)
    soc = p.capacity_kwh * p.soc_init_frac
    ch = np.zeros(N); dis = np.zeros(N); socs = np.zeros(N + 1); socs[0] = soc
    for i in range(N):
        H = min(24, N - i)
        f = forecasts[i, :H]
        anchor = None
        if daily_anchor and hours is not None:
            # SoC index j = state after j hours; midnight checkpoint = start of hour 0
            hh = hours[i:i + H]
            mids = np.where(hh == 0)[0]
            anchor = int(mids[0]) if len(mids) and mids[0] > 0 else None
        c, d = _lp_first_action(f, demand[i:i + H], soc, p, anchor)
        d = min(d, demand[i], soc - p.capacity_kwh * p.soc_min_frac + 1e-9)
        ch[i], dis[i] = c, max(d, 0.0)
        soc = soc + p.charge_efficiency * ch[i] - dis[i]
        socs[i + 1] = soc
    elec = (demand - dis + ch) / p.cop
    return dict(cost=float(actual @ elec), elec=elec, charge=ch, discharge=dis, soc=socs)


def no_tes_cost(actual, demand, p: TESParams = TESParams()):
    return float(actual @ (demand / p.cop))


def rule_based(actual, demand, index, p: TESParams = TESParams()):
    """Fixed time-of-use schedule from the original repo: charge 22:00-06:59,
    discharge 09:00-21:59."""
    smin, smax = p.capacity_kwh * p.soc_min_frac, p.capacity_kwh * p.soc_max_frac
    soc = p.capacity_kwh * p.soc_init_frac
    ch = np.zeros(len(actual)); dis = np.zeros(len(actual))
    for i, h in enumerate(index.hour):
        if h >= 22 or h <= 6:
            ch[i] = min(p.charge_rate_kw, max(0.0, (smax - soc) / p.charge_efficiency))
            soc += p.charge_efficiency * ch[i]
        elif 9 <= h <= 21:
            dis[i] = min(p.discharge_rate_kw, demand[i], max(0.0, soc - smin))
            soc -= dis[i]
    elec = (demand - dis + ch) / p.cop
    return dict(cost=float(actual @ elec), elec=elec, charge=ch, discharge=dis)
