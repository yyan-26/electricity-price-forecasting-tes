"""Data loading, cleaning and rolling-origin feature construction.

Forecasting task (same as the original project): at every hour t we issue a
24-step forecast for prices p[t+1], ..., p[t+24], using only information
observed up to and including hour t (prices and weather). No future weather.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRICE_COL = "Synthetic Pricing (cents/kWH)"
TEMP_COL = "Temp (degF)"
HUM_COL = "% Humidity"
WIND_COL = "Wind Speed (mph)"
H = 24  # forecast horizon


def wet_bulb_c(temp_f, rh):
    """Stull (2011) wet-bulb approximation, deg C."""
    t = (temp_f - 32.0) * 5.0 / 9.0
    return (t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
            + np.arctan(t + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035)


def load_hourly(path: str) -> pd.DataFrame:
    """Excel -> gap-free hourly frame (2023-05-01 00:00 .. 2024-04-30 23:00)."""
    df = pd.read_excel(path, sheet_name="Sheet1")
    df = df.dropna(subset=["Datetime"])
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = (df.sort_values("Datetime").drop_duplicates("Datetime", keep="first")
            .set_index("Datetime"))
    idx = pd.date_range(df.index.min().normalize(),
                        df.index.max().normalize() - pd.Timedelta(hours=1), freq="h")
    df = df.reindex(idx)
    out = pd.DataFrame(index=idx)
    out["price"] = df[PRICE_COL]
    out["temp"] = df[TEMP_COL]
    out["rh"] = df[HUM_COL]
    out["was_missing"] = out["price"].isna().astype(int)
    # 102 missing hours, all short gaps (<= a few hours): time interpolation
    out[["price", "temp", "rh"]] = out[["price", "temp", "rh"]].interpolate(
        method="time", limit_direction="both")
    out["wb"] = wet_bulb_c(out["temp"].values, out["rh"].values)
    out.index.name = "Datetime"
    return out


def _roll(x, w, fn):
    s = pd.Series(x)
    r = s.rolling(w, min_periods=1)
    return getattr(r, fn)().values


def build_rolling_features(df: pd.DataFrame) -> dict:
    """Returns dict with
       X     : (n_origins*24, n_feat) float32 feature matrix
       cols  : feature names
       origin: (n_rows,) integer hour index of forecast origin t
       k     : (n_rows,) horizon 1..24
       y     : (n_rows,) target price p[t+k]
    Rows exist for every origin t >= 168 with t+24 inside the data."""
    p = df["price"].values.astype(float)
    T = df["temp"].values.astype(float)
    W = df["wb"].values.astype(float)
    R = df["rh"].values.astype(float)
    idx = df.index
    n = len(p)
    # origin-level features (known at t)
    ofe = {
        "p_t": p, "p_t1": np.r_[np.nan, p[:-1]], "p_t2": np.r_[[np.nan] * 2, p[:-2]],
        "p_t3": np.r_[[np.nan] * 3, p[:-3]],
        "mean6": _roll(p, 6, "mean"), "mean24": _roll(p, 24, "mean"),
        "mean168": _roll(p, 168, "mean"), "med168": _roll(p, 168, "median"),
        "max6": _roll(p, 6, "max"), "max24": _roll(p, 24, "max"),
        "max168": _roll(p, 168, "max"), "min24": _roll(p, 24, "min"),
        "std24": _roll(p, 24, "std"), "std168": _roll(p, 168, "std"),
        "T_t": T, "W_t": W, "R_t": R,
        "T_d3": T - np.r_[[np.nan] * 3, T[:-3]], "T_d24": T - np.r_[[np.nan] * 24, T[:-24]],
        "Tmax24": _roll(T, 24, "max"), "Tmin24": _roll(T, 24, "min"),
        "Wmax24": _roll(W, 24, "max"), "Wmean24": _roll(W, 24, "mean"),
        "hour_t": idx.hour.values.astype(float),
    }
    origins = np.arange(168, n - H)
    rows_o = np.repeat(origins, H)
    rows_k = np.tile(np.arange(1, H + 1), len(origins))
    tgt = rows_o + rows_k
    feats = {c: v[rows_o] for c, v in ofe.items()}
    feats["k"] = rows_k.astype(float)
    th = idx.hour.values[tgt]
    feats["hour_tgt"] = th.astype(float)
    feats["hsin_tgt"] = np.sin(2 * np.pi * th / 24)
    feats["hcos_tgt"] = np.cos(2 * np.pi * th / 24)
    feats["dow_tgt"] = idx.dayofweek.values[tgt].astype(float)
    feats["wkend_tgt"] = (feats["dow_tgt"] >= 5).astype(float)
    # same-hour lags of the *target* hour (all <= t because k <= 24)
    feats["p_tgt_24"] = p[tgt - 24]
    feats["p_tgt_48"] = p[tgt - 48]
    feats["p_tgt_168"] = p[tgt - 168]
    feats["p_tgt_wkmean"] = np.mean([p[tgt - 24 * j] for j in range(1, 8)], 0)
    feats["p_tgt_wkmax"] = np.max([p[tgt - 24 * j] for j in range(1, 8)], 0)
    feats["T_tgt_24"] = T[tgt - 24]
    feats["W_tgt_24"] = W[tgt - 24]
    cols = list(feats)
    X = np.column_stack([feats[c] for c in cols]).astype(np.float32)
    return dict(X=X, cols=cols, origin=rows_o, k=rows_k, y=p[tgt], index=idx, p=p,
                _temp=T, _rh=R)


# price-valued columns get the same asinh transform as the target
PRICE_COLS = ["p_t", "p_t1", "p_t2", "p_t3", "mean6", "mean24", "mean168", "med168",
              "max6", "max24", "max168", "min24", "p_tgt_24", "p_tgt_48", "p_tgt_168",
              "p_tgt_wkmean", "p_tgt_wkmax"]
SCALE_COLS = ["std24", "std168"]
WEATHER_COLS = ["T_t", "W_t", "R_t", "T_d3", "T_d24", "Tmax24", "Tmin24", "Wmax24",
                "Wmean24", "T_tgt_24", "W_tgt_24"]
