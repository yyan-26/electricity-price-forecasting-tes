import json
import math
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PRICE_COL = "Synthetic Pricing (cents/kWH)"
HUMIDITY_COL = "% Humidity"
TEMP_COL = "Temp (degF)"
WIND_COL = "Wind Speed (mph)"
CLOUD_COL = "% Cloudage"

TRAIN_END = "2024-02-29 23:00:00"
VAL_START = "2024-03-01 01:00:00"
VAL_END   = "2024-03-31 23:00:00"
TEST_START = "2024-04-01 01:00:00"

LAG_HOURS = [1, 2, 3, 6, 12, 24, 48, 168]
ROLL_WINDOWS = [6, 24, 168]

def wet_bulb(T_f: pd.Series, RH: pd.Series) -> pd.Series:
    T = (T_f - 32.0) * 5.0 / 9.0
    wb = (
        T * np.arctan(0.151977 * (RH + 8.313659) ** 0.5)
        + np.arctan(T + RH)
        - np.arctan(RH - 1.676331)
        + 0.00391838 * RH ** 1.5 * np.arctan(0.023101 * RH)
        - 4.686035
    )
    return wb

def load_raw(paths: List[str]) -> pd.DataFrame:
    frames = []
    for p in paths:
        df = pd.read_excel(p, sheet_name="Sheet1")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    df = df.dropna(subset=["Datetime"])
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.sort_values("Datetime")

    df = df.drop_duplicates(subset=["Datetime"], keep="first")
    df = df.set_index("Datetime").sort_index()

    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full_idx)
    df.index.name = "Datetime"
    return df


def _impute_cloudage(df: pd.DataFrame, train_mask: pd.Series) -> pd.DataFrame:
    hour_medians = (
        df.loc[train_mask, CLOUD_COL]
        .groupby(df.loc[train_mask].index.hour)
        .median()
    )
    df = df.copy()
    missing = df[CLOUD_COL].isna()
    df.loc[missing, CLOUD_COL] = df.loc[missing].index.hour.map(hour_medians)
    return df


def clean(df: pd.DataFrame, train_mask: pd.Series) -> pd.DataFrame:
    df = _impute_cloudage(df, train_mask)
    weather_cols = [HUMIDITY_COL, TEMP_COL, WIND_COL]
    df[weather_cols] = df[weather_cols].interpolate(method="linear", limit=3)
    df[weather_cols] = df[weather_cols].ffill().bfill()
    df[PRICE_COL] = df[PRICE_COL].interpolate(method="linear", limit=3).ffill().bfill()
    return df

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["price"] = df[PRICE_COL]

    df["temp_c"] = (df[TEMP_COL] - 32.0) * 5.0 / 9.0
    df["wet_bulb"] = wet_bulb(df[TEMP_COL], df[HUMIDITY_COL])
    df["humidity"] = df[HUMIDITY_COL]
    df["wind_mph"] = df[WIND_COL]
    df["cloudage"] = df[CLOUD_COL]

    for lag in LAG_HOURS:
        df[f"price_lag{lag}"] = df["price"].shift(lag)

    for w in ROLL_WINDOWS:
        shifted = df["price"].shift(1)
        df[f"roll_mean_{w}h"] = shifted.rolling(w, min_periods=1).mean()
        df[f"roll_std_{w}h"] = shifted.rolling(w, min_periods=1).std().fillna(0)
        df[f"roll_max_{w}h"] = shifted.rolling(w, min_periods=1).max()

    idx = df.index
    df["hour_sin"] = np.sin(2 * math.pi * idx.hour / 24)
    df["hour_cos"] = np.cos(2 * math.pi * idx.hour / 24)
    df["dow_sin"] = np.sin(2 * math.pi * idx.dayofweek / 7)
    df["dow_cos"] = np.cos(2 * math.pi * idx.dayofweek / 7)
    df["month_sin"] = np.sin(2 * math.pi * (idx.month - 1) / 12)
    df["month_cos"] = np.cos(2 * math.pi * (idx.month - 1) / 12)
    doy = idx.dayofyear
    df["doy_sin"] = np.sin(2 * math.pi * doy / 365)
    df["doy_cos"] = np.cos(2 * math.pi * doy / 365)

    df["is_weekend"] = (idx.dayofweek >= 5).astype(float)
    df["is_peak_hour"] = ((idx.hour >= 7) & (idx.hour <= 22)).astype(float)

    return df

def get_feature_cols() -> List[str]:
    return [
        "price_lag1", "price_lag24",
        "roll_mean_6h", "roll_mean_24h", "roll_std_24h",
        "temp_c", "humidity",
        "hour_sin", "hour_cos",
        "dow_sin",  "dow_cos",
        "is_peak_hour",
    ]

def save_scaler_state(feat_scaler: StandardScaler, price_scaler: StandardScaler,
                      feature_cols: List[str], path: str = "scaler_state.json") -> None:
    state = {
        "feature_cols": feature_cols,
        "feat_mean": feat_scaler.mean_.tolist(),
        "feat_scale": feat_scaler.scale_.tolist(),
        "price_mean": float(price_scaler.mean_[0]),
        "price_scale": float(price_scaler.scale_[0]),
    }
    with open(path, "w") as f:
        json.dump(state, f, indent=2)


def load_scaler_state(path: str = "scaler_state.json"):
    with open(path) as f:
        state = json.load(f)
    feat_scaler = StandardScaler()
    feat_scaler.mean_ = np.array(state["feat_mean"])
    feat_scaler.scale_ = np.array(state["feat_scale"])
    feat_scaler.var_ = feat_scaler.scale_ ** 2
    feat_scaler.n_features_in_ = len(state["feature_cols"])

    price_scaler = StandardScaler()
    price_scaler.mean_ = np.array([state["price_mean"]])
    price_scaler.scale_ = np.array([state["price_scale"]])
    price_scaler.var_ = price_scaler.scale_ ** 2
    price_scaler.n_features_in_ = 1
    return feat_scaler, price_scaler, state["feature_cols"]


def inverse_transform_price(arr: np.ndarray, price_scaler: StandardScaler) -> np.ndarray:
    shape = arr.shape
    flat = arr.reshape(-1, 1)
    orig = price_scaler.inverse_transform(flat)
    return orig.reshape(shape)

class PriceSequenceDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        y_raw: np.ndarray,
        y_res: np.ndarray,
        seq_len: int = 48,
        horizon: int = 24,
    ):
        self.seq_len = seq_len
        self.horizon = horizon
        self.X     = torch.from_numpy(X.astype(np.float32))
        self.y_raw = torch.from_numpy(y_raw.astype(np.float32))
        self.y_res = torch.from_numpy(y_res.astype(np.float32))

    def __len__(self) -> int:
        return len(self.X) - self.seq_len - self.horizon + 1

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x   = self.X[idx : idx + self.seq_len]
        res = self.y_res[idx + self.seq_len : idx + self.seq_len + self.horizon]
        sn  = self.y_raw[idx + self.seq_len - 24 : idx + self.seq_len]
        return x, res, sn

def build_dataset(
    files: Optional[List[str]] = None,
    seq_len: int = 48,
    horizon: int = 24,
    batch_size: int = 64,
    scaler_path: str = "scaler_state.json",
) -> Tuple[DataLoader, DataLoader, DataLoader, StandardScaler, StandardScaler, List[str]]:
    if files is None:
        files = ["RTP.xlsx"]

    raw = load_raw(files)

    train_mask = raw.index <= TRAIN_END
    val_mask   = (raw.index >= VAL_START) & (raw.index <= VAL_END)
    test_mask  = raw.index >= TEST_START

    df = clean(raw, train_mask)

    feat_df = build_features(df)
    feature_cols = get_feature_cols()
    feat_df = feat_df.dropna(subset=feature_cols + ["price"])

    train_mask2 = feat_df.index <= TRAIN_END
    val_mask2   = (feat_df.index >= VAL_START) & (feat_df.index <= VAL_END)
    test_mask2  = feat_df.index >= TEST_START

    X_all     = feat_df[feature_cols].values
    price_all = feat_df["price"].values
    sn_all    = feat_df["price_lag24"].values
    res_all   = price_all - sn_all

    feat_scaler = StandardScaler()
    feat_scaler.fit(X_all[train_mask2])

    residual_scaler = StandardScaler()
    residual_scaler.fit(res_all[train_mask2].reshape(-1, 1))

    X_scaled   = feat_scaler.transform(X_all)
    res_scaled = residual_scaler.transform(res_all.reshape(-1, 1)).ravel()
    save_scaler_state(feat_scaler, residual_scaler, feature_cols, scaler_path)

    target_clip_scaled = float(np.percentile(res_scaled[train_mask2], 95))

    X_train  = X_scaled[train_mask2];   X_val  = X_scaled[val_mask2];   X_test  = X_scaled[test_mask2]
    res_train = res_scaled[train_mask2]; res_val = res_scaled[val_mask2]; res_test = res_scaled[test_mask2]
    pr_train  = price_all[train_mask2];  pr_val  = price_all[val_mask2];  pr_test  = price_all[test_mask2]

    train_ds = PriceSequenceDataset(X_train, pr_train, res_train, seq_len, horizon)
    val_ds   = PriceSequenceDataset(X_val,   pr_val,   res_val,   seq_len, horizon)
    test_ds  = PriceSequenceDataset(X_test,  pr_test,  res_test,  seq_len, horizon)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"[data_pipeline] Train sequences: {len(train_ds):,}")
    print(f"[data_pipeline] Val   sequences: {len(val_ds):,}")
    print(f"[data_pipeline] Test  sequences: {len(test_ds):,}")
    print(f"[data_pipeline] n_features: {len(feature_cols)}")
    print(f"[data_pipeline] target_clip_scaled (q95): {target_clip_scaled:.3f}")

    return (train_loader, val_loader, test_loader,
            feat_scaler, residual_scaler, feature_cols, target_clip_scaled)

def get_raw_splits(
    files: Optional[List[str]] = None,
    seq_len: int = 48,
    horizon: int = 24,
) -> dict:
    if files is None:
        files = ["RTP.xlsx"]
    raw = load_raw(files)
    train_mask = raw.index <= TRAIN_END
    df = clean(raw, train_mask)
    feat_df = build_features(df)
    feature_cols = get_feature_cols()
    feat_df = feat_df.dropna(subset=feature_cols + ["price"])

    test_mask = feat_df.index >= TEST_START
    price_test = feat_df.loc[test_mask, "price"].values

    n_seqs = len(price_test) - seq_len - horizon + 1
    contexts = np.array([price_test[i : i + seq_len] for i in range(n_seqs)])
    targets  = np.array([price_test[i + seq_len : i + seq_len + horizon] for i in range(n_seqs)])

    return {
        "contexts": contexts,
        "targets":  targets,
        "price_test": price_test,
    }
