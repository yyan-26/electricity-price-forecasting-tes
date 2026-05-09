import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import RTPLSTMForecaster
from data_pipeline import inverse_transform_price

QUANTILES = [0.10, 0.50, 0.90]
REPORT_HORIZONS = [1, 3, 6, 12, 18, 24]

def pinball_loss(pred: torch.Tensor, target: torch.Tensor,
                 quantiles: List[float] = QUANTILES,
                 target_clip: Optional[float] = None) -> torch.Tensor:
    
    if target_clip is not None:
        target = target.clamp(max=target_clip)
    target_exp = target.unsqueeze(-1).expand_as(pred)
    q = torch.tensor(quantiles, dtype=pred.dtype, device=pred.device)
    w = torch.tensor([0.15, 0.70, 0.15], dtype=pred.dtype, device=pred.device)
    errors = target_exp - pred
    per_q = torch.where(errors >= 0, q * errors, (q - 1) * errors)
    return (per_q * w).sum(dim=-1).mean()

def train(
    model: RTPLSTMForecaster,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 100,
    lr: float = 1e-4,
    weight_decay: float = 5e-4,
    patience: int = 30,
    grad_clip: float = 1.0,
    warmup_epochs: int = 5,
    target_clip: Optional[float] = None,
    checkpoint_path: str = "best_model.pt",
    device: str = "cpu",
) -> Dict:
    model = model.to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = LambdaLR(optimizer, lr_lambda)

    history = {"train_loss": [], "val_loss": [], "lr": [], "stopped_epoch": epochs}
    best_val = float("inf")
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for X_batch, y_batch, _ in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = pinball_loss(pred, y_batch, target_clip=target_clip)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch, _ in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                pred = model(X_batch)
                val_losses.append(pinball_loss(pred, y_batch).item())

        train_loss = float(np.mean(train_losses))
        val_loss   = float(np.mean(val_losses))
        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(current_lr)

        if val_loss < best_val:
            best_val = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            patience_counter += 1

        if epoch % 10 == 0 or patience_counter == patience:
            print(f"  Epoch {epoch:3d} | train_pinball={train_loss:.4f} | "
                  f"val_pinball={val_loss:.4f} | lr={current_lr:.2e} | "
                  f"patience={patience_counter}/{patience}")

        if patience_counter >= patience:
            history["stopped_epoch"] = epoch
            print(f"  Early stopping at epoch {epoch}. Best val loss: {best_val:.4f}")
            break

    return history

def _collect_predictions(
    model: RTPLSTMForecaster,
    loader: DataLoader,
    residual_scaler: StandardScaler,
    device: str,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_preds, all_targets, all_sn = [], [], []
    with torch.no_grad():
        for X_batch, y_batch, sn_batch in loader:
            pred = model(X_batch.to(device)).cpu().numpy()
            all_preds.append(pred)
            all_targets.append(y_batch.numpy())
            all_sn.append(sn_batch.numpy())

    preds_scaled   = np.concatenate(all_preds,   axis=0)
    targets_scaled = np.concatenate(all_targets, axis=0)
    sn_all         = np.concatenate(all_sn,      axis=0)

    preds_res   = inverse_transform_price(preds_scaled,   residual_scaler)
    targets_res = inverse_transform_price(targets_scaled, residual_scaler)

    preds_orig   = preds_res + sn_all[:, :, np.newaxis]
    targets_orig = targets_res + sn_all

    return preds_orig, targets_orig


def _pinball_np(pred: np.ndarray, target: np.ndarray, q: float) -> float:
    err = target - pred
    return float(np.where(err >= 0, q * err, (q - 1) * err).mean())


def _calibrate_intervals(
    preds_val: np.ndarray, targets_val: np.ndarray,
    preds_test: np.ndarray, target_coverage: float = 0.80,
) -> np.ndarray:
    p10_v, p50_v, p90_v = preds_val[:,:,0], preds_val[:,:,1], preds_val[:,:,2]
    lo_half = p50_v - p10_v
    hi_half = p90_v - p50_v

    lo_a, hi_a = 0.0, 10.0
    for _ in range(60):
        alpha = (lo_a + hi_a) / 2
        cov = float(((targets_val >= p50_v - alpha * lo_half) &
                     (targets_val <= p50_v + alpha * hi_half)).mean())
        if cov < target_coverage:
            lo_a = alpha
        else:
            hi_a = alpha

    print(f"  Calibration: alpha={alpha:.3f}  val coverage={cov*100:.1f}%")

    p10_t, p50_t, p90_t = preds_test[:,:,0], preds_test[:,:,1], preds_test[:,:,2]
    lo_t = p50_t - p10_t
    hi_t = p90_t - p50_t
    cal = np.stack([
        p50_t - alpha * lo_t,
        p50_t,
        p50_t + alpha * hi_t,
    ], axis=-1)
    return cal


def evaluate(
    model: RTPLSTMForecaster,
    test_loader: DataLoader,
    val_loader: DataLoader,
    residual_scaler: StandardScaler,
    device: str = "cpu",
    spike_threshold: float = 50.0,
    calibrate: bool = True,
) -> Dict:
    preds_test, targets = _collect_predictions(model, test_loader, residual_scaler, device)
    preds_val,  tgt_val = _collect_predictions(model, val_loader,  residual_scaler, device)

    if calibrate:
        preds = _calibrate_intervals(preds_val, tgt_val, preds_test, target_coverage=0.80)
    else:
        preds = preds_test

    p10 = preds[:, :, 0]
    p50 = preds[:, :, 1]
    p90 = preds[:, :, 2]

    per_horizon = {}
    for h in range(1, 25):
        idx = h - 1
        mae  = float(np.abs(p50[:, idx] - targets[:, idx]).mean())
        rmse = float(np.sqrt(np.mean((p50[:, idx] - targets[:, idx]) ** 2)))
        pb10 = _pinball_np(p10[:, idx], targets[:, idx], 0.10)
        pb90 = _pinball_np(p90[:, idx], targets[:, idx], 0.90)
        cov  = float(((targets[:, idx] >= p10[:, idx]) &
                      (targets[:, idx] <= p90[:, idx])).mean())
        per_horizon[h] = {"mae": mae, "rmse": rmse,
                          "pinball_p10": pb10, "pinball_p90": pb90,
                          "coverage": cov}

    agg_mae      = float(np.abs(p50 - targets).mean())
    agg_rmse     = float(np.sqrt(np.mean((p50 - targets) ** 2)))
    agg_pb10     = _pinball_np(p10, targets, 0.10)
    agg_pb90     = _pinball_np(p90, targets, 0.90)
    agg_coverage = float(((targets >= p10) & (targets <= p90)).mean())

    spike_mask = targets > spike_threshold
    spike_info = None
    if spike_mask.any():
        spike_mae  = float(np.abs(p50[spike_mask] - targets[spike_mask]).mean())
        spike_rmse = float(np.sqrt(np.mean((p50[spike_mask] - targets[spike_mask]) ** 2)))
        spike_info = {
            "n_spike_hours": int(spike_mask.sum()),
            "mae": spike_mae,
            "rmse": spike_rmse,
        }
        print(f"\n  Spike hours (price > {spike_threshold}¢): {spike_info['n_spike_hours']}")
        print(f"  Spike MAE={spike_mae:.3f}  Spike RMSE={spike_rmse:.3f}")

    return {
        "per_horizon": per_horizon,
        "aggregate": {
            "mae": agg_mae,
            "rmse": agg_rmse,
            "pinball_p10": agg_pb10,
            "pinball_p90": agg_pb90,
            "coverage": agg_coverage,
        },
        "preds": preds,
        "targets": targets,
        "spike_info": spike_info,
    }

def plot_results(
    lstm_results: Dict,
    baseline_persistence: Dict,
    baseline_seasonal: Dict,
    history: Dict,
    out_path: str = "summary_figure.png",
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Electricity Price Forecast — Multi-Step Probabilistic LSTM", fontsize=14, y=0.98)

    preds   = lstm_results["preds"]
    targets = lstm_results["targets"]
    p10, p50, p90 = preds[:,:,0], preds[:,:,1], preds[:,:,2]

    # ── [0,0] First 7 days forecast vs actual ────────────────────────────────
    ax = axes[0, 0]
    steps = min(7, len(preds))
    actual_flat, p10_flat, p50_flat, p90_flat = [], [], [], []
    for i in range(steps):
        actual_flat.append(targets[i])
        p10_flat.append(p10[i])
        p50_flat.append(p50[i])
        p90_flat.append(p90[i])

    t   = np.arange(steps * 24)
    act = np.concatenate(actual_flat)
    lo  = np.concatenate(p10_flat)
    hi  = np.concatenate(p90_flat)
    mid = np.concatenate(p50_flat)

    ax.fill_between(t, lo, hi, alpha=0.25, color="steelblue", label="P10–P90")
    ax.plot(t, act, color="black",     linewidth=1.0, label="Actual")
    ax.plot(t, mid, color="steelblue", linewidth=1.0, linestyle="--", label="P50")
    ax.set_title("Multi-step Forecast: First 7 Days of Test Set")
    ax.set_xlabel("Hours from test start")
    ax.set_ylabel("Price (¢/kWh)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── [0,1] MAE by horizon ──────────────────────────────────────────────────
    ax = axes[0, 1]
    horizons = list(range(1, 25))
    lstm_mae = [lstm_results["per_horizon"][h]["mae"] for h in horizons]
    pers_mae = [baseline_persistence["per_horizon"][h]["mae"] for h in horizons]
    seas_mae = [baseline_seasonal["per_horizon"][h]["mae"] for h in horizons]

    ax.plot(horizons, lstm_mae, "o-",  color="steelblue", label="LSTM (P50)",    markersize=4)
    ax.plot(horizons, pers_mae, "s--", color="tomato",    label="Persistence",   markersize=4)
    ax.plot(horizons, seas_mae, "^--", color="seagreen",  label="Seasonal Naive", markersize=4)
    ax.set_title("MAE by Forecast Horizon")
    ax.set_xlabel("Horizon (hours ahead)")
    ax.set_ylabel("MAE (¢/kWh)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(horizons)

    # ── [1,0] Coverage by horizon ─────────────────────────────────────────────
    ax = axes[1, 0]
    cov_vals = [lstm_results["per_horizon"][h]["coverage"] * 100 for h in horizons]
    ax.bar(horizons, cov_vals, color="steelblue", alpha=0.7, label="P10–P90 coverage")
    ax.axhline(80, color="red", linestyle="--", linewidth=1.5, label="80% target")
    ax.set_title("Coverage by Horizon (P10–P90 interval)")
    ax.set_xlabel("Horizon (hours ahead)")
    ax.set_ylabel("Coverage (%)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_xticks(horizons)

    # ── [1,1] Aggregate MAE bar chart ─────────────────────────────────────────
    ax = axes[1, 1]
    models = ["Persistence", "Seasonal\nNaive", "LSTM\n(P50)"]
    agg_maes = [
        baseline_persistence["aggregate"]["mae"],
        baseline_seasonal["aggregate"]["mae"],
        lstm_results["aggregate"]["mae"],
    ]
    colors = ["tomato", "seagreen", "steelblue"]
    bars = ax.bar(models, agg_maes, color=colors, alpha=0.8)
    for bar, val in zip(bars, agg_maes):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_title("Aggregate MAE (mean over h=1..24)")
    ax.set_ylabel("MAE (¢/kWh)")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Figure saved → {out_path}")
