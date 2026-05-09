import argparse
import sys
from typing import Dict, List

import numpy as np
import torch

from data_pipeline import build_dataset, get_raw_splits, get_feature_cols
from model import RTPLSTMForecaster
from trainer import train, evaluate, plot_results, REPORT_HORIZONS
from tes_optimizer import optimize_tes_all_windows, print_tes_summary, plot_tes_results

def compute_persistence(raw: Dict) -> Dict:
    contexts = raw["contexts"]
    targets  = raw["targets"]
    last_val = contexts[:, -1]

    per_horizon = {}
    for h in range(1, 25):
        pred_h = last_val
        tgt_h  = targets[:, h - 1]
        mae    = float(np.abs(pred_h - tgt_h).mean())
        rmse   = float(np.sqrt(np.mean((pred_h - tgt_h) ** 2)))
        per_horizon[h] = {"mae": mae, "rmse": rmse}

    preds_all = np.stack([last_val] * 24, axis=1)
    agg_mae   = float(np.abs(preds_all - targets).mean())
    agg_rmse  = float(np.sqrt(np.mean((preds_all - targets) ** 2)))

    return {
        "per_horizon": per_horizon,
        "aggregate": {"mae": agg_mae, "rmse": agg_rmse},
    }


def compute_seasonal_naive(raw: Dict) -> Dict:
    contexts = raw["contexts"]
    targets  = raw["targets"]

    per_horizon = {}
    preds_list  = []
    for h in range(1, 25):
        lag_idx = contexts.shape[1] - 24 + (h - 1)
        if lag_idx < 0:
            pred_h = contexts[:, 0]
        else:
            pred_h = contexts[:, lag_idx]
        tgt_h  = targets[:, h - 1]
        mae    = float(np.abs(pred_h - tgt_h).mean())
        rmse   = float(np.sqrt(np.mean((pred_h - tgt_h) ** 2)))
        per_horizon[h] = {"mae": mae, "rmse": rmse}
        preds_list.append(pred_h)

    preds_all = np.stack(preds_list, axis=1)
    agg_mae   = float(np.abs(preds_all - targets).mean())
    agg_rmse  = float(np.sqrt(np.mean((preds_all - targets) ** 2)))

    return {
        "per_horizon": per_horizon,
        "aggregate": {"mae": agg_mae, "rmse": agg_rmse},
    }

def print_table1(persistence: Dict, seasonal: Dict, lstm: Dict) -> None:
    header = f"{'Model':<20}" + "".join(f"{'h='+str(h):>8}" for h in REPORT_HORIZONS) + f"{'Mean':>8}"
    sep    = "-" * len(header)
    print("\nTable 1 — MAE by Horizon (¢/kWh)")
    print(sep)
    print(header)
    print(sep)

    for label, res in [("Persistence", persistence),
                       ("Seasonal Naive", seasonal),
                       ("BiDir-LSTM(P50)", lstm)]:
        row = f"{label:<20}"
        for h in REPORT_HORIZONS:
            row += f"{res['per_horizon'][h]['mae']:8.3f}"
        row += f"{res['aggregate']['mae']:8.3f}"
        print(row)
    print(sep)


def print_table2(persistence: Dict, seasonal: Dict, lstm: Dict) -> None:
    header = (f"{'Model':<20}{'MAE':>8}{'RMSE':>8}"
              f"{'Pinball-P10':>14}{'Pinball-P90':>14}{'Coverage':>12}")
    sep    = "-" * len(header)
    print("\nTable 2 — Aggregate Metrics")
    print(sep)
    print(header)
    print(sep)

    for label, res in [("Persistence", persistence),
                       ("Seasonal Naive", seasonal),
                       ("BiDir-LSTM", lstm)]:
        ag = res["aggregate"]
        pb10 = ag.get("pinball_p10", None)
        pb90 = ag.get("pinball_p90", None)
        cov  = ag.get("coverage",    None)
        row  = f"{label:<20}{ag['mae']:8.3f}{ag['rmse']:8.3f}"
        row += f"{'N/A':>14}" if pb10 is None else f"{pb10:14.3f}"
        row += f"{'N/A':>14}" if pb90 is None else f"{pb90:14.3f}"
        row += f"{'N/A':>12}" if cov  is None else f"{cov*100:11.1f}%"
        print(row)
    print(sep)


def print_hypothesis(persistence: Dict, lstm: Dict) -> None:
    print("\nHypothesis check: LSTM outperforms Persistence at h > 6")
    print(f"  {'h':>4}  {'Persistence MAE':>16}  {'LSTM P50 MAE':>14}  {'LSTM wins?':>12}")
    wins, total = 0, 0
    for h in range(1, 25):
        pers_mae = persistence["per_horizon"][h]["mae"]
        lstm_mae = lstm["per_horizon"][h]["mae"]
        if h > 6:
            wins  += int(lstm_mae < pers_mae)
            total += 1
        status = "YES" if lstm_mae < pers_mae else "no"
        print(f"  {h:>4}  {pers_mae:>16.3f}  {lstm_mae:>14.3f}  {status:>12}")
    frac = wins / total if total > 0 else 0.0
    print(f"\n  LSTM outperforms Persistence at h>6: {wins}/{total} horizons ({frac*100:.0f}%)")
    verdict = "HYPOTHESIS CONFIRMED" if frac >= 0.5 else "HYPOTHESIS NOT CONFIRMED"
    print(f"  --> {verdict}")

def main() -> None:
    parser = argparse.ArgumentParser(description="RTP electricity price forecasting")
    parser.add_argument("--files",   nargs="+", default=["RTP.xlsx"],
                        help="Input xlsx files")
    parser.add_argument("--epochs",  type=int,  default=80)
    parser.add_argument("--seq-len", type=int,  default=48,  dest="seq_len")
    parser.add_argument("--device",  type=str,  default="cpu",
                        choices=["cpu", "cuda", "mps"])
    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU.")
        device = "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        print("MPS not available, falling back to CPU.")
        device = "cpu"
    print(f"\n=== RTP Forecasting Pipeline === device={device}\n")

    print("Step 1: Building datasets...")
    (train_loader, val_loader, test_loader,
     feat_scaler, residual_scaler, feature_cols,
     target_clip_scaled) = build_dataset(
        files=args.files,
        seq_len=args.seq_len,
        horizon=24,
        batch_size=64,
    )
    raw_splits = get_raw_splits(files=args.files, seq_len=args.seq_len, horizon=24)

    print("\nStep 2: Computing baselines...")
    persistence_results = compute_persistence(raw_splits)
    seasonal_results    = compute_seasonal_naive(raw_splits)
    print(f"  Persistence   aggregate MAE: {persistence_results['aggregate']['mae']:.3f} ¢/kWh")
    print(f"  Seasonal Naive aggregate MAE: {seasonal_results['aggregate']['mae']:.3f} ¢/kWh")

    print(f"\nStep 3: Training BiDir-LSTM for up to {args.epochs} epochs...")
    n_features = len(feature_cols)
    model = RTPLSTMForecaster(n_features=n_features)
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    history = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        device=device,
    )

    print("\nStep 4: Loading best checkpoint and evaluating...")
    model.load_state_dict(torch.load("best_model.pt", map_location=device))
    model = model.to(device)

    lstm_results = evaluate(
        model=model,
        test_loader=test_loader,
        val_loader=val_loader,
        residual_scaler=residual_scaler,
        device=device,
        calibrate=True,
    )
    print(f"  LSTM aggregate MAE:      {lstm_results['aggregate']['mae']:.3f} ¢/kWh")
    print(f"  LSTM aggregate RMSE:     {lstm_results['aggregate']['rmse']:.3f} ¢/kWh")
    print(f"  LSTM aggregate Coverage: {lstm_results['aggregate']['coverage']*100:.1f}%")

    print_table1(persistence_results, seasonal_results, lstm_results)
    print_table2(persistence_results, seasonal_results, lstm_results)
    print_hypothesis(persistence_results, lstm_results)

    print("\nStep 5: Generating summary figure...")
    plot_results(
        lstm_results=lstm_results,
        baseline_persistence=persistence_results,
        baseline_seasonal=seasonal_results,
        history=history,
        out_path="summary_figure.png",
    )

    print("\nStep 6: TES dispatch optimization (LP, P50 prices, all test windows)...")
    preds_all = lstm_results["preds"]
    tes_multi = optimize_tes_all_windows(preds_all)
    print_tes_summary(tes_multi)
    plot_tes_results(tes_multi, out_path="tes_dispatch.png")

    import os
    outputs = ["best_model.pt", "scaler_state.json", "summary_figure.png", "tes_dispatch.png"]
    print("\nOutput files:")
    for f in outputs:
        size = os.path.getsize(f) if os.path.exists(f) else 0
        status = f"{size:,} bytes" if size else "MISSING"
        print(f"  {f:<30} {status}")

    print("\n=== Pipeline complete ===")


if __name__ == "__main__":
    main()
