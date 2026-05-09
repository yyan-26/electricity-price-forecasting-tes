# Electricity Price Forecasting & TES Dispatch Optimization

A probabilistic electricity price forecasting pipeline using a quantile LSTM, coupled with a linear-programming-based Thermal Energy Storage (TES) dispatch optimizer for data center energy cost reduction.

## Overview

This project forecasts real-time electricity prices 24 hours ahead using a quantile LSTM model (P10/P50/P90), then feeds the predictions into an LP optimizer to schedule TES charging and discharging — shifting cooling load from peak-price hours to off-peak hours.

## Project Structure

```
├── data_pipeline.py     # Data loading, cleaning, feature engineering, train/val/test splits
├── model.py             # Quantile LSTM model (P10/P50/P90 outputs)
├── trainer.py           # Training loop, evaluation, calibration, plotting
├── tes_optimizer.py     # LP-based TES dispatch optimizer (scipy.optimize.linprog)
└── run.py               # End-to-end pipeline entry point
```

## Methodology

### Forecasting
- **Model**: Single-layer LSTM with a two-layer MLP head, outputting 24-step-ahead quantile forecasts (P10, P50, P90)
- **Loss**: Pinball (quantile) loss with asymmetric weighting (P50-heavy)
- **Features**: Lag features (1h, 24h), rolling statistics (6h, 24h), weather variables (temperature, humidity), cyclical time encodings (hour, day-of-week, month)
- **Target**: Residual of price minus 24h seasonal naive, inverse-transformed after prediction
- **Calibration**: Post-hoc interval calibration on validation set to achieve ~80% empirical coverage
- **Baselines**: Persistence (last observed value) and seasonal naive (same hour, previous day)

### TES Optimization
- **Method**: Linear programming (`scipy.optimize.linprog`, HiGHS solver)
- **Objective**: Minimize total electricity cost over a 24-hour horizon
- **Decision variables**: Hourly charge and discharge rates, state of charge (SoC)
- **Constraints**: Storage capacity bounds, charge/discharge rate limits, charge efficiency losses, minimum final SoC
- **Pricing input**: P50 forecast from the LSTM

## Setup

```bash
pip install torch numpy pandas scikit-learn scipy matplotlib openpyxl
```

## Usage

```bash
python run.py --files RTP.xlsx --epochs 80 --device cpu
```

**Note**: The raw electricity price data (`RTP.xlsx`) is proprietary and not included in this repository. The pipeline expects an Excel file with columns including `Datetime`, `Synthetic Pricing (cents/kWH)`, and weather variables.
