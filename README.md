# Probabilistic Electricity Price Forecasting → TES Dispatch (MPC)

Rolling 24-hour-ahead probabilistic forecasting of a spiky real-time electricity
price, plus a receding-horizon (MPC) linear program that uses those forecasts to
schedule a data-centre thermal energy storage (TES) tank.

This is a rebuild of an earlier version of the project. That version had a single
1-month test window, scored its TES savings using its *own forecast prices*, and
compared only against persistence and seasonal naive. The rebuild uses a
6-month expanding-window walk-forward test, strong literature baselines, significance
tests, calibrated intervals, and a TES backtest scored on realised prices.

## Headline results (held-out test: Nov 2023 – Apr 2024, 4,344 forecast origins × 24 h)

| Model | MAE ¢/kWh | rMAE | sMAPE % | Avg. pinball | 80% PI coverage | MAE excl. storm week |
|---|---|---|---|---|---|---|
| Weekly naive (168h) | 2.255 | 1.252 | 18.04 | 0.993 | 80.1 | 1.559 |
| Seasonal naive (24h) | 1.801 | 1.000 | 13.01 | 0.811 | 79.9 | 0.596 |
| 7-day same-hour mean | 1.788 | 0.993 | 15.32 | 0.787 | 80.7 | 0.866 |
| Persistence | 1.782 | 0.990 | 13.74 | 0.800 | 89.5 | 0.647 |
| Original quantile LSTM (prior version of this repo) | 1.715 | 0.953 | 13.74 | 0.741 | 69.9 | 0.617 |
| LightGBM quantile (asinh, anchored) | 1.240 | 0.689 | 11.78 | 0.507 | 53.3 | 0.548 |
| LEAR (LASSO-AR, Lago et al. 2021) | 1.238 | 0.688 | 12.07 | 0.508 | 75.1 | 0.562 |
| **Proposed: QRA ensemble + online conformal** | **1.205** | **0.669** | **11.10** | **0.482** | **80.3** | **0.506** |

* Compared with the original LSTM, the proposed model has **29.7 % lower MAE**,
  **34.9 % lower pinball loss** and **18.0 % lower MAE outside the storm week**. Its
  80 % prediction interval covers 80.3 % of outcomes (target 80 %; the LSTM covers 69.9 %).
* Compared with the seasonal-naive benchmark: rMAE 0.669, which is **33 % lower MAE** and **40.5 % lower pinball loss**.
* Compared with LEAR, the strongest open benchmark in the EPF literature: MAE is −2.7 % overall and **−10.0 % outside
  the storm week**, sMAPE is −8.1 %, and pinball loss is −5.0 %. The proposed model has the **lowest MAE in 5 of 6 test months**.
* Diebold–Mariano test (one-sided, daily loss, Newey–West HAC). Outside the storm week the proposed model
  is significantly more accurate than persistence, seasonal naive, LEAR, LightGBM and the original
  LSTM (all p < 0.001). Over the full period, which includes the storm, p-values are 0.007–0.10. A few storm days with
  40–440 ¢ prices dominate the variance of the loss, so the full-period results are less conclusive.
* RMSE is the one metric where the proposed model does not win. It ties LEAR (11.92 vs 11.90) because RMSE is
  driven almost entirely by the unforecastable 18 Jan 2024 spike (443 ¢/kWh).

![headline](results/figures/headline_metrics.png)
![horizon](results/figures/mae_by_horizon.png)

### TES dispatch (receding-horizon LP, re-planned every hour, scored on realised prices)

| Controller | Validation Aug–Oct 2023 saving | Test Nov–Apr saving | Test oracle capture |
|---|---|---|---|
| Rule-based TOU schedule (original repo) | 14.3 % | 7.4 % | 45 % |
| MPC + seasonal naive | 23.3 % | 2.4 % | 14 % |
| MPC + LEAR | 24.1 % | 4.9 % | 30 % |
| MPC + original LSTM | 23.5 % | 10.9 % | 67 % |
| **MPC + LightGBM quantile** (selected on validation) | **24.7 %** | **11.0 %** | **67 %** |
| MPC + perfect foresight (upper bound) | 25.6 % | 16.4 % | 100 % |

Savings are cooling-electricity cost relative to no storage.

The LightGBM forecaster was selected as the dispatch input on the validation
heatwave, where it captures 96 % of the perfect-foresight saving. On the test
period it is the best controller, but it is only marginally ahead of the original
LSTM (11.0 % vs 10.9 %). 73 % of the attainable (oracle) test savings fall in the
15–23 Jan storm week alone. Excluding the storm week, MPC driven by the
**proposed QRA forecast is the best controller** (2.9 % saving, 53 % of oracle).
The comparable figures are 2.3 % for LEAR, 1.6 % for LightGBM, 1.1 % for the LSTM and
−2.7 % for the fixed schedule.

Better point accuracy does not automatically produce better dispatch. During the storm,
persistence-like forecasts emptied the tank early, while forecasts that reverted toward
normal prices re-charged before the spike. This is why the README reports value-based metrics as
well as accuracy.

![tes](results/figures/tes_savings.png)

## Method

**Data.** Hourly synthetic RTP (¢/kWh) with temperature and humidity, May 2023 – Apr 2024
(8,784 h, 102 short gaps time-interpolated). Prices are heavy-tailed: median 5.3, p99 36, max 444.

**Task.** At every hour *t*, forecast p(t+1 … t+24) using only data observed up to *t*.
No future weather is used.

**Protocol.** Expanding-window walk-forward with monthly re-training. Aug–Oct 2023 is used for
validation (model and controller selection, QRA warm-up). Nov 2023 – Apr 2024 is the held-out test period.

**Models**
1. *Naive benchmarks*: persistence, seasonal (24 h), weekly (168 h), 7-day same-hour mean.
   Each is made probabilistic with per-horizon empirical residual quantiles.
2. *LEAR*: 24 horizon-specific LASSO regressions on asinh-transformed prices
   (lags, rolling stats, weather, hour and day-of-week dummies). Penalty chosen by CV.
3. *Original quantile LSTM*: the previous repo's architecture and features, re-implemented as a baseline.
4. *LightGBM quantile*: one global model per quantile with horizon as a feature. It is trained on the
   variance-stabilising transform z = asinh((p − median)/MAD) and predicts the move relative to the
   last observed price. The anchoring fixes the trees' inability to reproduce persistence at short
   horizons (h=1 MAE 1.30 → 1.05).
5. *QRA* (Nowotarski & Weron 2015): per-horizon linear quantile regression on the out-of-sample point
   forecasts of models 1, 2 and 4. It is refit each month on all earlier out-of-sample forecasts only.
6. *Online conformal calibration* (quantile tracking, Angelopoulos et al. 2023). After each realised
   price it widens or narrows the P10–P90 band, respecting the h-hour feedback delay. Coverage rises
   from 66.7 % to 80.3 %. Coverage stays at 80.1–80.5 % for any step size γ ∈ [0.01, 0.05].

**TES MPC.** 7 MWh-thermal tank, 500 kW charge and discharge, 92 % charging efficiency, COP 3.
The 24 h LP (HiGHS) is re-solved every hour and only the first action is executed. A ≥ 50 % SoC
checkpoint at each midnight prevents the receding-horizon controller from postponing the
re-charge forever. Cost is computed on **actual** prices.

## Repository structure

```
epf/
  data.py        loading, cleaning, 37 rolling-origin features
  transforms.py  asinh variance-stabilising transform
  models.py      naive benchmarks, LEAR, LightGBM quantile model
  lstm.py        re-implementation of the original quantile LSTM (baseline)
  ensemble.py    QRA combination + online conformal calibration
  backtest.py    expanding-window walk-forward with monthly re-training
  metrics.py     MAE/RMSE/sMAPE/rMAE, pinball, coverage, Diebold-Mariano (HAC)
  tes.py         receding-horizon LP dispatch for thermal storage
run_experiment.py   end-to-end pipeline (forecasting benchmark + TES backtest)
make_figures.py     figures in results/figures
make_dummy_data.py  random data with the same schema, for smoke tests
results/            metrics and figures from the run reported above
```

## Run

The price dataset is private and **not included**. See [`data/README.md`](data/README.md) for the
expected file format.

```bash
pip install -r requirements.txt
python run_experiment.py --data data/RTP.xlsx      # ~12 min on 2 CPU cores
python make_figures.py
```
All outputs are written to `results/` (`forecast_metrics_test.csv`, `dm_tests.csv`,
`monthly_mae.csv`, `mae_by_horizon.csv`, `tes_results.json`, `figures/`).

Without the real data, you can check that the pipeline runs on random data:
```bash
python make_dummy_data.py
python run_experiment.py --data data/dummy_RTP.xlsx --out results_dummy
```

## Limitations
* Only one year of data. The test period covers a single winter, and results are sensitive to the
  January 2024 storm. This is why figures excluding the storm week are reported alongside the full-period results.
* The price series is synthetic, and the cooling-demand profile is synthetic and assumed known.
* No day-ahead weather forecasts are used. They would very likely help, but archived NWP forecasts
  were not available.
