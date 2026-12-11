# Data

The price dataset used in this project is **not public** and is not included in this repository.

`run_experiment.py --data <path>` expects an Excel file with a sheet named `Sheet1` and these columns,
one row per hour (2023-05-01 00:00 to 2024-04-30 23:00 in the original study):

| Column | Unit |
|---|---|
| `Datetime` | timestamp, hourly |
| `Synthetic Pricing (cents/kWH)` | ¢/kWh |
| `Temp (degF)` | °F |
| `% Humidity` | % |
| `Wind Speed (mph)` | mph (not used by the models) |

To check that the code runs end to end without the real data, generate a random file with the same schema:

```bash
python make_dummy_data.py            # writes data/dummy_RTP.xlsx
python run_experiment.py --data data/dummy_RTP.xlsx --out results_dummy
```

Results on dummy data are meaningless; they only confirm the pipeline works.
