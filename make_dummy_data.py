"""Write a random dataset with the same schema as the (private) price file,
so the pipeline can be smoke-tested without the real data."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
idx = pd.date_range("2023-05-01", "2024-05-01", freq="h")
n = len(idx)
doy = idx.dayofyear.values
hour = idx.hour.values
temp = 55 + 25 * np.sin(2 * np.pi * (doy - 110) / 365) + 8 * np.sin(2 * np.pi * (hour - 9) / 24) \
    + rng.normal(0, 3, n)
rh = np.clip(60 - 15 * np.sin(2 * np.pi * (hour - 9) / 24) + rng.normal(0, 8, n), 10, 100)
# log-price: daily shape + AR(1) noise + occasional spikes
z = np.zeros(n)
for t in range(1, n):
    z[t] = 0.95 * z[t - 1] + rng.normal(0, 0.08)
spikes = (rng.random(n) < 0.002) * rng.exponential(2.0, n)
price = np.exp(1.6 + 0.25 * np.sin(2 * np.pi * (hour - 11) / 24) + z) + 30 * spikes
pd.DataFrame({
    "Datetime": idx,
    "Synthetic Pricing (cents/kWH)": price.round(2),
    "% Humidity": rh.round(0),
    "Temp (degF)": temp.round(0),
    "Wind Speed (mph)": rng.integers(0, 20, n),
}).to_excel("data/dummy_RTP.xlsx", sheet_name="Sheet1", index=False)
print("wrote data/dummy_RTP.xlsx", n, "rows")
