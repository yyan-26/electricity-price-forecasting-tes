"""Variance-stabilising transformation for spiky prices
(Uniejewski, Weron & Ziel 2018): z = asinh((p - median) / MAD)."""
import numpy as np


class AsinhScaler:
    def fit(self, x):
        x = np.asarray(x, float)
        self.med = float(np.median(x))
        self.mad = float(np.median(np.abs(x - self.med)) / 0.6745) or 1.0
        return self

    def transform(self, x):
        return np.arcsinh((np.asarray(x, float) - self.med) / self.mad)

    def inverse(self, z):
        return np.sinh(np.asarray(z, float)) * self.mad + self.med
