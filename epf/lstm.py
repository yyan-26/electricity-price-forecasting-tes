"""Re-implementation of the ORIGINAL project's quantile LSTM, used as a baseline.

Kept from the original repo: 12 input features (price lags 1/24, rolling
means 6/24h, rolling std 24h, temperature, humidity, hour/day-of-week
sin/cos, peak-hour flag), 48-hour input window, 1-layer LSTM(64) + MLP head
-> 24 x {P10,P50,P90}, target = residual vs 24h seasonal naive (standardised),
P50-weighted pinball loss, AdamW + warm-up/cosine schedule, early stopping.
Changes (both in the baseline's favour): the current price p_t is added as an
input (the original only saw up to p_{t-1}), and lr=1e-3 for faster convergence.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from .models import QUANTILES

SEQ = 48


class _Net(nn.Module):
    def __init__(self, n_feat, hidden=64, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 128), nn.ReLU(),
                                  nn.Linear(128, 24 * 3))

    def forward(self, x):
        o, _ = self.lstm(x)
        return self.head(o[:, -1]).view(-1, 24, 3).sort(-1)[0]


def _pinball(pred, y):
    q = torch.tensor(QUANTILES)
    w = torch.tensor([0.15, 0.70, 0.15])
    e = y.unsqueeze(-1) - pred
    return (torch.maximum(q * e, (q - 1) * e) * w).sum(-1).mean()


class QuantileLSTM:
    def __init__(self, epochs=60, lr=1e-3, batch=64, patience=10, seed=0):
        self.epochs, self.lr, self.batch, self.patience, self.seed = epochs, lr, batch, patience, seed

    @staticmethod
    def _hourly_feats(D):
        p = D["p"]
        idx = D["index"]
        s = lambda w: np.convolve(np.r_[np.full(w - 1, p[0]), p], np.ones(w) / w, "valid")
        lag = lambda L: np.r_[np.full(L, p[0]), p[:-L]]
        sd24 = np.array([p[max(0, i - 24):i].std() if i > 1 else 0 for i in range(len(p))])
        hour, dow = idx.hour.values, idx.dayofweek.values
        T = D["_temp"]; Hm = D["_rh"]
        F = np.column_stack([
            p, lag(1), lag(24), s(6), s(24), sd24, (T - 32) * 5 / 9, Hm,
            np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
            np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
            ((hour >= 7) & (hour <= 22)).astype(float)])
        return F.astype(np.float32)

    def _seqs(self, origins):
        X = np.stack([self.F[o - SEQ + 1:o + 1] for o in origins])
        return torch.from_numpy(X)

    def _targets(self, D, origins):
        p = D["p"]
        k = np.arange(1, 25)
        res = np.stack([p[o + k] - p[o + k - 24] for o in origins])
        return torch.from_numpy(((res - self.rm) / self.rs).astype(np.float32))

    def fit(self, D, rows):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        torch.set_num_threads(2)
        o_all = np.unique(D["origin"][rows])
        F = self._hourly_feats(D)
        last = o_all.max() + 1
        self.mu, self.sd = F[:last].mean(0), F[:last].std(0) + 1e-6
        self.F = (F - self.mu) / self.sd
        p = D["p"]
        res_all = np.concatenate([p[o + 1:o + 25] - p[o - 23:o + 1] for o in o_all])
        self.rm, self.rs = res_all.mean(), res_all.std()
        n_val = int(0.15 * len(o_all))
        tr_o, va_o = o_all[:-n_val - 24], o_all[-n_val:]   # 24h gap, no overlap
        Xtr, Ytr = self._seqs(tr_o), self._targets(D, tr_o)
        Xva, Yva = self._seqs(va_o), self._targets(D, va_o)
        self.net = _Net(F.shape[1])
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=5e-4)
        warm = 3
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (e + 1) / warm if e < warm else
                                                  0.5 * (1 + math.cos(math.pi * (e - warm) / max(1, self.epochs - warm))))
        best, bad, best_state = 1e9, 0, None
        for ep in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(Xtr))
            for i in range(0, len(perm) - self.batch + 1, self.batch):
                b = perm[i:i + self.batch]
                opt.zero_grad()
                loss = _pinball(self.net(Xtr[b]), Ytr[b])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            sched.step()
            self.net.eval()
            with torch.no_grad():
                v = _pinball(self.net(Xva), Yva).item()
            if v < best - 1e-5:
                best, bad = v, 0
                best_state = {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        return self

    def predict(self, D, rows):
        o = D["origin"][rows]; k = D["k"][rows]
        uo = np.unique(o)
        self.net.eval()
        with torch.no_grad():
            out = self.net(self._seqs(uo)).numpy() * self.rs + self.rm  # (n_o,24,3)
        pos = np.searchsorted(uo, o)
        sn = D["p"][o + k - 24]
        Q = out[pos, k - 1, :] + sn[:, None]
        return Q[:, 1], Q
