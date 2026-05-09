import torch
import torch.nn as nn


class RTPLSTMForecaster(nn.Module):
    QUANTILES = [0.10, 0.50, 0.90]

    def __init__(self, n_features: int, hidden_size: int = 64, dropout: float = 0.3):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Linear(128, 24 * 3),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for name, p in self.named_parameters():
            if "lstm" in name:
                if "weight_hh" in name:
                    nn.init.orthogonal_(p)
                elif "weight_ih" in name:
                    nn.init.xavier_uniform_(p)
                elif "bias" in name:
                    nn.init.zeros_(p)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        ctx = lstm_out[:, -1, :]
        raw = self.head(ctx)
        out = raw.view(-1, 24, 3)
        out, _ = out.sort(dim=-1)
        return out
