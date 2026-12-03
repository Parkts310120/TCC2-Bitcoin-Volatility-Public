from __future__ import annotations

import torch
from torch import nn


class SequenceRegressor(nn.Module):
    """Small recurrent regressor with interchangeable LSTM/GRU backbone."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 32,
        num_layers: int = 1,
        dropout: float = 0.0,
        model_type: str = "lstm",
    ) -> None:
        super().__init__()
        model_type = model_type.lower()
        if model_type not in {"lstm", "gru"}:
            raise ValueError("model_type must be 'lstm' or 'gru'")
        recurrent_cls = nn.LSTM if model_type == "lstm" else nn.GRU
        recurrent_dropout = dropout if num_layers > 1 else 0.0
        self.recurrent = recurrent_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=recurrent_dropout,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs, _ = self.recurrent(x)
        return self.head(outputs[:, -1, :])
