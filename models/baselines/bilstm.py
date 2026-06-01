"""models/baselines/bilstm.py — Bidirectional LSTM baseline."""
from __future__ import annotations
from models.baselines.lstm import LSTMBaseline


class BiLSTMBaseline(LSTMBaseline):
    """Bidirectional LSTM baseline (hidden=64 per direction → 128 total)."""

    def __init__(
        self,
        num_features: int = 67,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_stocks: int = 10,
        num_horizons: int = 4,
    ) -> None:
        super().__init__(
            num_features=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            num_stocks=num_stocks,
            num_horizons=num_horizons,
            bidirectional=True,
        )
