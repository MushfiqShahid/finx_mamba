"""models/__init__.py — Top-level model registry."""
from models.novel_architecture import MSDGSTMambaXAI, build_model
from models.baselines import (
    LSTMBaseline,
    GRUBaseline,
    BiLSTMBaseline,
    VanillaTransformer,
    InformerBaseline,
    TFTBaseline,
    NHiTSBaseline,
)
from models.baselines.lgbm import LGBMBaseline
from models.baselines.xgboost import XGBoostBaseline
from models.baselines.arima import ARIMABaseline

__all__ = [
    "MSDGSTMambaXAI",
    "build_model",
    "LSTMBaseline",
    "GRUBaseline",
    "BiLSTMBaseline",
    "VanillaTransformer",
    "InformerBaseline",
    "TFTBaseline",
    "NHiTSBaseline",
    "LGBMBaseline",
    "XGBoostBaseline",
    "ARIMABaseline",
]
