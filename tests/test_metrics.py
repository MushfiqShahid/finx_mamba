"""Evaluation-metric sanity checks."""
import numpy as np
from evaluation.metrics import (
    evaluate_all_metrics, rmse, mae, r2, directional_accuracy,
)

H = [1, 5, 10, 21]
NAMES = ["a", "b", "c"]


def test_perfect_prediction():
    rng = np.random.default_rng(0)
    y = rng.standard_normal((50, 3, 4)) * 0.02
    res = evaluate_all_metrics(y.copy(), y.copy(), H, NAMES)
    for nm in NAMES:
        d = res[nm][1]
        assert d["rmse"] < 1e-6
        assert d["mae"] < 1e-6
        assert d["r2"] > 0.999
        assert d["directional_accuracy"] > 0.99


def test_metric_helpers_basic():
    yt = np.array([0.01, -0.02, 0.03, -0.01])
    yp = np.array([0.012, -0.018, 0.025, -0.005])
    assert rmse(yt, yp) >= 0
    assert mae(yt, yp) >= 0
    assert directional_accuracy(yt, yp) == 1.0      # all signs match


def test_directional_accuracy_opposite():
    yt = np.array([0.01, 0.02, 0.03])
    yp = -yt
    assert directional_accuracy(yt, yp) == 0.0
