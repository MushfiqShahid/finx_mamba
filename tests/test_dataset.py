"""DataLoader construction and anchor bookkeeping."""
import numpy as np
from utils.data_loader import build_dataloaders, compute_targets, MultiStockScaler
from utils.preprocessing import compute_splits
from utils.feature_engineering import FEATURE_COLUMNS

CLOSE = FEATURE_COLUMNS.index("close")
H = [1, 5, 10, 21]


def _panel(T=200, N=4, F=67, seed=0):
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((T, N, F)).astype(np.float64)
    data[:, :, CLOSE] = np.cumsum(rng.uniform(0.05, 0.2, (T, N)), axis=0) + 50
    return data


def test_loaders_and_shapes():
    data = _panel()
    T = data.shape[0]
    targets = compute_targets(data, close_col_idx=CLOSE, horizons=H)
    idx = compute_splits(T, 0.7, 0.1, 0.2)
    scaler = MultiStockScaler()
    tr, va, te = build_dataloaders(
        data, targets=targets, train_idx=idx["train"], val_idx=idx["val"], test_idx=idx["test"],
        scaler=scaler, lookback=16, horizons=H, batch_size=16, num_workers=0, pin_memory=False,
    )
    xb, yb, _ = next(iter(tr))
    assert xb.shape[1:] == (4, 16, 67)
    assert yb.shape[1:] == (4, 4)


def test_anchor_close_are_raw_prices():
    data = _panel()
    T = data.shape[0]
    targets = compute_targets(data, close_col_idx=CLOSE, horizons=H)
    idx = compute_splits(T, 0.7, 0.1, 0.2)
    scaler = MultiStockScaler()
    _, _, te = build_dataloaders(
        data, targets=targets, train_idx=idx["train"], val_idx=idx["val"], test_idx=idx["test"],
        scaler=scaler, lookback=16, horizons=H, batch_size=16, num_workers=0, pin_memory=False,
    )
    ac = te.dataset.anchor_close
    assert ac.ndim == 2 and ac.shape[1] == 4
    assert (ac > 1.0).all()           # raw prices (~50+), not scaled values near 0
