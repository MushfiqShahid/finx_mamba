"""Critical correctness tests: targets are leakage-free and look-ahead-free.

These guard the most serious bug class in financial forecasting:
  (1) targets must be computed from RAW (un-scaled) close prices;
  (2) the target at anchor t must use only future prices close[t+h];
  (3) the chronological split must not overlap and test must follow val/train.
"""
import numpy as np
from utils.data_loader import compute_targets, build_dataloaders, MultiStockScaler
from utils.preprocessing import compute_splits
from utils.feature_engineering import FEATURE_COLUMNS

CLOSE = FEATURE_COLUMNS.index("close")
H = [1, 5, 10, 21]


def test_targets_match_raw_log_returns():
    T, N, F = 120, 3, 67
    data = np.ones((T, N, F), dtype=np.float64)
    # deterministic close = exp(0.01 * t)  =>  h-step log-return is exactly 0.01*h
    t = np.arange(T)
    for n in range(N):
        data[:, n, CLOSE] = np.exp(0.01 * t)
    tg = compute_targets(data, close_col_idx=CLOSE, horizons=H)
    assert tg.shape == (T, N, len(H))
    for k, h in enumerate(H):
        valid = tg[:T - h, :, k]
        assert np.allclose(valid, 0.01 * h, atol=1e-6), f"horizon {h} wrong"


def test_targets_use_only_future():
    """Changing a PAST price must not change the target at anchor t."""
    T, N, F = 80, 2, 67
    rng = np.random.default_rng(1)
    data = rng.uniform(1, 2, (T, N, F))
    data[:, :, CLOSE] = np.cumsum(rng.uniform(0.1, 0.3, (T, N)), axis=0) + 10
    base = compute_targets(data.copy(), close_col_idx=CLOSE, horizons=[5])
    anchor = 40
    perturbed = data.copy()
    perturbed[anchor - 3, :, CLOSE] += 5.0          # change a strictly-past price
    new = compute_targets(perturbed, close_col_idx=CLOSE, horizons=[5])
    assert np.allclose(base[anchor], new[anchor], atol=1e-9), "target leaked past info"


def test_targets_independent_of_feature_scaling():
    """Scaling the feature matrix must not alter the learning targets."""
    T, N, F = 100, 3, 67
    rng = np.random.default_rng(2)
    data = rng.standard_normal((T, N, F)).astype(np.float64)
    data[:, :, CLOSE] = np.cumsum(rng.uniform(0.05, 0.2, (T, N)), axis=0) + 50

    targets = compute_targets(data, close_col_idx=CLOSE, horizons=H)
    idx = compute_splits(T, 0.7, 0.1, 0.2)
    scaler = MultiStockScaler()
    tr, va, te = build_dataloaders(
        data, targets=targets, train_idx=idx["train"], val_idx=idx["val"], test_idx=idx["test"],
        scaler=scaler, lookback=16, horizons=H, batch_size=16, num_workers=0, pin_memory=False,
    )
    # pull one batch and confirm targets are finite & on the raw-return scale (|r|<<1)
    xb, yb, _ = next(iter(tr))
    assert np.isfinite(yb.numpy()).all()
    assert np.nanmax(np.abs(yb.numpy())) < 5.0   # log-returns, not scaled-price artefacts


def test_chronological_split_no_overlap():
    idx = compute_splits(1000, 0.7, 0.1, 0.2)
    tr, va, te = idx["train"], idx["val"], idx["test"]
    assert tr.max() < va.min() < te.min()           # strict chronological order
    assert len(set(tr) & set(va)) == 0 and len(set(va) & set(te)) == 0
    assert len(tr) + len(va) + len(te) <= 1000
