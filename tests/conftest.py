import numpy as np
import pytest

HORIZONS = [1, 5, 10, 21]


@pytest.fixture
def small_cfg():
    """Minimal config sufficient to build the model quickly on CPU."""
    return {
        "model": {
            "hidden_dim": 16, "graph_hidden_dim": 8,
            "num_attention_heads": 2, "attention_rank": 4,
            "wavelet": {"type": "db4", "levels": 2},
            "mamba": {"d_model": 16, "d_state": 8, "d_conv": 3, "expand": 2, "num_blocks": 1},
            "dropout": {"embedding": 0.0, "fusion": 0.0},
            "use_sparsemax": True,
        },
        "sequence": {"lookback": 16, "horizons": HORIZONS},
        "data": {"lookback": 16, "horizons": HORIZONS, "train_ratio": 0.7, "val_ratio": 0.1},
        "training": {"seed": 0, "batch_size": 8, "device": "cpu",
                     "optimizer": {"name": "adamw", "lr": 1e-3, "weight_decay": 1e-4},
                     "loss": {}},
    }


@pytest.fixture
def synthetic_panel():
    """(T, N, F) synthetic feature panel with a known close column (idx 3)."""
    rng = np.random.default_rng(0)
    T, N, F = 200, 4, 67
    data = rng.standard_normal((T, N, F)).astype(np.float32)
    # close column = smooth positive random walk so log-returns are well-defined
    base = 100 + np.cumsum(rng.standard_normal((T, N)) * 0.5, axis=0)
    data[:, :, 3] = (base - base.min() + 50).astype(np.float32)   # close
    data[:, :, 4] = rng.uniform(1e6, 5e6, (T, N)).astype(np.float32)  # volume
    return data
