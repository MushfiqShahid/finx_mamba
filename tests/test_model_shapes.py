"""Forward/backward shapes, attention maps, and ablation switches."""
import numpy as np
import torch
from models.novel_architecture import build_model


def test_forward_backward(small_cfg):
    m = build_model(small_cfg)
    x = torch.randn(3, 4, 16, 67)
    y = m(x)
    assert y.shape == (3, 4, 4), y.shape
    loss = y.pow(2).mean()
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads, "no gradients produced"
    assert all(torch.isfinite(g).all() for g in grads)


def test_attention_maps(small_cfg):
    m = build_model(small_cfg)
    x = torch.randn(2, 4, 16, 67)
    ex = m.get_attention_maps(x)
    assert ex["adjacency"].shape == (2, 4, 4)
    # rows of the adjacency are a (sparse) distribution -> sum to 1
    row_sums = ex["adjacency"].sum(-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4)
    assert ex["fused"].shape[0] == 2 and ex["fused"].shape[1] == 4


def test_ablation_switches_change_output(small_cfg):
    torch.manual_seed(0)
    x = torch.randn(2, 4, 16, 67)
    full = build_model(small_cfg)
    with torch.no_grad():
        y_full = full(x)
    for flag in ("use_wgmsp", "use_dare", "use_mamba"):
        cfg = {**small_cfg, "model": {**small_cfg["model"], flag: False}}
        m = build_model(cfg)
        # copy shared weights where possible so the *only* difference is the bypass
        m.load_state_dict(full.state_dict(), strict=False)
        with torch.no_grad():
            y = m(x)
        assert y.shape == y_full.shape
        assert not torch.allclose(y, y_full), f"{flag}=False did not change output"
