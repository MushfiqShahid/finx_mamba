"""Genuine-implementation tests for the three architectural novelties."""
import torch
from models.components.dare import sparsemax
from models.components.wgmsp import DWT1D
from models.components.mamba_block import ConditionedMambaBlock


def test_sparsemax_is_sparse_and_normalised():
    z = torch.tensor([[3.0, 1.0, 0.2, -1.0, 0.1, 2.5, -0.3, 0.05, 1.2, 0.4]])
    p = sparsemax(z, dim=-1)
    assert torch.allclose(p.sum(-1), torch.ones(1), atol=1e-5)
    assert (p == 0).sum().item() > 0           # genuine exact zeros
    assert (p >= 0).all()


def test_sparsemax_differentiable():
    z = torch.randn(4, 10, requires_grad=True)
    sparsemax(z, dim=-1).sum().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()


def test_dwt_multilevel_finite():
    dwt = DWT1D(levels=2, wavelet="db4")
    x = torch.randn(2, 8, 64)                  # (B, C, L)
    coeffs = dwt(x, target_len=64)             # list of (approx, detail) per level
    assert len(coeffs) == 2
    for approx, detail in coeffs:
        assert approx.shape == (2, 8, 64) and detail.shape == (2, 8, 64)
        assert torch.isfinite(approx).all() and torch.isfinite(detail).all()
    # different scales carry different information
    assert not torch.allclose(coeffs[0][1], coeffs[1][1], atol=1e-5)


def test_conditioned_mamba_shape_and_grad():
    blk = ConditionedMambaBlock(d_model=16, d_state=8, d_conv=3, expand=2,
                                num_blocks=1, graph_hidden_dim=8)
    x = torch.randn(2, 3, 16, 16, requires_grad=True)
    z_graph = torch.randn(2, 3, 8)
    y = blk(x, z_graph)
    assert y.shape == (2, 3, 16, 16)
    y.pow(2).mean().backward()
    assert torch.isfinite(x.grad).all()


def test_mamba_uses_graph_conditioning():
    """Different graph context must change the Mamba output (genuine conditioning)."""
    torch.manual_seed(0)
    blk = ConditionedMambaBlock(d_model=16, d_state=8, d_conv=3, expand=2,
                                num_blocks=1, graph_hidden_dim=8).eval()
    x = torch.randn(2, 3, 16, 16)
    with torch.no_grad():
        y1 = blk(x, torch.zeros(2, 3, 8))
        y2 = blk(x, torch.ones(2, 3, 8) * 3.0)
    assert not torch.allclose(y1, y2, atol=1e-5)
