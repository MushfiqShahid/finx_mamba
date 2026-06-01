"""Loss construction and differentiability."""
import torch
from training.losses import build_criterion


def test_loss_scalar_and_backward():
    crit = build_criterion({"training": {"loss": {}}})
    pred = torch.randn(4, 3, 4, requires_grad=True)
    target = torch.randn(4, 3, 4)
    out = crit(pred, target)
    loss = out["total"] if isinstance(out, dict) else (out[0] if isinstance(out, tuple) else out)
    loss = loss.squeeze()
    assert loss.numel() == 1 and torch.isfinite(loss)
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
