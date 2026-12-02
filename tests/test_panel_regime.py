import pytest
import torch

from financial_ts.architectures.panel_regime import (
    PanelRegimeForecaster,
    SelectiveMarketScan,
    rank_position_loss,
)


def test_scan_prefix_is_causal():
    torch.manual_seed(42)
    scan = SelectiveMarketScan(12, 16, 4, 4)
    x = torch.randn(8, 12)
    changed = x.clone()
    changed[5:] += 10
    torch.testing.assert_close(scan(x)[:5], scan(changed)[:5])


@pytest.mark.parametrize("mode,experts", [("static", 1), ("scan", 1), ("mira_r", 3)])
def test_panel_permutation_padding_and_gradients(mode, experts):
    torch.manual_seed(42)
    model = PanelRegimeForecaster(6, 16, 4, 2, 4, mode=mode, experts=experts)
    x = torch.randn(7, 8, 6)
    padding = torch.zeros(7, 8, dtype=torch.bool)
    padding[:, :2] = True
    padding[0, 2:4] = True
    perm = torch.tensor([4, 0, 2, 6, 1, 5, 3])
    model.eval()
    pred = model(x, padding)
    torch.testing.assert_close(model(x[perm], padding[perm]), pred[perm], atol=1e-5, rtol=1e-5)
    changed = x.clone()
    changed[padding] = 10000
    torch.testing.assert_close(model(changed, padding), pred)
    loss = rank_position_loss(pred, torch.arange(7, dtype=pred.dtype))
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_rank_loss_ties_constant_and_permutation():
    p = torch.tensor([0.1, 0.2, 0.3, 0.4], requires_grad=True)
    y = torch.tensor([1., 2., 2., 3.])
    perm = torch.tensor([3, 2, 0, 1])
    torch.testing.assert_close(rank_position_loss(p, y), rank_position_loss(p[perm], y[perm]))
    loss = rank_position_loss(p, torch.ones(4))
    loss.backward()
    assert torch.isfinite(p.grad).all()
