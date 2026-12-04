"""Native-context and common-input contracts for paper-period model adapters."""

import pytest
import torch

from financial_ts.architectures.panel_regime import SelectiveMarketScan
from financial_ts.architectures.paper_financial import (
    PAPER_FINANCIAL_ARMS,
    CausalSSDScan,
    NativeMarketSSDPanelEncoder,
    build_paper_financial_model,
    native_market_context,
)


def panel(stocks=7, time=8):
    features = torch.randn(stocks, time, 221)
    market = torch.randn(time, 63)
    features[..., 158:] = market
    padding = torch.zeros(stocks, time, dtype=torch.bool)
    return features, padding, market


def test_context_recovers_native_broadcast_channels_without_stock_factor_moments():
    torch.manual_seed(41)
    features, padding, market = panel()
    padding[0, :4] = True
    padding[:, 5] = True
    features[padding] = torch.nan
    context, missing = native_market_context(features, padding)
    torch.testing.assert_close(context[~missing], market[~missing])
    assert missing.tolist() == [False, False, False, False, False, True, False, False]
    torch.testing.assert_close(context[missing], torch.zeros(1, 63))
    features[..., :158] *= 100
    changed, _ = native_market_context(features, padding)
    torch.testing.assert_close(changed, context, atol=0, rtol=0)


def test_gap_aware_scan_reuses_recurrence_and_preserves_causal_calendar_positions():
    torch.manual_seed(43)
    original = SelectiveMarketScan(63, 16, 4, 8).double()
    scan = CausalSSDScan(63, 16, 4, 8).double()
    scan.load_state_dict(original.state_dict())
    context = torch.randn(8, 63, dtype=torch.float64)
    torch.testing.assert_close(scan(context), original(context), atol=0, rtol=0)
    changed = context.clone()
    changed[5:] += 30
    torch.testing.assert_close(scan(changed)[:5], scan(context)[:5], atol=0, rtol=0)
    padding = torch.zeros(8, dtype=torch.bool)
    padding[3] = True
    expected = scan(context, padding)
    changed = context.clone()
    changed[3] = torch.nan
    torch.testing.assert_close(scan(changed, padding), expected, atol=0, rtol=0)
    torch.testing.assert_close(expected[3], torch.zeros(16, dtype=torch.float64))
    assert not torch.allclose(expected[4:], scan(context[~padding])[3:])


def test_native_panel_is_permutation_equivariant_and_handles_missing_rows_with_gradients():
    torch.manual_seed(47)
    torch.set_num_threads(1)
    model = NativeMarketSSDPanelEncoder().eval()
    features, padding, _ = panel()
    padding[0] = True
    padding[:, 2] = True
    padding[1, -1] = True
    features[padding] = torch.nan
    permutation = torch.tensor([4, 0, 2, 6, 1, 5, 3])
    parts = model.components(features, padding)
    predicted = parts["prediction"]
    assert predicted.shape == (7,) and predicted[0] == 0
    assert torch.isfinite(predicted).all()
    torch.testing.assert_close(model(features[permutation], padding[permutation]),
                               predicted[permutation], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(parts["factor_gates"].sum(-1), torch.full((8,), 158.))
    target = torch.randn_like(predicted)
    (predicted - target).square().mean().backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
    assert model.scan.projection.weight.grad.abs().sum() > 0
    assert model.projection.weight.grad.abs().sum() > 0
    assert model.cross[0].self_attn.in_proj_weight.grad.abs().sum() > 0


@pytest.mark.parametrize("name", PAPER_FINANCIAL_ARMS)
def test_every_arm_uses_same_221_input_eight_session_scalar_contract(name):
    torch.manual_seed(53)
    torch.set_num_threads(1)
    model = build_paper_financial_model(name).train()
    features, padding, _ = panel()
    padding[0, :3] = True
    target = torch.randn(7)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for _ in range(2):
        optimizer.zero_grad()
        (model(features, padding) - target).square().mean().backward()
        optimizer.step()
    model.eval()
    predicted = model(features, padding)
    assert predicted.shape == (7,) and torch.isfinite(predicted).all()
    changed = features.clone()
    changed[padding] = torch.nan
    torch.testing.assert_close(model(changed, padding), predicted, atol=0, rtol=0)
    future = torch.full((7, 4, 221), torch.nan)
    longer = torch.cat((changed, future), dim=1)
    longer_mask = torch.cat((padding, torch.zeros(7, 4, dtype=torch.bool)), dim=1)
    torch.testing.assert_close(model(longer, longer_mask, cutoff=7), predicted, atol=0, rtol=0)
    with pytest.raises(ValueError, match="221"):
        model(features[..., :-1], padding)


def test_short_window_preserves_archived_mixer_and_moe_scales_and_explicit_innovation_scales():
    for name in ("mira_mixer", "mira_linear_moe"):
        model = build_paper_financial_model(name).model
        assert model.d_feat == 221 and model.scales == (1, 4, 16, 32)
    for name in ("mira_innovation", "mira_innovation_mean",
                 "mira_innovation_static", "mira_innovation_normalized"):
        model = build_paper_financial_model(name).model
        assert model.anchor.window_size == 8 and model.innovation.scales == (4, 8)


def test_all_arms_keep_finite_forecasts_for_entirely_missing_histories():
    features = torch.full((3, 8, 221), torch.nan)
    padding = torch.ones(3, 8, dtype=torch.bool)
    for name in PAPER_FINANCIAL_ARMS:
        model = build_paper_financial_model(name).eval()
        predicted = model(features, padding)
        assert predicted.shape == (3,) and torch.isfinite(predicted).all(), name
