"""Scientific contracts for the isolated innovation-router candidate."""

import copy

import pytest
import torch

from financial_ts.architectures.innovation import (
    InnovationResidual,
    InnovationRouterEncoder,
    LinearWindowAnchor,
    affine_innovation,
)


def residual(**kwargs):
    return InnovationResidual(d_feat=3, d_model=8, **kwargs).double().eval()


def test_affine_extrapolation_is_fitted_on_earlier_observations_only():
    values = torch.tensor([[[1.0], [3.0], [5.0], [8.0]]], dtype=torch.float64)
    padding = torch.zeros(1, 4, dtype=torch.bool)
    innovation, valid, coverage = affine_innovation(values, padding, 4)
    torch.testing.assert_close(innovation, torch.tensor([[[0.0], [1.0]]], dtype=torch.float64))
    assert valid.all()
    torch.testing.assert_close(coverage, torch.ones(1, 2, dtype=torch.float64))
    mean_only = affine_innovation(values, padding, 4, detrend="mean")[0]
    torch.testing.assert_close(mean_only, torch.tensor([[[3.0], [6.0]]], dtype=torch.float64))


def test_correction_annihilates_affine_trends_and_ignores_added_affine_nuisance():
    torch.manual_seed(17)
    model = residual()
    time = torch.arange(32, dtype=torch.float64)[None, :, None]
    trend = torch.randn(4, 1, 3, dtype=torch.float64) + time * torch.randn(4, 1, 3, dtype=torch.float64)
    padding = torch.zeros(4, 32, dtype=torch.bool)
    parts = model.components(trend, padding)
    for value in parts["innovations"]:
        torch.testing.assert_close(value, torch.zeros_like(value), atol=1e-12, rtol=0)
    torch.testing.assert_close(parts["correction"], torch.zeros(4, 1, dtype=torch.float64), atol=1e-12, rtol=0)
    noise = torch.randn_like(trend)
    original = model(noise, padding)
    assert original.abs().sum() > 1e-8  # A zero or disconnected expert cannot pass this check.
    torch.testing.assert_close(model(noise + trend, padding), original, atol=1e-12, rtol=1e-10)


def test_gaps_keep_session_positions_and_masked_values_cannot_change_output():
    torch.manual_seed(19)
    model = residual(output_dim=7)
    time = torch.arange(32, dtype=torch.float64)[None, :, None]
    values = (2 + 3 * time).expand(2, 32, 3).clone()
    padding = torch.zeros(2, 32, dtype=torch.bool)
    padding[:, [2, 5, 11, 18, 25]] = True
    expected = model(values, padding)
    torch.testing.assert_close(expected, torch.zeros(2, 7, dtype=torch.float64), atol=1e-12, rtol=0)
    values[padding] = torch.nan
    torch.testing.assert_close(model(values, padding), expected, atol=0, rtol=0)
    all_missing = torch.ones_like(padding)
    parts = model.components(torch.full_like(values, torch.nan), all_missing)
    torch.testing.assert_close(parts["correction"], torch.zeros_like(expected), atol=0, rtol=0)
    torch.testing.assert_close(parts["routing_weights"], torch.zeros(2, 4, dtype=torch.float64))


def test_short_history_disables_unsupported_scales_and_left_padding_is_inert():
    torch.manual_seed(21)
    model = residual()
    values = torch.randn(2, 4, 3, dtype=torch.float64)
    padding = torch.zeros(2, 4, dtype=torch.bool)
    parts = model.components(values, padding)
    torch.testing.assert_close(parts["routing_weights"], torch.tensor([[1., 0., 0., 0.]]).double().expand(2, -1))
    padded_values = torch.cat((torch.full((2, 9, 3), torch.nan, dtype=torch.float64), values), dim=1)
    padded_mask = torch.cat((torch.ones(2, 9, dtype=torch.bool), padding), dim=1)
    torch.testing.assert_close(model(padded_values, padded_mask), parts["correction"], atol=0, rtol=0)
    unsupported = model(values[:, :3], padding[:, :3])
    torch.testing.assert_close(unsupported, torch.zeros(2, 1, dtype=torch.float64), atol=0, rtol=0)


@pytest.mark.parametrize("output_dim", [1, 12])
def test_declared_cutoff_excludes_future_values_even_when_they_are_nonfinite(output_dim):
    torch.manual_seed(23)
    model = InnovationRouterEncoder(d_feat=3, d_model=8, output_dim=output_dim).double().eval()
    with torch.no_grad():
        model.anchor.head.weight.normal_(0, 0.1)
    values = torch.randn(2, 40, 3, dtype=torch.float64)
    padding = torch.zeros(2, 40, dtype=torch.bool)
    expected = model(values[:, :24], padding[:, :24])
    values[:, 24:] = torch.nan
    actual = model(values, padding, cutoff=23)
    assert actual.shape == ((2,) if output_dim == 1 else (2, output_dim))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    with pytest.raises(ValueError, match="Observed"):
        model(values, padding)


def test_amplitude_ablation_and_static_routing_have_the_registered_effects():
    torch.manual_seed(29)
    raw = residual()
    normalized = residual(value_mode="normalized")
    normalized.load_state_dict(copy.deepcopy(raw.state_dict()))
    values = torch.randn(8, 32, 3, dtype=torch.float64)
    padding = torch.zeros(8, 32, dtype=torch.bool)
    # This finite-amplitude check lies above the declared numerical floor.
    torch.testing.assert_close(raw(7 * values, padding), 7 * raw(values, padding), rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(normalized(7 * values, padding), normalized(values, padding), rtol=1e-10, atol=1e-12)
    assert not torch.allclose(raw(values, padding), normalized(values, padding))
    static = residual(routing="static")
    torch.testing.assert_close(static.components(values, padding)["routing_weights"],
                               torch.full((8, 4), .25, dtype=torch.float64))
    dynamic_weights = raw.components(values, padding)["routing_weights"]
    assert not torch.allclose(dynamic_weights[0], dynamic_weights[1])
    torch.testing.assert_close(dynamic_weights.sum(dim=1), torch.ones(8, dtype=torch.float64))


def test_both_branches_and_router_learn_and_replay_numerical_state():
    torch.manual_seed(31)
    torch.set_num_threads(2)
    model = InnovationRouterEncoder(d_feat=3, d_model=8, output_dim=6, dropout=0)
    values = torch.randn(16, 32, 3)
    padding = torch.zeros(16, 32, dtype=torch.bool)
    target = torch.randn(16, 6)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    for _ in range(3):
        optimizer.zero_grad()
        (model(values, padding) - target).square().mean().backward()
        optimizer.step()
    parameters = dict(model.named_parameters())
    for name in ("anchor.head.weight", "innovation.projection.weight",
                 "innovation.gate.0.weight", "innovation.temporal_pooling.0",
                 "innovation.expert_hidden.0.0.weight", "innovation.expert_heads.0.weight"):
        gradient = parameters[name].grad
        assert gradient is not None and torch.isfinite(gradient).all(), name
        assert gradient.abs().sum() > 0, name
    model.eval()
    clone = InnovationRouterEncoder(d_feat=3, d_model=8, output_dim=6, dropout=0).eval()
    clone.load_state_dict(copy.deepcopy(model.state_dict()))
    torch.testing.assert_close(clone(values, padding), model(values, padding), atol=0, rtol=0)
    components = model.components(values, padding)
    torch.testing.assert_close(components["prediction"], components["anchor"] + components["correction"])


def test_linear_anchor_is_a_separately_trainable_control():
    model = LinearWindowAnchor(d_feat=3, window_size=32, output_dim=4)
    values = torch.randn(2, 32, 3)
    padding = torch.zeros(2, 32, dtype=torch.bool)
    torch.testing.assert_close(model(values, padding), torch.zeros(2, 4), atol=0, rtol=0)
    model(values, padding).sum().backward()
    assert model.head.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("options", [
    {"scales": [4, 4]}, {"scales": [3, 8]}, {"scales": [4, 64]}, {"scales": []},
    {"output_dim": 0}, {"detrend": "future"}, {"routing": "unknown"},
    {"value_mode": "unknown"}, {"normalization_floor": 0}, {"residual_gain_init": 1},
])
def test_invalid_research_configuration_is_rejected(options):
    with pytest.raises(ValueError):
        InnovationResidual(**options)


def test_invalid_cutoff_and_mask_are_rejected():
    model = residual()
    values = torch.randn(2, 8, 3, dtype=torch.float64)
    padding = torch.zeros(2, 8, dtype=torch.bool)
    for cutoff in (-1, 8, True, 1.5):
        with pytest.raises(ValueError, match="cutoff"):
            model(values, padding, cutoff=cutoff)
    with pytest.raises(ValueError, match="padding"):
        model(values, padding.float())
