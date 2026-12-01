"""Behavioral contracts for the explicit 2026-inspired research architectures."""

import copy
import math

import pytest
import torch

from financial_ts.architectures.research2026 import (
    RESEARCH_ENCODERS,
    ProgressivePatchMixerEncoder,
    SpectralRegimeMoEEncoder,
    build_research_encoder,
)


def make_model(name, **kwargs):
    return build_research_encoder(
        name,
        d_feat=4,
        d_model=8,
        nhead=2,
        num_layers=1,
        dropout=0,
        window_size=32,
        **kwargs,
    )


@pytest.mark.parametrize("name", RESEARCH_ENCODERS)
def test_forecasts_are_finite_for_singleton_partial_and_empty_histories(name):
    model = make_model(name).eval()
    for length in (1, 13, 32, 47):
        x = torch.randn(2, length, 4)
        missing = torch.zeros(2, length, dtype=torch.bool)
        missing[0] = True
        x[missing] = torch.nan
        out = model(x, missing)
        assert out.shape == (2,)
        assert torch.isfinite(out).all()
        assert torch.isfinite(model.forward_features(x, missing)).all()


@pytest.mark.parametrize("name", RESEARCH_ENCODERS)
def test_missing_values_and_extra_left_padding_cannot_affect_predictions(name):
    torch.manual_seed(123)
    model = make_model(name).eval()
    x = torch.randn(3, 27, 4)
    missing = torch.zeros(3, 27, dtype=torch.bool)
    missing[0, :9] = True
    missing[1, 7:10] = True
    expected = model(x, missing)
    corrupted = x.clone()
    corrupted[missing] = torch.nan
    torch.testing.assert_close(model(corrupted, missing), expected, rtol=0, atol=0)
    padded = torch.cat((torch.full((3, 8, 4), torch.nan), x), dim=1)
    mask = torch.cat((torch.ones(3, 8, dtype=torch.bool), missing), dim=1)
    torch.testing.assert_close(model(padded, mask), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name", RESEARCH_ENCODERS)
def test_evaluation_is_deterministic_and_independent_of_other_stocks(name):
    torch.manual_seed(11)
    model = make_model(name).eval()
    x = torch.randn(5, 32, 4)
    missing = torch.zeros(5, 32, dtype=torch.bool)
    before = torch.get_rng_state().clone()
    expected = model(x, missing)
    torch.testing.assert_close(model(x, missing), expected, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), before)
    torch.testing.assert_close(model(x[:1], missing[:1]), expected[:1], rtol=1e-5, atol=1e-6)
    order = torch.tensor([3, 0, 4, 1, 2])
    torch.testing.assert_close(model(x[order], missing[order]), expected[order])


def test_progressive_patch_representations_cannot_read_later_patch_values():
    torch.manual_seed(12)
    model = make_model("progressive_patch_mixer").eval()
    x = torch.randn(2, 32, 4)
    missing = torch.zeros(2, 32, dtype=torch.bool)
    expected = model.patch_mixer.scale_features(model.projection(x), missing)
    changed = x.clone()
    changed[:, 16:] *= 90
    actual = model.patch_mixer.scale_features(model.projection(changed), missing)
    for (original, _, ends), (perturbed, _, _) in zip(expected, actual, strict=True):
        torch.testing.assert_close(original[:, ends < 16], perturbed[:, ends < 16])
        assert not torch.allclose(original[:, ends >= 16], perturbed[:, ends >= 16])


def test_fourier_bands_distinguish_known_low_middle_and_high_frequencies():
    model = SpectralRegimeMoEEncoder(d_feat=4, d_model=4, nhead=2, dropout=0).eval()
    with torch.no_grad():
        model.projection.weight.copy_(torch.eye(4))
    time = torch.arange(32, dtype=torch.float32)
    signals = torch.stack([torch.cos(2 * math.pi * k * time / 32) for k in (2, 8, 14)])
    x = signals[:, :, None].expand(-1, -1, 4).contiguous()
    _, _, powers, _ = model._views(x, torch.zeros(3, 32, dtype=torch.bool))
    assert powers.argmax(dim=-1).tolist() == [0, 1, 2]
    assert (powers.max(dim=-1).values > 1000 * powers.min(dim=-1).values).all()


@pytest.mark.parametrize("name", ("spectral_regime_moe", "spectral_patch_moe"))
def test_spectral_gate_is_normalized_and_uses_observed_inputs(name):
    torch.manual_seed(13)
    model = make_model(name).eval()
    x = torch.randn(4, 32, 4)
    x[1] = 9 * x[0]
    missing = torch.zeros(4, 32, dtype=torch.bool)
    weights = model.routing_weights(x, missing)
    assert weights.shape == (4, 3)
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(4))
    assert (weights >= 0).all()
    assert not torch.allclose(weights[0], weights[1])


@pytest.mark.parametrize("name", RESEARCH_ENCODERS)
def test_training_reaches_new_components_and_state_dict_replays(name):
    torch.manual_seed(14)
    torch.set_num_threads(2)
    model = make_model(name)
    x = torch.randn(24, 32, 4)
    missing = torch.zeros(24, 32, dtype=torch.bool)
    target = 0.5 * x[:, -1, 0] - 0.3 * x[:, -4:, 1].mean(dim=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    initial = copy.deepcopy(model.state_dict())
    for _ in range(6):
        optimizer.zero_grad()
        loss = (model(x, missing) - target).square().mean()
        loss.backward()
        optimizer.step()
    expected_paths = ["projection.weight", "linear_head.weight", "residual_gain"]
    if isinstance(model, SpectralRegimeMoEEncoder):
        expected_paths += ["gate.0.weight", "expert_hidden.0.0.weight", "expert_heads.0.weight"]
    else:
        expected_paths += ["residual_head.weight"]
    if model.patch_mixer is not None:
        expected_paths += ["patch_mixer.pooling.0", "patch_mixer.stages.1.0.temporal.weight"]
    parameters = dict(model.named_parameters())
    for key in expected_paths:
        assert not torch.equal(initial[key], parameters[key]), key
        assert parameters[key].grad is not None, key
        assert torch.isfinite(parameters[key].grad).all(), key
        assert parameters[key].grad.abs().sum() > 0, key
    model.eval()
    expected = model(x, missing)
    restored = make_model(name).eval()
    restored.load_state_dict(copy.deepcopy(model.state_dict()))
    torch.testing.assert_close(restored(x, missing), expected, rtol=0, atol=0)


def test_direct_expert_supervision_reaches_an_expert_with_negligible_routing():
    torch.manual_seed(15)
    model = make_model("spectral_regime_moe", expert_loss_weight=0.2)
    with torch.no_grad():
        model.gate[-1].weight.zero_()
        model.gate[-1].bias.copy_(torch.tensor([0.0, 0.0, -80.0]))
    x = torch.randn(8, 32, 4)
    missing = torch.zeros(8, 32, dtype=torch.bool)
    target = torch.ones(8)
    model(x, missing)
    aux = model.supervised_auxiliary_loss(target, 0.75)
    assert aux.item() > 0
    aux.backward()
    assert model.expert_heads[2].weight.grad.abs().sum() > 1e-5
    # This loss must not backpropagate through or rely on the gate weights.
    assert model.gate[-1].weight.grad is None


def test_disabled_expert_loss_is_exactly_zero_and_requires_aligned_batch():
    model = make_model("spectral_regime_moe", expert_loss_weight=0)
    with pytest.raises(RuntimeError, match="preceding forward"):
        model.supervised_auxiliary_loss(torch.zeros(2), 1)
    model(torch.randn(2, 32, 4), torch.zeros(2, 32, dtype=torch.bool))
    assert model.supervised_auxiliary_loss(torch.zeros(2), 1).item() == 0
    with pytest.raises(ValueError, match="aligned"):
        model.supervised_auxiliary_loss(torch.zeros(3), 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window_size": 0},
        {"num_experts": 1},
        {"num_experts": 5},
        {"routing_temperature": 0},
        {"expert_loss_weight": -1},
        {"residual_gain_init": 0},
        {"residual_gain_init": 1},
    ],
)
def test_spectral_configuration_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        SpectralRegimeMoEEncoder(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"patch_len": 0},
        {"patch_len": 3},
        {"interaction_dropout": 1},
        {"interaction_dropout": -0.1},
        {"window_size": 31},
    ],
)
def test_patch_configuration_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        ProgressivePatchMixerEncoder(**kwargs)


def test_research_factory_rejects_unknown_name():
    with pytest.raises(ValueError, match="Unknown"):
        build_research_encoder("unregistered")
