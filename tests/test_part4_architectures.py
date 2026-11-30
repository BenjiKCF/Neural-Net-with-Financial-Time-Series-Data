"""Scientific controls for opt-in causal, recurrent and multi-horizon Mixers."""

import copy

import pytest
import torch

from financial_ts.architectures.financial import MultiScaleResidualMixerEncoder
from financial_ts.architectures.part4 import PART4_ARCHITECTURES, build_part4_network
from financial_ts.catalog import NEURAL_MODELS


def config(architecture="multiscale_residual_mixer", **kwargs):
    return {
        "architecture": architecture,
        "d_feat": 4,
        "d_model": 16,
        "nhead": 2,
        "num_layers": 2,
        "dropout": 0.0,
        "architecture_kwargs": kwargs,
    }


def activate_heads(model):
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "head" in name:
                parameter.normal_(0, 0.1)


def test_single_horizon_control_exactly_preserves_existing_mixer():
    dimensions = {key: value for key, value in config().items() if key not in {
        "architecture", "architecture_kwargs"
    }}
    torch.manual_seed(19)
    original = MultiScaleResidualMixerEncoder(**dimensions).eval()
    torch.manual_seed(19)
    control = build_part4_network(config(), (1,)).eval()
    assert original.state_dict().keys() == control.state_dict().keys()
    for name, tensor in original.state_dict().items():
        torch.testing.assert_close(control.state_dict()[name], tensor, rtol=0, atol=0)
    activate_heads(original)
    control.load_state_dict(original.state_dict())
    features = torch.randn(3, 19, 4)
    padding = torch.zeros(3, 19, dtype=torch.bool)
    torch.testing.assert_close(control(features, padding)[:, 0], original(features, padding), rtol=0, atol=0)
    full_config = config() | {"d_feat": 157, "d_model": 32, "num_layers": 1}
    assert sum(p.numel() for p in build_part4_network(full_config, (1,)).parameters()) == 10_137
    assert "mixer_moe" not in NEURAL_MODELS
    assert "looped_mixer" not in NEURAL_MODELS


@pytest.mark.parametrize("architecture", PART4_ARCHITECTURES)
@pytest.mark.parametrize("horizons", [(1,), (1, 5, 10)])
def test_forecast_shapes_missing_history_and_all_horizon_gradients(architecture, horizons):
    torch.manual_seed(23)
    model = build_part4_network(config(architecture), horizons)
    features = torch.randn(5, 12, 4)
    padding = torch.zeros(5, 12, dtype=torch.bool)
    prediction = model(features, padding)
    assert prediction.shape == (5, len(horizons))
    assert torch.isfinite(prediction).all()
    # Force distinct, nonzero errors even for the zero-initialized forecast heads.
    target = prediction.detach() + torch.arange(1, len(horizons) + 1)
    (prediction - target).square().mean().backward()
    heads = [(name, p) for name, p in model.named_parameters() if "head" in name and name.endswith("bias")]
    assert heads
    for name, parameter in heads:
        assert parameter.grad is not None, name
        assert parameter.grad.shape == (len(horizons),), name
        assert (parameter.grad.abs() > 0).all(), name
    model.eval()
    missing = model(torch.full_like(features, torch.nan), torch.ones_like(padding))
    assert missing.shape == prediction.shape
    assert torch.isfinite(missing).all()


@pytest.mark.parametrize("architecture", [name for name in PART4_ARCHITECTURES if name != "transformer"])
def test_causal_prefix_and_masked_padding_invariance_with_live_heads(architecture):
    torch.manual_seed(29)
    model = build_part4_network(config(architecture), (1, 5, 10)).eval()
    activate_heads(model)
    features = torch.randn(2, 19, 4)
    padding = torch.zeros(2, 19, dtype=torch.bool)
    padding[0, :4] = True
    hidden = model.forward_features(features, padding)
    future_changed = features.clone()
    future_changed[:, 11:] *= 19
    changed_hidden = model.forward_features(future_changed, padding)
    torch.testing.assert_close(hidden[:, :11], changed_hidden[:, :11], rtol=1e-5, atol=1e-6)
    assert not torch.allclose(hidden[:, 11:], changed_hidden[:, 11:])
    expected = model(features, padding)
    masked_changed = features.clone()
    masked_changed[padding] = torch.nan
    torch.testing.assert_close(model(masked_changed, padding), expected)
    left_padded = torch.cat((torch.full((2, 5, 4), torch.nan), features), dim=1)
    left_mask = torch.cat((torch.ones(2, 5, dtype=torch.bool), padding), dim=1)
    torch.testing.assert_close(model(left_padded, left_mask), expected, rtol=1e-5, atol=1e-6)
    if "moe" in architecture:
        torch.testing.assert_close(
            model.routing_weights(features, padding)[:, :11],
            model.routing_weights(future_changed, padding)[:, :11],
            rtol=1e-5,
            atol=1e-6,
        )


@pytest.mark.parametrize("architecture", ["looped_mixer", "looped_mixer_moe"])
def test_loop_count_reuses_parameters_but_changes_actual_computation(architecture):
    torch.manual_seed(31)
    one = build_part4_network(config(architecture, loop_steps=1), (1, 5, 10)).eval()
    activate_heads(one)
    many = build_part4_network(config(architecture, loop_steps=4), (1, 5, 10)).eval()
    many.load_state_dict(copy.deepcopy(one.state_dict()))
    assert sum(p.numel() for p in one.parameters()) == sum(p.numel() for p in many.parameters())
    assert one.state_dict().keys() == many.state_dict().keys()
    assert len(many.blocks) == config()["num_layers"]
    # Hooks prove each unique block is applied repeatedly, rather than a stack
    # of separately initialized block copies having the same nominal depth.
    calls = []
    handles = [block.register_forward_hook(lambda *args, i=i: calls.append(i)) for i, block in enumerate(many.blocks)]
    features = torch.randn(3, 15, 4)
    padding = torch.zeros(3, 15, dtype=torch.bool)
    prediction = many(features, padding)
    assert calls == [0, 1] * 4
    for handle in handles:
        handle.remove()
    assert not torch.allclose(prediction, one(features, padding))


@pytest.mark.parametrize("architecture", ["mixer_moe", "looped_mixer_moe"])
def test_routing_is_normalized_data_dependent_and_all_components_learn(architecture):
    torch.manual_seed(37)
    model = build_part4_network(config(architecture, num_experts=3), (1, 5, 10))
    features = torch.randn(10, 12, 4)
    features[1] = features[0] * 7
    padding = torch.zeros(10, 12, dtype=torch.bool)
    weights = model.routing_weights(features, padding)
    assert weights.shape == (10, 12, 3)
    assert (weights >= 0).all()
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(10, 12))
    assert not torch.allclose(weights[0, -1], weights[1, -1])
    target = torch.stack((features[:, -1, 0], features[:, -4:, 1].mean(dim=1), features[:, :, 2].mean(dim=1)), dim=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(4):
        optimizer.zero_grad()
        prediction = model(features, padding)
        loss = (prediction - target).square().mean() + 0.01 * model.aux_loss
        loss.backward()
        optimizer.step()
    assert model.aux_loss.ndim == 0 and torch.isfinite(model.aux_loss)
    names = dict(model.named_parameters())
    assert "linear_head.weight" not in names and "residual_head.weight" not in names
    for name in [
        "projection.weight", "blocks.0.temporal.weight", "regime_gate.0.weight",
        "regime_gate.2.weight", *[f"expert_residual_heads.{i}.weight" for i in range(3)],
        *[f"expert_linear_heads.{i}.weight" for i in range(3)],
    ]:
        gradient = names[name].grad
        assert gradient is not None and torch.isfinite(gradient).all(), name
        assert gradient.abs().sum() > 0, name
    model.eval()
    restored = build_part4_network(config(architecture, num_experts=3), (1, 5, 10)).eval()
    restored.load_state_dict(copy.deepcopy(model.state_dict()))
    torch.testing.assert_close(restored(features, padding), model(features, padding), rtol=0, atol=0)


@pytest.mark.parametrize("horizons", [(), (0,), (True,), (5, 1), (1, 1), (1.0,), "1"])
def test_bad_horizons_are_rejected(horizons):
    with pytest.raises(ValueError, match="horizons"):
        build_part4_network(config(), horizons)


@pytest.mark.parametrize("architecture,kwargs", [
    ("transformer", {"loop_steps": 2}),
    ("multiscale_residual_mixer", {"num_experts": 3}),
    ("mixer_moe", {"num_experts": True}),
    ("mixer_moe", {"num_experts": 0}),
    ("looped_mixer", {"loop_steps": 0}),
    ("looped_mixer", {"loop_steps": 2.5}),
    ("looped_mixer_moe", {"unknown": 2}),
])
def test_bad_architecture_kwargs_are_rejected(architecture, kwargs):
    with pytest.raises(ValueError):
        build_part4_network(config(architecture, **kwargs), (1,))
