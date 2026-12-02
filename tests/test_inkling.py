"""Behavioral checks for MIRA's Inkling middle-block/message-loop adaptation.

These test the recurrence's observable invariants and independently calculated
reader/gate examples, rather than just reproducing the encoder's forward code.
"""

import math

import pytest

torch = pytest.importorskip("torch")

from financial_ts.architectures.inkling import (  # noqa: E402
    AttentionResidual,
    Inkling2MiniEncoder,
    MessageGate,
)


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def _model(**kwargs):
    torch.manual_seed(17)
    dimensions = dict(d_feat=5, d_model=16, nhead=2, num_layers=1, dropout=0, gate_rank=4)
    dimensions.update(kwargs)
    return Inkling2MiniEncoder(**dimensions)


def _open_messages(model, branch=None):
    """Open selected learned gain paths while retaining identity keep paths."""
    with torch.no_grad():
        for block in model.core_blocks:
            for layer in block.layers:
                for name, gate in layer.message_gates.items():
                    if branch is None or name == branch:
                        torch.nn.init.normal_(gate.message_gate_proj.weight, std=0.15)


def test_depth_reader_matches_hand_calculated_normalized_softmax_mix():
    reader = AttentionResidual(2, num_queries=1).double()
    # Orthogonal inputs deliberately have unequal lengths. The read must use
    # normalized VALUES as well as normalized attention keys.
    blocks = (torch.tensor([[[3.0, 0.0]]]), torch.tensor([[[0.0, 4.0]]]))
    blocks = tuple(block.double() for block in blocks)
    with torch.no_grad():
        reader.query.copy_(torch.tensor([[0.0, math.log(2.0)]], dtype=torch.float64))
    first = 3.0 / math.sqrt(9.0 / 2.0 + 1e-6)
    second = 4.0 / math.sqrt(16.0 / 2.0 + 1e-6)
    ratio = math.exp(math.log(2.0) * second / math.sqrt(2.0))
    expected = torch.tensor(
        [[[[first / (1.0 + ratio), second * ratio / (1.0 + ratio)]]]],
        dtype=torch.float64,
    )
    torch.testing.assert_close(reader(blocks), expected, rtol=1e-7, atol=1e-7)


def test_zero_query_reads_mean_of_normalized_blocks():
    reader = AttentionResidual(2, num_queries=3).double()
    blocks = (
        torch.tensor([[[2.0, 0.0]]], dtype=torch.float64),
        torch.tensor([[[0.0, -6.0]]], dtype=torch.float64),
    )
    expected = torch.tensor(
        [1.0 / math.sqrt(2.0 + 1e-6), -3.0 / math.sqrt(18.0 + 1e-6)],
        dtype=torch.float64,
    ).reshape(1, 1, 1, 2).expand(1, 1, 3, 2)
    torch.testing.assert_close(reader(blocks), expected, rtol=1e-7, atol=1e-7)


def test_message_gate_matches_hand_calculated_keep_and_gain_equation():
    gate = MessageGate(2, 1).double()
    x = torch.tensor([[[1.0, 2.0]]], dtype=torch.float64)
    message = torch.tensor([[[3.0, -1.0]]], dtype=torch.float64)
    with torch.no_grad():
        gate.down_proj.weight.copy_(torch.tensor([[0.2, -0.4, 0.7, 0.1]]))
        gate.forget_gate_proj.weight.copy_(torch.tensor([[0.3], [-0.8]]))
        gate.message_gate_proj.weight.copy_(torch.tensor([[0.4], [0.6]]))
    x_norm = math.sqrt(2.5 + 1e-6)
    message_norm = math.sqrt(5.0 + 1e-6)
    z = (0.2 - 0.8) / x_norm + (2.1 - 0.1) / message_norm
    expected = torch.tensor(
        [[[
            1.0 - math.tanh(0.3 * z) + 3.0 * math.tanh(0.4 * z),
            2.0 * (1.0 - math.tanh(-0.8 * z)) - math.tanh(0.6 * z),
        ]]],
        dtype=torch.float64,
    )
    torch.testing.assert_close(gate(x, message), expected, rtol=1e-7, atol=1e-7)


def test_message_gate_starts_as_identity_and_can_learn_to_open():
    torch.manual_seed(8)
    gate = MessageGate(4, 2)
    x, message = torch.randn(2, 3, 4), torch.randn(2, 3, 4)
    output = gate(x, message)
    torch.testing.assert_close(output, x, rtol=0, atol=0)
    assert gate.down_proj.weight.abs().sum() > 0
    assert not gate.forget_gate_proj.weight.any()
    assert not gate.message_gate_proj.weight.any()
    output.square().sum().backward()
    assert gate.message_gate_proj.weight.grad.abs().sum() > 0
    assert gate.forget_gate_proj.weight.grad.abs().sum() > 0
    # Zero-initialized output projections intentionally block their upstream
    # gradient for the first update, while the output projections can open.
    assert not gate.down_proj.weight.grad.any()


@pytest.mark.parametrize("layers_per_block", [1, 2])
def test_only_the_two_middle_blocks_repeat_and_weights_are_shared(layers_per_block):
    model = _model(num_layers=layers_per_block, loop_steps=3).eval()
    calls = []
    hooks = [
        block.register_forward_hook(lambda block, args, out: calls.append(id(block)))
        for block in model.blocks
    ]
    try:
        model(torch.randn(2, 7, 5), torch.zeros(2, 7, dtype=torch.bool))
    finally:
        for hook in hooks:
            hook.remove()
    expected = [id(model.prelude)]
    expected += [id(block) for block in model.core_blocks] * 3
    expected += [id(model.coda)]
    assert calls == expected
    assert model.stored_layers == 4 * layers_per_block
    assert model.effective_layers == 8 * layers_per_block
    assert model.last_layer_applications == model.effective_layers

    one_pass = _model(num_layers=layers_per_block, loop_steps=1)
    assert one_pass.state_dict().keys() == model.state_dict().keys()
    one_pass.load_state_dict(model.state_dict(), strict=True)
    assert sum(p.numel() for p in one_pass.parameters()) == sum(
        p.numel() for p in model.parameters()
    )


def test_closed_message_gates_make_extra_passes_exactly_redundant():
    model = _model(loop_steps=3).eval()
    one_pass = _model(loop_steps=1).eval()
    one_pass.load_state_dict(model.state_dict(), strict=True)
    values = torch.randn(2, 11, 5)
    padding = torch.zeros(2, 11, dtype=torch.bool)
    padding[0, :2] = True
    torch.testing.assert_close(model(values, padding), one_pass(values, padding), rtol=0, atol=0)
    torch.testing.assert_close(
        model.forward_features(values, padding),
        one_pass.forward_features(values, padding),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("branch", ["q", "k", "v", "ffn"])
def test_each_message_branch_can_change_later_pass_predictions(branch):
    model = _model(loop_steps=3).eval()
    _open_messages(model, branch)
    one_pass = _model(loop_steps=1).eval()
    one_pass.load_state_dict(model.state_dict(), strict=True)
    values = torch.randn(3, 9, 5)
    padding = torch.zeros(3, 9, dtype=torch.bool)
    assert not torch.allclose(model(values, padding), one_pass(values, padding), atol=1e-7, rtol=1e-6)


def test_every_pass_restarts_from_prelude_and_reads_only_previous_pass_messages():
    model = _model(loop_steps=3).eval()
    _open_messages(model)
    starts, outputs = {1: [], 2: []}, {1: [], 2: []}
    hooks = []
    for index in (1, 2):
        def before(block, args, kwargs, index=index):
            prior = args[2] if len(args) > 2 else kwargs.get("previous_blocks")
            starts[index].append((args[0], prior))

        def after(block, args, output, index=index):
            outputs[index].append(output[0])

        hooks.append(model.blocks[index].register_forward_pre_hook(before, with_kwargs=True))
        hooks.append(model.blocks[index].register_forward_hook(after))
    try:
        model(torch.randn(2, 6, 5), torch.zeros(2, 6, dtype=torch.bool))
    finally:
        for hook in hooks:
            hook.remove()
    for step in range(3):
        bank_a, message_a = starts[1][step]
        bank_b, message_b = starts[2][step]
        assert len(bank_a) == 2 and len(bank_b) == 3
        assert all(bank_a[i] is starts[1][0][0][i] for i in range(2))
        assert all(bank_b[i] is bank_a[i] for i in range(2))
        assert bank_b[2] is outputs[1][step]
        if step == 0:
            assert message_a is None and message_b is None
        else:
            assert len(message_a) == len(message_b) == 2
            for i, block_index in enumerate((1, 2)):
                assert message_a[i] is outputs[block_index][step - 1]
                assert message_b[i] is outputs[block_index][step - 1]


def test_first_attention_read_has_no_empty_current_block_source():
    model = _model(loop_steps=3).eval()
    seen = {index: [] for index in range(4)}
    hooks = []
    for index, block in enumerate(model.blocks):
        def record(reader, args, index=index):
            seen[index].append(len(args[0]))

        hooks.append(block.layers[0].attention_input.register_forward_pre_hook(record))
    # The block readers alone distinguish the first block's single embedding
    # source from an erroneous embedding-plus-zero initialization.
    try:
        model(torch.randn(2, 7, 5), torch.zeros(2, 7, dtype=torch.bool))
    finally:
        for hook in hooks:
            hook.remove()
    assert seen == {0: [1], 1: [2, 2, 2], 2: [3, 3, 3], 3: [4]}


@pytest.mark.parametrize("open_messages", [False, True])
def test_earlier_pass_receives_prediction_gradient_through_messages_only(open_messages):
    model = _model(loop_steps=3)
    if open_messages:
        _open_messages(model)
    captured = []

    def capture(block, args, output):
        output[0].retain_grad()
        captured.append(output[0])

    hook = model.core_blocks[1].register_forward_hook(capture)
    try:
        prediction = model(torch.randn(3, 8, 5), torch.zeros(3, 8, dtype=torch.bool))
        # Deliberately exclude the MoE regularizer: it depends on every pass
        # independently and would hide a detached cross-pass message.
        prediction.square().mean().backward()
    finally:
        hook.remove()
    assert len(captured) == 3
    assert captured[-1].grad.abs().sum() > 0
    early_gradient = captured[0].grad
    if open_messages:
        assert early_gradient is not None and early_gradient.abs().sum() > 0
    else:
        assert early_gradient is None or not early_gradient.any()


def test_padding_missing_windows_and_singletons_are_finite_and_invariant():
    model = _model().eval()
    _open_messages(model)
    values = torch.randn(1, 11, 5)
    padding = torch.zeros(1, 11, dtype=torch.bool)
    padding[:, [0, 1, 5]] = True
    changed = values.clone()
    changed[padding] = torch.nan
    prediction = model(values, padding)
    assert prediction.shape == (1,) and torch.isfinite(prediction).all()
    torch.testing.assert_close(model(changed, padding), prediction, rtol=0, atol=0)
    hidden = model.forward_features(changed, padding)
    assert not hidden[padding].any()
    all_padding = torch.ones_like(padding)
    assert torch.isfinite(model(changed, all_padding)).all()
    assert not model.forward_features(changed, all_padding).any()
    singleton = model(torch.tensor([[[float("nan")] * 5]]), torch.zeros(1, 1, dtype=torch.bool))
    assert singleton.shape == (1,) and torch.isfinite(singleton).all()


def test_open_loop_messages_cannot_carry_future_features_to_past_tokens():
    model = _model().eval()
    _open_messages(model)
    values = torch.randn(2, 13, 5)
    padding = torch.zeros(2, 13, dtype=torch.bool)
    padding[0, :2] = True
    changed = values.clone()
    changed[:, 7:] = 20 * torch.randn_like(changed[:, 7:])
    original = model.forward_features(values, padding)
    perturbed = model.forward_features(changed, padding)
    torch.testing.assert_close(perturbed[:, :7], original[:, :7], rtol=1e-6, atol=1e-6)
    assert not torch.allclose(perturbed[:, -1], original[:, -1])


def test_finite_backward_learns_to_open_messages_and_checkpoint_replays():
    model = _model()
    values = torch.randn(8, 9, 5)
    padding = torch.zeros(8, 9, dtype=torch.bool)
    target = 0.4 * values[:, -1, 0] - 0.2 * values[:, -2, 1]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0)
    initial = ((model(values, padding) - target) ** 2).mean().item()
    for _ in range(16):
        optimizer.zero_grad()
        prediction = model(values, padding)
        loss = (prediction - target).square().mean() + 0.001 * model.aux_loss
        assert torch.isfinite(loss)
        loss.backward()
        assert all(
            parameter.grad is None or torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        )
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    final = ((model(values, padding) - target) ** 2).mean().item()
    assert final < initial * 0.8
    assert any(
        gate.message_gate_proj.weight.abs().sum() > 0
        for block in model.core_blocks
        for layer in block.layers
        for gate in layer.message_gates.values()
    )
    restored = _model().eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(restored(values, padding), model.eval()(values, padding), rtol=0, atol=0)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"d_feat": 0}, "d_feat"),
        ({"d_model": True}, "d_model"),
        ({"d_model": 17}, "divisible"),
        ({"nhead": False}, "nhead"),
        ({"num_layers": 0}, "num_layers"),
        ({"loop_steps": 0}, "loop_steps"),
        ({"loop_steps": 1.5}, "loop_steps"),
        ({"loop_steps": True}, "loop_steps"),
        ({"num_experts": True}, "num_experts"),
        ({"num_experts": 0}, "num_experts"),
        ({"top_k": 0}, "top_k"),
        ({"top_k": True}, "top_k"),
        ({"num_experts": 2, "top_k": 3}, "top_k"),
        ({"gate_rank": 0}, "gate_rank"),
        ({"gate_rank": False}, "gate_rank"),
        ({"dropout": float("nan")}, "dropout"),
        ({"dropout": 1.0}, "dropout"),
    ],
)
def test_invalid_configuration_is_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _model(**kwargs)


@pytest.mark.parametrize(
    "features,padding,message",
    [
        (torch.zeros(1, 0, 5), torch.zeros(1, 0, dtype=torch.bool), "nonempty"),
        (torch.zeros(0, 3, 5), torch.zeros(0, 3, dtype=torch.bool), "nonempty"),
        (torch.zeros(1, 3, 4), torch.zeros(1, 3, dtype=torch.bool), "5"),
        (torch.zeros(1, 3, 5), torch.zeros(1, 3), "padding"),
        (torch.zeros(1, 3, 5), torch.zeros(1, 2, dtype=torch.bool), "padding"),
        (torch.zeros(1, 3, 5, dtype=torch.int64), torch.zeros(1, 3, dtype=torch.bool), "float"),
    ],
)
def test_invalid_inputs_are_rejected(features, padding, message):
    with pytest.raises(ValueError, match=message):
        _model()(features, padding)
