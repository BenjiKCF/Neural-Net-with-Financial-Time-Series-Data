"""Part 4 leakage, ranking, optimizer isolation and numerical checkpoint tests."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import torch
from qlib.data.dataset import TSDataSampler
from qlib.data.dataset.handler import DataHandlerLP

from financial_ts.architectures.part4 import build_part4_network
from financial_ts.part4_training import (
    Part4TrainedCandidate,
    _AuditedDateBatches,
    build_part4_optimizers,
    horizon_columns,
    part4_prediction_metrics,
    part4_training_loss,
    resolve_part4_config,
    supervised_part4_data,
    train_part4_candidate,
)


class MultiHorizonDataset:
    part4_label_horizons = (1, 5, 10)

    def __init__(self):
        dates = pd.bdate_range("2024-01-01", periods=12)
        index = pd.MultiIndex.from_product(
            [dates, ["AAA", "BBB", "CCC", "DDD"]], names=["datetime", "instrument"]
        )
        rng = np.random.default_rng(834)
        features = rng.normal(size=(len(index), 3))
        one = 0.003 * features[:, 0] - 0.001 * features[:, 1]
        five = 0.01 + 2 * one + 0.002 * features[:, 2]
        ten = -0.02 + 4 * one - 0.004 * features[:, 2]
        self.frame = pd.DataFrame(
            np.column_stack([features, one, five, ten]),
            index=index,
            columns=pd.MultiIndex.from_tuples(
                [("feature", x) for x in ["x", "y", "z"]]
                + [("label", x) for x in horizon_columns(self.part4_label_horizons)]
            ),
        )
        self.segments = {
            "train": (dates[0], dates[5]),
            "valid": (dates[6], dates[8]),
            "test": (dates[9], dates[11]),
        }
        self.calls = []
        self.allow_test_features = False

    def prepare(self, segment, col_set, data_key, dtype=None):
        self.calls.append((segment, col_set, data_key))
        if segment == "test" and not (self.allow_test_features and col_set == "feature"):
            raise AssertionError("Test data opened before explicit evaluation")
        assert data_key == DataHandlerLP.DK_I
        start, end = self.segments[segment]
        return TSDataSampler(
            self.frame[col_set].copy(),
            start=start,
            end=end,
            step_len=4,
            fillna_type="none",
            dtype=dtype,
        )


def recipe(**overrides):
    return {
        "d_feat": 3,
        "d_model": 8,
        "nhead": 2,
        "num_layers": 1,
        "dropout": 0.0,
        "batch_size": 7,
        "sequence_length": 4,
        "lr": 0.004,
        "muon_lr": 0.006,
        "weight_decay": 0.0,
        **overrides,
    }


def fit(data=None, horizons=(1, 5, 10), **overrides):
    return train_part4_candidate(
        data or MultiHorizonDataset(),
        recipe(**overrides),
        horizons=horizons,
        seed=7,
        max_epochs=2,
        threads=1,
    )


def test_fit_uses_only_train_valid_and_train_only_per_head_normalization():
    data = MultiHorizonDataset()
    start, end = data.segments["train"]
    training = data.frame.loc[(slice(start, end), slice(None)), "label"].to_numpy()
    start, end = data.segments["valid"]
    for name in horizon_columns((1, 5, 10)):
        data.frame.loc[(slice(start, end), slice(None)), ("label", name)] += 100
    candidate = fit(data)
    assert {call[0] for call in data.calls} == {"train", "valid"}
    np.testing.assert_allclose(candidate.target_mean, training.mean(axis=0))
    np.testing.assert_allclose(candidate.target_std, training.std(axis=0))
    assert candidate.optimizer_steps == 2 * 6
    assert candidate.training_target_counts == [24, 24, 24]
    assert candidate.best_valid_metrics["rank_ic"] == max(
        row["rank_ic"] for row in candidate.history
    )
    assert len(candidate.history) == 2


def test_missing_auxiliary_label_does_not_remove_one_day_sample_or_history():
    data = MultiHorizonDataset()
    first = (pd.Timestamp("2024-01-02"), "AAA")
    data.frame.loc[first, ("label", "return_10d")] = np.nan
    cfg = resolve_part4_config(recipe())
    features, targets = supervised_part4_data(data, "train", cfg, (1, 5, 10))
    assert len(features) == 24
    assert np.isnan(targets[features.get_index().get_loc(first), 2])
    np.testing.assert_array_equal(
        features[features.get_index().get_loc(first)][-1],
        data.frame.loc[first, "feature"].to_numpy(dtype=np.float32),
    )
    candidate = fit(data)
    assert candidate.training_target_counts == [24, 24, 23]
    assert np.isfinite(candidate.predict(data, "valid")).all().all()


def test_missing_primary_labels_use_common_endpoints_across_single_multi_horizon():
    data = MultiHorizonDataset()
    anchor = (pd.Timestamp("2024-01-02"), "AAA")
    data.frame.loc[anchor, ("label", "return_1d")] = np.nan
    cfg = resolve_part4_config(recipe())
    one, _ = supervised_part4_data(data, "train", cfg, (1,))
    multi, _ = supervised_part4_data(data, "train", cfg, (1, 5, 10))
    pd.testing.assert_index_equal(one.get_index(), multi.get_index())
    assert len(one) == 23
    assert anchor not in one.get_index()
    later = (pd.Timestamp("2024-01-03"), "AAA")
    np.testing.assert_array_equal(
        one[one.get_index().get_loc(later)][-2],
        data.frame.loc[anchor, "feature"].to_numpy(dtype=np.float32),
    )


def test_validation_metrics_match_restored_best_state():
    data = MultiHorizonDataset()
    candidate = fit(data)
    features, targets = supervised_part4_data(data, "valid", candidate.config, candidate.horizons)
    predictions = candidate.predict(data, "valid").reindex(features.get_index())
    assert part4_prediction_metrics(predictions, targets) == candidate.best_valid_metrics


def test_numeric_checkpoint_roundtrip_and_label_free_inference(tmp_path):
    data = MultiHorizonDataset()
    candidate = fit(data)
    data.allow_test_features = True
    expected = candidate.predict(data)
    bundle = tmp_path / "checkpoint"
    metadata = candidate.save(bundle)
    assert metadata["format"] == "financial_ts.part4_training.npz"
    assert metadata["horizons"] == [1, 5, 10]
    assert metadata["target_mean"] == candidate.target_mean.tolist()
    assert (
        metadata["weights_sha256"]
        == hashlib.sha256((bundle / "weights.npz").read_bytes()).hexdigest()
    )
    data.frame = data.frame.drop(columns="label", level=0)
    data.calls.clear()
    restored = Part4TrainedCandidate.load(bundle, threads=1)
    pd.testing.assert_frame_equal(restored.predict(data), expected)
    assert data.calls == [("test", "feature", DataHandlerLP.DK_I)]
    with pytest.raises(FileExistsError):
        candidate.save(bundle)
    with (bundle / "weights.npz").open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(ValueError, match="SHA256"):
        Part4TrainedCandidate.load(bundle)


def test_checkpoint_rejects_invalid_normalizer_and_state_names(tmp_path):
    candidate = fit(horizons=(1,))
    candidate.save(tmp_path)
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    metadata["target_std"] = [-1]
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="normalization"):
        Part4TrainedCandidate.load(tmp_path)
    metadata["target_std"] = [1]
    np.savez(tmp_path / "weights.npz", evil=np.array([{}], dtype=object))
    metadata["weights_sha256"] = hashlib.sha256((tmp_path / "weights.npz").read_bytes()).hexdigest()
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="state names"):
        Part4TrainedCandidate.load(tmp_path)


def test_ranking_direction_translation_and_monotonic_target_invariance():
    cfg = resolve_part4_config(recipe(loss="huber_rank", ranking_weight=0.3))
    target = torch.tensor([[-1.0], [0.0], [1.0]])
    correct = target.clone().requires_grad_()
    reversed_prediction = -target
    good, _ = part4_training_loss(correct, target, cfg)
    bad, _ = part4_training_loss(reversed_prediction, target, cfg)
    assert good < bad
    good.backward()
    assert torch.isfinite(correct.grad).all()

    def ranking_component(pred, labels):
        total = part4_training_loss(pred, labels, cfg)[0]
        huber = part4_training_loss(pred, labels, cfg | {"ranking_weight": 0.0})[0]
        return (total - huber).item()

    reference = ranking_component(correct.detach(), target)
    assert ranking_component(correct.detach() + 3, target) == pytest.approx(reference, abs=1e-6)
    assert ranking_component(correct.detach(), target * 9 + 2) == pytest.approx(reference, abs=1e-6)
    with pytest.raises(ValueError, match="mixed-date"):
        part4_training_loss(
            correct.detach(), target, cfg, dates=["2024-01-01", "2024-01-02", "2024-01-02"]
        )


@pytest.mark.parametrize(
    "targets",
    [
        [[1.0, float("nan")]],
        [[1.0, float("nan")], [1.0, 2.0], [1.0, 2.0]],
        [[-1.0, 0.0], [0.0, float("nan")], [1.0, 1.0]],
    ],
)
def test_rank_loss_singletons_ties_missing_heads_have_finite_gradients(targets):
    target = torch.tensor(targets)
    prediction = torch.zeros_like(target, requires_grad=True)
    config = resolve_part4_config(recipe(loss="huber_rank"))
    loss, counts = part4_training_loss(prediction, target, config)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(prediction.grad).all()
    assert counts == torch.isfinite(target).sum(dim=0).tolist()
    assert torch.equal(
        prediction.grad[~torch.isfinite(target)],
        torch.zeros_like(prediction.grad[~torch.isfinite(target)]),
    )


def test_metrics_count_constant_prediction_as_zero_and_missing_horizons():
    dates = pd.bdate_range("2024-01-01", periods=3)
    index = pd.MultiIndex.from_product([dates, ["A", "B", "C"]], names=["datetime", "instrument"])
    labels = np.tile(np.array([-1.0, 0.0, 1.0]), 3)
    targets = np.column_stack([labels, labels * 2, labels * 4])
    predictions = targets.copy()
    predictions[:3, 0] = 0
    targets[3:6, 1] = 2
    targets[6:9, 2] = np.nan
    result = part4_prediction_metrics(
        pd.DataFrame(predictions, index=index, columns=horizon_columns((1, 5, 10))), targets
    )
    assert result["rank_ic"] == pytest.approx(2 / 3)
    assert result["rank_ic_days"] == 3
    assert result["constant_prediction_days"] == 1
    assert result["per_horizon"]["return_5d"]["constant_target_days"] == 1
    assert result["per_horizon"]["return_10d"]["missing_target_count"] == 3
    assert result["per_horizon"]["return_10d"]["empty_days"] == 1


def test_complete_date_batches_and_reproducible_order_hash():
    dates = pd.bdate_range("2024-01-01", periods=3)
    index = pd.MultiIndex.from_product(
        [["A", "B", "C"], dates], names=["instrument", "datetime"]
    ).reorder_levels([1, 0])
    first, second = _AuditedDateBatches(index, 7), _AuditedDateBatches(index, 7)
    first_batches, second_batches = list(first), list(second)
    assert first_batches == second_batches
    assert first.digest.hexdigest() == second.digest.hexdigest()
    assert sorted(i for batch in first_batches for i in batch) == list(range(len(index)))
    for batch in first_batches:
        assert len(batch) == 3
        assert len(index.take(batch).get_level_values("datetime").unique()) == 1


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="Native Muon is optional")
def test_matched_optimizer_partition_rates_initialization_and_batches():
    common = recipe(architecture="multiscale_residual_mixer", weight_decay=0.01)
    muon_cfg = resolve_part4_config(common | {"optimizer": "muon"})
    matched_cfg = resolve_part4_config(common | {"optimizer": "adamw_matched"})
    model = build_part4_network(muon_cfg, (1,))
    _, muon_receipt = build_part4_optimizers(model, muon_cfg)
    _, matched_receipt = build_part4_optimizers(model, matched_cfg)
    assert [{k: v for k, v in row.items() if k != "optimizer"} for row in muon_receipt] == [
        {k: v for k, v in row.items() if k != "optimizer"} for row in matched_receipt
    ]
    names = [name for group in matched_receipt for name in group["parameter_names"]]
    assert len(names) == len(set(names)) == len(list(model.parameters()))
    owners = {name: row["optimizer"] for row in muon_receipt for name in row["parameter_names"]}
    assert all(owner == "adamw" for name, owner in owners.items() if "head" in name)
    first = fit(horizons=(1,), optimizer="muon")
    second = fit(horizons=(1,), optimizer="adamw_matched")
    assert first.initial_state_sha256 == second.initial_state_sha256
    assert first.batch_order_sha256 == second.batch_order_sha256
    assert first.training_endpoints_labels_sha256 == second.training_endpoints_labels_sha256
    assert first.optimizer_steps == second.optimizer_steps
    assert first.parameter_count == second.parameter_count


def test_training_reproducibility_and_callback_propagation():
    first, second = fit(horizons=(1,)), fit(horizons=(1,))
    pd.testing.assert_frame_equal(
        first.predict(MultiHorizonDataset(), "valid"),
        second.predict(MultiHorizonDataset(), "valid"),
    )
    assert first.initial_state_sha256 == second.initial_state_sha256
    assert first.batch_order_sha256 == second.batch_order_sha256
    calls = []

    class Stop(Exception):
        pass

    def callback(epoch, metrics):
        calls.append((epoch, metrics))
        raise Stop

    with pytest.raises(Stop):
        train_part4_candidate(
            MultiHorizonDataset(),
            recipe(),
            horizons=(1,),
            seed=7,
            max_epochs=4,
            threads=1,
            epoch_callback=callback,
        )
    assert len(calls) == 1 and calls[0][0] == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"ranking_weight": -1},
        {"ranking_temperature": 0},
        {"batching": "random"},
        {"d_model": 7},
        {"architecture_kwargs": {"loop_steps": 2}},
        {"lr": float("nan")},
        {"horizon_weights": [1, 0]},
        {"unused": True},
    ],
)
def test_invalid_recipes_rejected(changes):
    with pytest.raises(ValueError):
        resolve_part4_config(recipe(**changes))


def test_horizon_schema_empty_training_head_and_weight_mismatch_rejected():
    data = MultiHorizonDataset()
    data.frame[("label", "return_10d")] = np.nan
    with pytest.raises(ValueError, match="Each horizon"):
        fit(data)
    with pytest.raises(ValueError, match="horizon_weights"):
        fit(horizon_weights=[1, 2])
    with pytest.raises(ValueError, match="horizons"):
        fit(horizons=(5, 10))
    data.part4_label_horizons = (1, 5)
    with pytest.raises(ValueError, match="sampler shape"):
        fit(data, horizons=(1,))
