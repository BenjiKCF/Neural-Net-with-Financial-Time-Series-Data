"""Training adapter checks on real Qlib samplers, without downloading markets."""

import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest
import torch
from qlib.data.dataset import TSDataSampler
from qlib.data.dataset.handler import DataHandlerLP

from financial_ts.hpo_training import (
    DateBatches,
    TrainedCandidate,
    _network,
    build_optimizers,
    learning_rate_factor,
    prediction_metrics,
    resolve_config,
    train_candidate,
    training_loss,
)


class AuditDataset:
    def __init__(self):
        dates = pd.bdate_range("2024-01-01", periods=12)
        index = pd.MultiIndex.from_product(
            [dates, ["AAA", "BBB", "CCC", "DDD"]], names=["datetime", "instrument"]
        )
        rng = np.random.default_rng(839)
        features = rng.normal(size=(len(index), 3))
        target = 0.003 * features[:, 0] - 0.001 * features[:, 1]
        self.frame = pd.DataFrame(
            np.column_stack([features, target]),
            index=index,
            columns=pd.MultiIndex.from_tuples(
                [("feature", "x"), ("feature", "y"), ("feature", "z"), ("label", "return")]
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
        if data_key == DataHandlerLP.DK_I and col_set != "feature":
            raise AssertionError("Inference tried to open labels")
        start, end = self.segments[segment]
        frame = self.frame
        if data_key == DataHandlerLP.DK_L:
            frame = frame.loc[frame[("label", "return")].notna()]
        return TSDataSampler(
            frame[col_set].copy(),
            start=start,
            end=end,
            step_len=4,
            fillna_type="none",
            dtype=dtype,
        )


def config(**overrides):
    return {
        "d_feat": 3,
        "d_model": 8,
        "nhead": 2,
        "num_layers": 1,
        "dropout": 0.0,
        "batch_size": 7,
        "sequence_length": 4,
        "lr": 0.004,
        **overrides,
    }


def fit(data=None, **overrides):
    return train_candidate(
        data or AuditDataset(), config(**overrides), seed=7, max_epochs=2, threads=1
    )


def test_fit_never_opens_test_and_target_scaling_is_train_only():
    data = AuditDataset()
    start, end = data.segments["train"]
    labels = data.frame.loc[(slice(start, end), slice(None)), ("label", "return")]
    valid_start, valid_end = data.segments["valid"]
    data.frame.loc[(slice(valid_start, valid_end), slice(None)), ("label", "return")] += 10
    candidate = fit(data)
    assert {call[0] for call in data.calls} == {"train", "valid"}
    assert candidate.target_mean == pytest.approx(labels.mean())
    assert candidate.target_std == pytest.approx(labels.std(ddof=0))
    assert candidate.optimizer_steps == 2 * 4
    assert len(candidate.history) == 2
    assert candidate.best_valid_metrics["rank_ic"] == max(
        row["rank_ic"] for row in candidate.history
    )


def test_best_checkpoint_prediction_matches_recorded_validation_metric():
    data = AuditDataset()
    candidate = fit(data)
    prediction = candidate.predict(data, "valid")
    target = data.frame[("label", "return")].reindex(prediction.index).to_numpy()
    assert prediction_metrics(prediction, target) == candidate.best_valid_metrics


def test_numeric_checkpoint_roundtrip_feature_only_inference_and_checksum(tmp_path):
    data = AuditDataset()
    candidate = fit(data)
    data.allow_test_features = True
    expected = candidate.predict(data)
    metadata = candidate.save(tmp_path / "bundle")
    assert (
        metadata["weights_sha256"]
        == hashlib.sha256((tmp_path / "bundle/weights.npz").read_bytes()).hexdigest()
    )
    data.frame = data.frame.drop(columns="label", level=0)
    data.calls.clear()
    restored = TrainedCandidate.load(tmp_path / "bundle", threads=1)
    pd.testing.assert_series_equal(restored.predict(data), expected)
    assert data.calls == [("test", "feature", DataHandlerLP.DK_I)]
    with pytest.raises(FileExistsError):
        candidate.save(tmp_path / "bundle")
    with (tmp_path / "bundle/weights.npz").open("ab") as stream:
        stream.write(b"damaged")
    with pytest.raises(ValueError, match="SHA256"):
        TrainedCandidate.load(tmp_path / "bundle")


def test_checkpoint_rejects_object_arrays_even_with_updated_checksum(tmp_path):
    candidate = fit()
    candidate.save(tmp_path)
    np.savez(tmp_path / "weights.npz", evil=np.array([{}], dtype=object))
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    metadata["weights_sha256"] = hashlib.sha256((tmp_path / "weights.npz").read_bytes()).hexdigest()
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="state names"):
        TrainedCandidate.load(tmp_path)


def test_seeded_training_reproducible_and_inference_original_units():
    data = AuditDataset()
    first, second = fit(data), fit(data)
    pd.testing.assert_series_equal(first.predict(data, "valid"), second.predict(data, "valid"))
    assert first.best_epoch == second.best_epoch
    assert first.best_valid_metrics == second.best_valid_metrics
    assert first.best_valid_metrics["rmse"] < 0.1


def test_date_batches_keep_complete_dates_despite_instrument_major_order():
    dates = pd.bdate_range("2024-01-01", periods=3)
    index = pd.MultiIndex.from_product(
        [["A", "B", "C"], dates], names=["instrument", "datetime"]
    ).reorder_levels(["datetime", "instrument"])
    batches = list(DateBatches(index, seed=9))
    assert sorted(item for batch in batches for item in batch) == list(range(len(index)))
    for batch in batches:
        assert len(batch) == 3
        assert len(index.take(batch).get_level_values("datetime").unique()) == 1


def test_ic_training_has_one_step_per_date_and_retains_missing_label_history():
    data = AuditDataset()
    data.frame.loc[(pd.Timestamp("2024-01-02"), "AAA"), ("label", "return")] = np.nan
    candidate = fit(data, loss="ic", ic_weight=0.2)
    assert candidate.optimizer_steps == 2 * 6
    assert np.isfinite(candidate.predict(data, "valid")).all()


def test_ic_loss_has_finite_gradients_for_constant_predictions_and_targets():
    recipe = resolve_config(config(loss="ic"))
    for targets in (torch.tensor([-1.0, 0.0, 1.0]), torch.ones(3)):
        predictions = torch.zeros(3, requires_grad=True)
        loss, mse = training_loss(predictions, targets, recipe)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(predictions.grad).all()
        if torch.equal(targets, torch.ones(3)):
            assert loss.item() == mse.item()


@pytest.mark.parametrize("optimizer", ["adamw", "radam", "sgd", "muon"])
def test_optimizers_partition_each_parameter_once_and_train(optimizer):
    if optimizer == "muon" and not hasattr(torch.optim, "Muon"):
        pytest.skip("Optional native Muon unavailable")
    recipe = resolve_config(config(optimizer=optimizer))
    network = _network(recipe)
    optimizers, receipt = build_optimizers(network, recipe)
    names = [name for group in receipt for name in group["parameter_names"]]
    assert len(names) == len(set(names)) == len(list(network.parameters()))
    assert sum(group["parameter_count"] for group in receipt) == sum(
        parameter.numel() for parameter in network.parameters()
    )
    for group in receipt:
        if any(name.endswith("bias") or "norm" in name for name in group["parameter_names"]):
            assert group["weight_decay"] == 0
        if group["optimizer"] == "muon":
            assert all(
                not any(token in name for token in ("head", "projection", "norm"))
                for name in group["parameter_names"]
            )
    assert len(optimizers) == (2 if optimizer == "muon" else 1)
    trained = fit(optimizer=optimizer)
    assert np.isfinite(trained.best_valid_metrics["rmse"])


def test_incumbent_all_parameter_decay_and_optional_muon_failure(monkeypatch):
    recipe = resolve_config(config(decay_mode="all", weight_decay=0.01))
    network = _network(recipe)
    _, receipt = build_optimizers(network, recipe)
    assert len(receipt) == 1 and receipt[0]["weight_decay"] == 0.01
    monkeypatch.delattr(torch.optim, "Muon", raising=False)
    with pytest.raises(ValueError, match="no torch.optim.Muon"):
        build_optimizers(network, recipe | {"optimizer": "muon"})


def test_regime_forecasting_experts_remain_with_adamw_not_muon():
    if not hasattr(torch.optim, "Muon"):
        pytest.skip("Optional native Muon unavailable")
    recipe = resolve_config(config(architecture="regime_linear_moe", optimizer="muon"))
    _, receipt = build_optimizers(_network(recipe), recipe)
    owner = {name: group["optimizer"] for group in receipt for name in group["parameter_names"]}
    assert owner["experts.weight"] == owner["experts.bias"] == "adamw"
    assert owner["gate.0.weight"] == "muon"


def test_cosine_warmup_uses_declared_step_budget_and_updates_learning_rate():
    recipe = resolve_config(config(schedule="cosine", warmup_fraction=0.2, min_lr_ratio=0.1))
    factors = [learning_rate_factor(step, 10, recipe) for step in range(1, 11)]
    assert factors[:3] == [0.5, 1.0, 1.0]
    assert factors[-1] == pytest.approx(0.1)
    assert all(left >= right for left, right in zip(factors[2:], factors[3:]))
    candidate = fit(schedule="cosine", warmup_fraction=0.25, min_lr_ratio=0.1)
    assert candidate.history[-1]["learning_rates"][0] == pytest.approx(0.004 * 0.1)


def test_callback_propagates_pruning_before_another_epoch():
    calls = []

    class StopTrial(Exception):
        pass

    def callback(epoch, metrics):
        calls.append((epoch, metrics))
        raise StopTrial

    with pytest.raises(StopTrial):
        train_candidate(
            AuditDataset(), config(), seed=7, max_epochs=5, threads=1, epoch_callback=callback
        )
    assert len(calls) == 1 and calls[0][0] == 1
    assert calls[0][1]["best_rank_ic"] == calls[0][1]["rank_ic"]


@pytest.mark.parametrize(
    "invalid",
    [{"lr": float("nan")}, {"loss": "rank_unknown"}, {"d_model": 7}, {"unused_parameter": 1}],
)
def test_invalid_recipe_fails_before_fitting(invalid):
    with pytest.raises(ValueError):
        fit(**invalid)


def test_nonfinite_validation_targets_rejected():
    data = AuditDataset()
    first, _ = data.segments["valid"]
    data.frame.loc[(first, "AAA"), ("label", "return")] = np.inf
    with pytest.raises(ValueError, match="non-finite labels"):
        fit(data)


def test_training_and_inference_reject_wrong_sequence_length():
    with pytest.raises(ValueError, match="window length"):
        fit(sequence_length=8)
    candidate = fit()
    candidate.config["sequence_length"] = 8
    with pytest.raises(ValueError, match="window length"):
        candidate.predict(AuditDataset(), "valid")


def test_deterministic_cublas_environment_set_before_device_resolution(monkeypatch, tmp_path):
    from financial_ts import hpo_training

    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    original = hpo_training._adapter

    def adapter(*args, **kwargs):
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        return original(*args, **kwargs)

    monkeypatch.setattr(hpo_training, "_adapter", adapter)
    candidate = fit()
    assert candidate.save(tmp_path)["cublas_workspace_config"] == ":4096:8"
