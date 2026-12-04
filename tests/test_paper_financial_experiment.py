"""Independent data, scoring, checkpoint, and release contracts for F1."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import pearsonr, spearmanr

from financial_ts import paper_financial_experiment as experiment
from financial_ts.architectures.paper_financial import (
    PAPER_FINANCIAL_ARMS,
    build_paper_financial_model,
)


def study_config():
    return {
        "schema_version": 1, "study_id": "F1-paper-periods",
        "seeds": [0, 1, 2, 3, 4], "models": list(PAPER_FINANCIAL_ARMS),
        "model_parameters": {"width": 16, "num_layers": 1, "dropout": 0., "state_dim": 8},
        "label_definition": "master_public_t1_t5", "purge_policy": "contained",
        "test_release": "after_all_registered_validation_fits",
        "training": {
            "epochs": 5, "optimizer": "AdamW", "loss": "MSE",
            "learning_rate": .001, "weight_decay": .0001, "gradient_clip_value": 3.,
            "checkpoint_metric": "validation_rank_ic", "batch_unit": "complete_trading_date",
        },
    }


def test_training_label_trim_zero_keeps_every_finite_label_and_uses_sample_sd():
    values = np.array([np.nan, 3., -2., 7., 0., np.inf], dtype=np.float32)
    indices, normalized = experiment.training_labels(values)
    np.testing.assert_array_equal(indices, [2, 4, 1, 3])
    expected = values[indices]
    expected = (expected - expected.mean()) / expected.std(ddof=1)
    np.testing.assert_allclose(normalized.numpy(), expected, atol=1e-7)
    assert normalized.std(correction=1).item() == pytest.approx(1)


def test_training_label_trim_uses_finite_count_and_rejects_degenerate_objectives():
    values = np.r_[np.arange(100, dtype=np.float32), np.nan, np.inf]
    indices, normalized = experiment.training_labels(values)
    np.testing.assert_array_equal(indices, np.arange(2, 98))
    assert len(normalized) == 96
    for bad in ([np.nan, 1.], [2., 2., 2.]):
        with pytest.raises(ValueError):
            experiment.training_labels(bad)


def test_daily_scores_match_independent_correlations_with_ties_and_missing_labels():
    prediction = np.array([1., 3., 2., 2., 4., 6., 2., 1., 5., 4.])
    labels = np.array([1., 3., 2., np.nan, 2., 6., 3., 1., 5., 5.])
    offsets = np.array([0, 6, 10])
    expected_ic, expected_rank = [], []
    for first, last in zip(offsets[:-1], offsets[1:], strict=True):
        keep = np.isfinite(labels[first:last])
        x, y = prediction[first:last][keep], labels[first:last][keep]
        expected_ic.append(pearsonr(x, y).statistic)
        expected_rank.append(spearmanr(x, y).statistic)
    metrics, ic, rank_ic, counts = experiment.daily_metrics(prediction, labels, offsets)
    np.testing.assert_allclose(ic, expected_ic, atol=1e-14)
    np.testing.assert_allclose(rank_ic, expected_rank, atol=1e-14)
    np.testing.assert_array_equal(counts, [5, 4])
    assert metrics["inference_rows"] == 10 and metrics["scored_rows"] == 9
    assert metrics["ic"] == pytest.approx(np.mean(expected_ic))
    assert metrics["rank_ic_ir"] == pytest.approx(np.mean(expected_rank) / np.std(expected_rank))
    assert metrics["daily_standard_deviation_ddof"] == 0
    pooled = np.isfinite(labels)
    assert abs(metrics["ic"] - pearsonr(prediction[pooled], labels[pooled]).statistic) > 1e-4


def test_constant_daily_score_is_undefined_and_bad_unscored_prediction_is_rejected():
    prediction = np.array([1., 1., 1., 0., 1., 2., 3.])
    labels = np.array([1., 2., 3., 3., 2., 1., 0.])
    metrics, ic, rank_ic, _ = experiment.daily_metrics(prediction, labels, [0, 3, 7])
    assert np.isnan(ic[0]) and np.isnan(rank_ic[0])
    assert metrics["ic_dates"] == metrics["rank_ic_dates"] == 1
    assert metrics["ic_ir"] is None and metrics["rank_ic_ir"] is None
    prediction[0], labels[0] = np.nan, np.nan
    with pytest.raises(ValueError, match="full-universe"):
        experiment.daily_metrics(prediction, labels, [0, 3, 7])


def test_prediction_uses_complete_date_universe_without_label_or_tail_filtering():
    class Panel:
        def __init__(self):
            self.labels = np.array([3., np.nan, -100., 1., 2., np.nan, 100., 4., 2.], dtype=np.float32)
            self.instrument_ids = np.arange(9, dtype=np.int32)
            self.calls = []

        def split(self, split):
            assert split == "valid"
            return np.arange(9), np.array([0, 4, 9]), np.array(["2020-01-02", "2020-01-03"], dtype="datetime64[D]")

        def batch(self, rows):
            self.calls.append(rows.copy())
            features = torch.zeros(len(rows), 8, 221)
            features[:, -1, 0] = torch.as_tensor(rows, dtype=torch.float32)
            return features, torch.zeros(len(rows), 8, dtype=torch.bool)

    class CompleteDateModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seen_sizes = []

        def forward(self, features, padding):
            self.seen_sizes.append(len(features))
            return features[:, -1, 0] + features[:, -1, 0].mean()

    panel, model = Panel(), CompleteDateModel()
    metrics, arrays = experiment.predict_split(model, panel, "valid")
    assert model.seen_sizes == [4, 5]
    np.testing.assert_array_equal(np.concatenate(panel.calls), np.arange(9))
    np.testing.assert_array_equal(arrays["rows"], np.arange(9))
    np.testing.assert_array_equal(arrays["labels"], panel.labels)
    assert metrics["inference_rows"] == 9 and metrics["scored_rows"] == 7
    np.testing.assert_array_equal(arrays["predictions"][:4], [1.5, 2.5, 3.5, 4.5])


def test_numerical_checkpoint_exactly_replays_nontrivial_forecasts(tmp_path):
    torch.manual_seed(71)
    model = build_paper_financial_model("mira_innovation").eval()
    with torch.no_grad():
        model.model.anchor.head.weight.normal_(std=.01)
        model.model.anchor.head.bias.fill_(.2)
    features = torch.randn(7, 8, 221)
    padding = torch.zeros(7, 8, dtype=torch.bool)
    padding[0] = True
    expected = model(features, padding)
    path = tmp_path / "checkpoint.npz"
    experiment.save_state(model, path)
    torch.manual_seed(73)
    clone = build_paper_financial_model("mira_innovation").eval()
    assert not torch.equal(clone(features, padding), expected)
    experiment.load_state(clone, path)
    torch.testing.assert_close(clone(features, padding), expected, atol=0, rtol=0)


@pytest.mark.parametrize("corruption", ["nonfinite", "cast_overflow", "shape", "names"])
def test_numerical_checkpoint_rejects_corruption_before_model_use(tmp_path, corruption):
    model = torch.nn.Linear(1, 1)
    values = {"weight": np.ones((1, 1), dtype=np.float32), "bias": np.zeros(1, dtype=np.float32)}
    if corruption == "nonfinite":
        values["weight"][0, 0] = np.nan
    elif corruption == "cast_overflow":
        values["weight"] = np.array([[1e300]], dtype=np.float64)
    elif corruption == "shape":
        values["weight"] = np.ones((2, 1), dtype=np.float32)
    else:
        values.pop("bias")
    path = tmp_path / "bad.npz"
    np.savez(path, **values)
    with pytest.raises(ValueError, match="checkpoint|Checkpoint"):
        experiment.load_state(model, path)


@pytest.mark.parametrize("changed", ["config", "source", "cache"])
def test_registration_is_immutable_when_config_source_or_cache_changes(tmp_path, monkeypatch, changed):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "manifest.json").write_text('{"status":"complete"}')
    config = study_config()
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    output = tmp_path / "study"
    source = {"base_git_commit": "fixed", "files": {"model.py": "initial"}}

    class Panel:
        def __init__(self, directory, *, verify=False):
            assert verify
            self.root = Path(directory)
            self.manifest = {"splits": {"train": 10, "valid": 2, "test": 3}}
            self.contract = {"nominal_segments": {"train": ["2008-01-01", "2019-12-31"]}}

    monkeypatch.setattr(experiment, "PaperPanel", Panel)
    monkeypatch.setattr(experiment, "source_identity", lambda: copy.deepcopy(source))
    first = experiment.register_study(cache, output, config_path)
    frozen = (output / "registration.json").read_bytes()
    assert experiment.register_study(cache, output, config_path) == first
    if changed == "config":
        config["training"]["learning_rate"] = .002
        config_path.write_text(json.dumps(config))
    elif changed == "source":
        source["files"]["model.py"] = "changed"
    else:
        (cache / "manifest.json").write_text('{"status":"complete","changed":true}')
    with pytest.raises(ValueError, match="cannot be changed"):
        experiment.register_study(cache, output, config_path)
    assert (output / "registration.json").read_bytes() == frozen


def test_nonfinite_gradient_clipping_is_not_a_valid_registered_recipe():
    config = study_config()
    config["training"]["gradient_clip_value"] = float("nan")
    with pytest.raises(ValueError, match="training"):
        experiment.validate_config(config)


def test_test_release_is_blocked_before_loading_test_data_when_any_fit_is_missing(tmp_path, monkeypatch):
    output = tmp_path / "study"
    config = study_config()
    registration = {"config": config}
    experiment.write_json(output / "registration.json", registration)
    registration_hash = experiment.file_sha256(output / "registration.json")
    missing = (config["models"][-1], config["seeds"][-1])
    for model in config["models"]:
        for seed in config["seeds"]:
            if (model, seed) != missing:
                experiment.write_json(output / "fits" / f"{model}_seed{seed}" / "manifest.json", {})

    def completed(directory):
        model, seed = Path(directory).name.rsplit("_seed", 1)
        return {"model": model, "seed": int(seed), "registration_sha256": registration_hash}

    def forbidden(*args, **kwargs):
        pytest.fail("A test panel was accessed before every registered fit completed")

    monkeypatch.setattr(experiment, "_assert_registration", lambda *args: registration)
    monkeypatch.setattr(experiment, "verify_fit", completed)
    monkeypatch.setattr(experiment, "PaperPanel", forbidden)
    with pytest.raises(ValueError, match="unfinished"):
        experiment.release_test(tmp_path / "cache", output)
    assert not (output / "test_release.json").exists()
    assert not (output / "test").exists()


def test_summary_retains_undefined_information_ratios_without_crashing(tmp_path, monkeypatch):
    config = study_config()
    config["models"] = ["linear_anchor"]
    registration = {"config": config, "claim_scope": "synthetic contract check"}
    experiment.write_json(tmp_path / "registration.json", registration)
    receipts = [{
        "model": "linear_anchor", "seed": seed, "parameters": 1769,
        "best_epoch": 1, "runtime_seconds": 0.,
        "validation": {"ic": .5, "rank_ic": .5, "ic_ir": None, "rank_ic_ir": None},
    } for seed in config["seeds"]]
    monkeypatch.setattr(experiment, "complete_roster", lambda *args: (registration, receipts))
    summary = experiment.summarize_study(tmp_path)
    assert summary["status"] == "validation_complete"
    assert summary["models"][0]["validation"]["ic_ir"]["mean"] is None
    assert summary["models"][0]["validation"]["rank_ic_ir"]["mean"] is None
