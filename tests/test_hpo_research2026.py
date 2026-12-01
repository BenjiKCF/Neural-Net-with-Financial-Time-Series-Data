"""Bounded integration checks for opt-in research models and spawn confirmation."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from qlib.data.dataset import TSDataSampler
from qlib.data.dataset.handler import DataHandlerLP

from financial_ts import hpo
from financial_ts.architectures.research2026 import SpectralRegimeMoEEncoder
from financial_ts.catalog import NEURAL_MODELS, RESEARCH_NEURAL_MODELS
from financial_ts.hpo_training import TrainedCandidate, resolve_config, train_candidate


class ResearchDataset:
    """Real Qlib windows with audited train/validation/test access."""

    def __init__(self):
        dates = pd.bdate_range("2024-01-01", periods=44)
        index = pd.MultiIndex.from_product(
            [dates, ["AAA", "BBB", "CCC", "DDD"]], names=["datetime", "instrument"]
        )
        features = np.random.default_rng(241).normal(size=(len(index), 3))
        target = 0.004 * features[:, 0] - 0.002 * features[:, 1]
        self.frame = pd.DataFrame(
            np.column_stack((features, target)),
            index=index,
            columns=pd.MultiIndex.from_tuples(
                [("feature", "x"), ("feature", "y"), ("feature", "z"), ("label", "return")]
            ),
        )
        self.segments = {
            "train": (dates[32], dates[37]),
            "valid": (dates[38], dates[40]),
            "test": (dates[41], dates[43]),
        }
        self.step_len = 32
        self.handler = self
        self.calls = []
        self.allow_test_features = False

    def fetch(self, segment, col_set, data_key):
        start, end = segment
        return self.frame.loc[(slice(start, end), slice(None)), col_set].copy()

    def prepare(self, segment, col_set, data_key, dtype=None):
        self.calls.append((segment, col_set, data_key))
        if segment == "test" and not (self.allow_test_features and col_set == "feature"):
            raise AssertionError("Test data opened before explicit evaluation")
        if data_key == DataHandlerLP.DK_I and col_set != "feature":
            raise AssertionError("Inference opened labels")
        start, end = self.segments[segment]
        return TSDataSampler(
            self.frame[col_set].copy(),
            start=start,
            end=end,
            step_len=self.step_len,
            fillna_type="none",
            dtype=dtype,
        )


def recipe(name, *, optimizer="adamw", expert_loss_weight=0.1, sequence_length=32):
    kwargs = {"window_size": sequence_length}
    if name != "progressive_patch_mixer":
        kwargs["expert_loss_weight"] = expert_loss_weight
    return resolve_config(
        {
            "architecture": name,
            "architecture_kwargs": kwargs,
            "d_feat": 3,
            "d_model": 8,
            "nhead": 2,
            "num_layers": 1,
            "dropout": 0,
            "sequence_length": sequence_length,
            "batch_size": 12,
            "lr": 0.002,
            "optimizer": optimizer,
            "loss": "huber",
            "huber_delta": 0.75,
        }
    )


@pytest.mark.parametrize("name", RESEARCH_NEURAL_MODELS)
@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_research_fit_checkpoint_and_feature_only_replay(name, optimizer, tmp_path):
    if optimizer == "muon" and not hasattr(torch.optim, "Muon"):
        pytest.skip("Optional native Muon unavailable")
    data = ResearchDataset()
    candidate = train_candidate(
        data, recipe(name, optimizer=optimizer), seed=7, max_epochs=2, threads=1
    )
    assert {call[0] for call in data.calls} == {"train", "valid"}
    assert candidate.config["architecture"] == name
    assert name not in NEURAL_MODELS
    assert np.isfinite(candidate.best_valid_metrics["rank_ic"])
    data.allow_test_features = True
    expected = candidate.predict(data, "test")
    candidate.save(tmp_path / "checkpoint")
    data.frame = data.frame.drop(columns="label", level=0)
    data.calls.clear()
    restored = TrainedCandidate.load(tmp_path / "checkpoint", threads=1)
    assert restored.config == candidate.config
    pd.testing.assert_series_equal(restored.predict(data, "test"), expected)
    assert data.calls == [("test", "feature", DataHandlerLP.DK_I)]


@pytest.mark.parametrize("loss", ["huber", "ic"])
def test_expert_supervision_uses_only_normalized_training_labels(monkeypatch, loss):
    data = ResearchDataset()
    train_targets = data.fetch(data.segments["train"], "label", DataHandlerLP.DK_L).iloc[:, 0]
    expected = (train_targets - train_targets.mean()) / train_targets.std(ddof=0)
    # A large validation-only shift makes accidental auxiliary label access visible.
    start, end = data.segments["valid"]
    data.frame.loc[(slice(start, end), slice(None)), ("label", "return")] += 10
    original = SpectralRegimeMoEEncoder.supervised_auxiliary_loss
    received = []

    def observed(self, target, huber_delta):
        assert self.training
        assert huber_delta == 0.75
        received.extend(target.detach().cpu().numpy().tolist())
        return original(self, target, huber_delta)

    monkeypatch.setattr(SpectralRegimeMoEEncoder, "supervised_auxiliary_loss", observed)
    candidate = train_candidate(
        data, recipe("spectral_patch_moe") | {"loss": loss}, seed=7, max_epochs=1, threads=1
    )
    np.testing.assert_allclose(sorted(received), sorted(expected), rtol=1e-5, atol=1e-6)
    assert candidate.history[0]["train_direct_expert_loss"] > 0
    assert all(segment != "test" for segment, _, _ in data.calls)


def test_research_config_validation_preserves_rng_and_rejects_window_mismatch():
    before = torch.get_rng_state().clone()
    config = recipe("spectral_patch_moe")
    assert torch.equal(torch.get_rng_state(), before)
    with pytest.raises(ValueError, match="window_size must equal"):
        resolve_config(config | {"sequence_length": 64})


def _synthetic_confirmation_initializer(provider, fold, output, cfg):
    """Spawn owns its dataset; only provider I/O is replaced for this smoke test."""
    hpo._CONFIRMATION_WORKER = (fold, cfg, Path(output), ResearchDataset())


def test_spawn_confirmation_fits_and_locks_complete_deterministic_rows(tmp_path, monkeypatch):
    def synthetic_pool(**kwargs):
        assert kwargs["mp_context"].get_start_method() == "spawn"
        assert kwargs["initializer"] is hpo._confirmation_worker_init
        kwargs["initializer"] = _synthetic_confirmation_initializer
        return ProcessPoolExecutor(**kwargs)

    monkeypatch.setattr(hpo, "ProcessPoolExecutor", synthetic_pool)
    output = tmp_path / "study"
    output.mkdir()
    cfg = {
        "confirmation_epochs": 1,
        "confirmation_seeds": [7],
        "confirmation_workers": 2,
        "num_threads": 1,
        "device": "cpu",
    }
    protocol = {"config": cfg, "folds": [{"id": "fold-1"}], "identity_sha256": "test-study"}
    candidates = {
        "trial-0001": recipe("spectral_regime_moe"),
        "trial-0002": recipe("progressive_patch_mixer", sequence_length=64),
    }
    lock = hpo._confirm(protocol, tmp_path / "provider", output, candidates)
    assert lock["protocol_sha256"] == "test-study"
    assert lock["test_used_for_selection"] is False
    assert lock["selected"] == lock["ranking"][0]["candidate"]
    table = pd.read_csv(output / "confirmation.csv")
    assert table["candidate"].tolist() == list(candidates)
    assert table["fold"].tolist() == ["fold-1", "fold-1"]
    assert table["seed"].tolist() == [7, 7]
    for name, config in candidates.items():
        folder = output / "confirmation" / name / "fold-1" / "seed-7"
        fit = json.loads((folder / "fit.json").read_text())
        assert fit["config"] == config
        restored = TrainedCandidate.load(folder / "checkpoint", threads=1)
        data = ResearchDataset()
        data.step_len = config["sequence_length"]
        assert np.isfinite(restored.predict(data, "valid")).all()


def test_source_identity_covers_research_module():
    identity = hpo._code_identity()
    assert "architectures/research2026.py" in identity
    assert len(identity["architectures/research2026.py"]) == 64
