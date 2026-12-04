"""Time fences, frozen recipes and real checkpoint release for temporal transfer."""
import copy
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("run_temporal_generalization")


@pytest.fixture
def config():
    return json.loads((ROOT / "configs/temporal_generalization.json").read_text())


def test_frozen_recipes_reproduce_b1_parameter_counts(study, config):
    original = copy.deepcopy(config)
    resolved = study.validate_config(config)
    assert config == original
    assert resolved["mixer"]["optimizer"] == resolved["moe"]["optimizer"] == "adamw"
    assert resolved["mixer"]["loss"] == resolved["moe"]["loss"] == "huber"
    assert sum(p.numel() for p in study._network(resolved["mixer"]).parameters()) == 10137
    assert sum(p.numel() for p in study._network(resolved["moe"]).parameters()) == 2210


@pytest.mark.parametrize("change", ["recipe", "epochs", "policy_roles", "seeds", "years"])
def test_research_budget_recipe_or_policy_test_reassignment_is_rejected(study, config, change):
    if change == "recipe":
        config["models"]["moe"]["recipe"]["lr"] *= 2
    elif change == "epochs":
        config["epochs"] = 4
    elif change == "policy_roles":
        config["policy_roles"]["2025"] = "train"
    elif change == "seeds":
        config["seeds"] = [42]
    else:
        config["years"][-1] = 2026
    with pytest.raises(ValueError):
        study.validate_config(config)


def test_folds_use_observed_sessions_and_complete_label_purges(study, config):
    calendar = pd.bdate_range("2017-01-01", "2026-11-26")
    # Missing exchange dates must not be synthesized from weekday arithmetic.
    calendar = calendar.drop(pd.to_datetime(["2019-01-01", "2019-01-02", "2021-01-01",
                                           "2023-01-02", "2025-01-01", "2025-01-02"]))
    folds = study.temporal_folds(calendar, config)
    assert len(folds) == 4
    for year, fold in zip(config["years"], folds, strict=True):
        assert fold["id"] == str(year)
        for segment, count in (("train", 120), ("valid", 20), ("test", 60)):
            first, last = calendar.get_indexer(pd.to_datetime(fold["segments"][segment]))
            assert last - first + 1 == count
        train_last = calendar.get_loc(fold["segments"]["train"][1])
        valid_first = calendar.get_loc(fold["segments"]["valid"][0])
        valid_last = calendar.get_loc(fold["segments"]["valid"][1])
        test_first = calendar.get_loc(fold["segments"]["test"][0])
        assert train_last + 3 == valid_first
        assert valid_last + 3 == test_first
        assert fold["selection_label_available_through"] == str(calendar[test_first - 1].date())
        for row in fold["test_signal_clock"]:
            location = calendar.get_loc(row["datetime"])
            assert str(calendar[location + 1].date()) == row["execution_datetime"]
            assert str(calendar[location + 2].date()) == row["label_available_datetime"]
    assert folds[0]["segments"]["test"][0] == "2019-01-03"
    assert folds[-1]["segments"]["test"][0] == "2025-01-03"


def test_time_fences_reject_future_checkpoint_selection(study, config):
    fold = study.temporal_folds(pd.bdate_range("2017-01-01", "2026-11-26"), config)[0]
    fold["selection_label_available_through"] = fold["segments"]["test"][0]
    with pytest.raises(ValueError, match="overlap"):
        study.assert_time_fences(fold)


def test_ensemble_requires_identical_endpoint_and_raw_label_rosters(study):
    index = pd.MultiIndex.from_product([pd.to_datetime(["2025-01-02"]), ["A", "B"]],
                                      names=["datetime", "instrument"])
    first = pd.DataFrame({"score": [0.01, 0.02], "label": [0.04, np.nan]}, index=index)
    second = first.assign(score=[0.03, 0.04])
    np.testing.assert_allclose(study.ensemble([first, second]).score, [0.02, 0.03])
    with pytest.raises(ValueError, match="rosters"):
        study.ensemble([first, second.iloc[::-1]])
    second.loc[(pd.Timestamp("2025-01-02"), "A"), "label"] = 0.05
    with pytest.raises(ValueError, match="raw-label"):
        study.ensemble([first, second])


@pytest.fixture
def small_cell(study, config, tmp_path, monkeypatch):
    from test_hpo_research2026 import ResearchDataset

    data = ResearchDataset()
    dates = data.frame.index.get_level_values("datetime").unique()
    data.segments = {"train": (dates[32], dates[34]),
                     "valid": (dates[37], dates[38]), "test": (dates[41], dates[43])}
    candidate = study.resolve_config({**config["models"]["moe"]["recipe"],
                                      "d_feat": 3, "d_model": 8, "batch_size": 12})
    parameters = sum(p.numel() for p in study._network(candidate).parameters())
    local = copy.deepcopy(config)
    local.update(epochs=2, seeds=[7, 42], num_threads=1)
    local["models"]["moe"]["expected_parameters"] = parameters
    fold = {"id": "synthetic", "segments": {key: [str(start.date()), str(end.date())]
                                               for key, (start, end) in data.segments.items()},
            "train_label_available_through": str(dates[36].date()),
            "selection_label_available_through": str(dates[40].date()), "policy_role": "train",
            "test_signal_clock": [
                {"datetime": str(d.date()), "execution_datetime": str((d + pd.offsets.BDay()).date()),
                 "label_available_datetime": str((d + pd.offsets.BDay(2)).date())}
                for d in dates[41:44]
            ]}
    protocol = {"config": local, "resolved_candidates": {"moe": candidate},
                "identity_sha256": "synthetic-test-only", "folds": [fold]}
    calls = []

    def prepare(provider, passed_fold, output, *, sequence_length, evaluation):
        calls.append(evaluation)
        result = copy.deepcopy(data)
        if evaluation:
            cell = tmp_path / "synthetic/moe"
            lock = study.read(cell / "selection_lock.json")
            assert lock["seeds"] == [7, 42]
            assert len(lock["fit_completions"]) == 2
            assert all((cell / "fits" / f"seed-{seed}/fit_complete.json").exists()
                       for seed in local["seeds"])
            result.allow_test_features = True
        else:
            del result.segments["test"]
        return result

    monkeypatch.setattr(study, "prepare_dataset", prepare)
    study.run_cell(tmp_path / "provider", tmp_path, protocol, "moe", fold)
    assert calls == [False, True]
    return tmp_path, protocol, fold


def test_test_handler_opens_only_after_all_seed_checkpoints_are_locked(study, small_cell):
    root, protocol, fold = small_cell
    cell = root / "synthetic/moe"
    provenance = study.read(cell / "prediction_provenance.json")
    assert provenance["validation_predictions_eligible_for_policy_training"] is False
    assert provenance["test_predictions_eligible_for_policy_stage"] is True
    assert provenance["selection_label_available_through"] < provenance["test_bounds"][0]
    report = study.verify_cell(root, protocol, "moe", fold)
    assert report["seed_fits"] == 2
    assert report["test"]["prediction_count"] == 12
    # Resuming a completed cell verifies it without preparing either dataset again.
    assert study.run_cell(root / "provider", root, protocol, "moe", fold) == report


def test_corrupted_checkpoint_prevents_test_release(study, small_cell):
    root, protocol, fold = small_cell
    cell = root / "synthetic/moe"
    weights = cell / "fits/seed-7/checkpoint/weights.npz"
    weights.write_bytes(weights.read_bytes() + b"bad")
    with pytest.raises(ValueError, match="hash"):
        study.lock_checkpoints(cell, protocol, "moe", fold)


def test_missing_seed_prevents_test_release(study, small_cell):
    root, protocol, fold = small_cell
    cell = root / "synthetic/moe"
    (cell / "fits/seed-42/fit_complete.json").unlink()
    with pytest.raises(FileNotFoundError):
        study.lock_checkpoints(cell, protocol, "moe", fold)


def test_changed_test_evidence_is_rejected(study, small_cell):
    root, protocol, fold = small_cell
    path = root / "synthetic/moe/test_predictions.csv.gz"
    frame = study.read_predictions(path)
    frame.iloc[0, 0] += 0.05
    study.save_predictions(path, frame)
    with pytest.raises(ValueError, match="hash"):
        study.verify_cell(root, protocol, "moe", fold)
