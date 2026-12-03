"""Scientific contract and real checkpoint checks for the balanced comparison."""

import copy
import importlib
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("run_balanced_family_validation")


@pytest.fixture
def config():
    return json.loads((ROOT / "configs/balanced_family_validation.json").read_text())


def test_balanced_grid_preserves_all_three_protected_recipes(study, config):
    grid = study.candidates(config)
    assert len(grid) == 8
    assert all(len(grid[family]) == 4 for family in study.FAMILIES)
    common = config["shared_candidate"]
    for family in study.FAMILIES:
        for candidate in grid[family].values():
            assert all(candidate[key] == value for key, value in common.items())
    h3 = json.loads((ROOT / "configs/hpo_research2026.json").read_text())
    for name, candidate in h3["reference_candidates"].items():
        assert config["references"][name] == candidate
    trials = json.loads((ROOT / study.H3 / "trials.json").read_text())["trials"]
    trial = next(row for row in trials if row["number"] == 3)
    assert trial["state"] == "COMPLETE"
    assert config["references"]["reference_spectral_patch_trial3"] == trial["attributes"]["config"]
    assert 5 * 4 * 2 == config["expected_fits"]["screening"]
    assert 8 * 2 * 5 == config["expected_fits"]["confirmation"]


@pytest.mark.parametrize("change", ["unequal_recipe", "missing_family", "short_epochs", "ceiling"])
def test_unbalanced_or_underfunded_design_fails_closed(study, config, change):
    if change == "unequal_recipe":
        config["recipes"]["adamw_mse"]["lr"] = 0.01
    elif change == "missing_family":
        del config["families"]["spectral_regime_moe"]
    elif change == "short_epochs":
        config["confirmation_epochs"] = 6
    else:
        config["parameter_ceiling"] = 1
    with pytest.raises(ValueError):
        study.candidates(config)


def test_rank_rejects_missing_duplicate_and_nonfinite_evidence(study):
    rows = [{"candidate": name, "fold": "fold-0", "seed": 42,
             "rank_ic": 0.1, "rmse": 0.02, "parameter_count": count}
            for name, count in (("large", 20), ("small", 10))]
    study.roster(rows, ["large", "small"], [{"id": "fold-0"}], [42])
    assert study.rank(rows)[0]["candidate"] == "small"
    with pytest.raises(ValueError, match="roster"):
        study.roster(rows[:1], ["large", "small"], [{"id": "fold-0"}], [42])
    with pytest.raises(ValueError, match="Duplicate"):
        study.rank(rows + rows[:1])
    rows[0]["rank_ic"] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        study.rank(rows)


@pytest.fixture
def real_fit(study, config, tmp_path, monkeypatch):
    from test_hpo_research2026 import ResearchDataset

    dataset = ResearchDataset()
    del dataset.segments["test"]
    candidate = study.resolve_config({
        **config["shared_candidate"], "architecture": "spectral_patch_moe",
        **config["families"]["spectral_patch_moe"], "d_feat": 3, "d_model": 8,
        "batch_size": 12, "loss": "huber", "optimizer": "adamw",
    })
    calls = []

    def prepared(provider, fold, output, *, evaluation):
        calls.append(evaluation)
        assert evaluation is False
        return dataset

    monkeypatch.setattr(study, "prepare_dataset", prepared)
    local = {**config, "confirmation_epochs": 2, "confirmation_seeds": [42], "num_threads": 1}
    protocol = {"config": local, "identity_sha256": "synthetic-contract-check",
                "group": "spectral_patch_moe", "folds": [{"id": "fold-0"}]}
    selected = {"adamw_huber": candidate}
    rows = study.run_phase(tmp_path / "provider", tmp_path, protocol, selected, "confirmation")
    assert calls == [False]
    assert {segment for segment, _, _ in dataset.calls} == {"train", "valid"}
    return tmp_path, protocol, selected, rows


def test_real_fit_retains_numerical_checkpoint_and_reproduces_validation(study, real_fit):
    root, protocol, selected, rows = real_fit
    verified = study.verify_phase(root, protocol, selected, "confirmation", {})
    assert verified[0]["rank_ic"] == rows[0]["rank_ic"]
    folder = root / "confirmation/adamw_huber/fold-0/seed-42"
    assert (folder / "checkpoint/weights.npz").is_file()
    assert len(study.read(folder / "fit.json")["history"]) == 2
    # Resume validates the existing complete evidence; it must not train again.
    common = {}
    study.verify_phase(root, protocol, selected, "confirmation", common)
    assert len(common["fold-0"]) == 12


def test_cross_group_label_roster_mismatch_is_rejected(study, real_fit):
    root, protocol, selected, _ = real_fit
    folder = root / "confirmation/adamw_huber/fold-0/seed-42"
    labels = study.validation_frame(folder).label.copy()
    labels.iloc[0] += 1.0
    with pytest.raises(ValueError, match="rosters differ"):
        study.verify_phase(root, protocol, selected, "confirmation", {"fold-0": labels})


def test_checkpoint_corruption_and_missing_epoch_are_rejected(study, real_fit):
    root, protocol, selected, _ = real_fit
    folder = root / "confirmation/adamw_huber/fold-0/seed-42"
    receipt = study.read(folder / "fit.json")
    receipt["history"] = receipt["history"][:1]
    study.save(folder / "fit.json", receipt)
    completion = study.read(folder / "complete.json")
    completion["files"]["fit.json"] = study.sha(folder / "fit.json")
    study.save(folder / "complete.json", completion)
    with pytest.raises(ValueError, match="epoch budget"):
        study.verify_phase(root, protocol, selected, "confirmation", {})
    weights = folder / "checkpoint/weights.npz"
    weights.write_bytes(weights.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="hashes differ"):
        study.verify_phase(root, protocol, selected, "confirmation", {})


def test_aggregation_rejects_different_runtime_or_source_identity(study, tmp_path, monkeypatch):
    monkeypatch.setattr(study, "verify", lambda *args: {"status": "passed"})
    for number, group in enumerate(sorted(study.FAMILIES | study.REFERENCES)):
        folder = tmp_path / group
        study.save(folder / "protocol.json", {"group": group, "identity_sha256": str(number % 2)})
        rows = [{"candidate": "recipe", "fold": "fold-0", "seed": 42,
                 "rank_ic": 0.1, "rmse": 0.02, "parameter_count": 10}]
        pd.DataFrame(rows).to_csv(folder / "confirmation.csv", index=False)
    with pytest.raises(ValueError, match="identities"):
        study.aggregate(tmp_path)
    assert not (tmp_path / "summary").exists()


def test_candidate_resolution_does_not_mutate_registered_config(study, config):
    original = copy.deepcopy(config)
    study.candidates(config)
    assert config == original


def test_generated_folds_match_json_registration_and_still_reject_date_drift(study, config):
    calendar = pd.bdate_range("2024-01-01", "2026-11-26")
    generated = study.make_validation_folds(calendar, config)
    registered = json.loads(json.dumps(generated))
    assert study.frozen_folds(calendar, config, registered) == registered
    changed = copy.deepcopy(registered)
    changed[0]["segments"]["valid"][0] = "2026-01-01"
    with pytest.raises(ValueError, match="Chronological folds differ"):
        study.frozen_folds(calendar, config, changed)
