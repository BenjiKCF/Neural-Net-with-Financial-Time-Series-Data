"""Part 4 orchestration gates: matched controls, complete fits and sealed selection."""

import copy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from financial_ts import part4


@pytest.fixture
def study_config():
    return {
        "name": "part4_integrity_fixture",
        "release": "2026-11-26",
        "test_end_requested": "2026-11-23",
        "train_sessions": 120,
        "valid_sessions": 20,
        "test_sessions": 40,
        "validation_folds": 2,
        "warmup_sessions": 64,
        "sequence_length": 32,
        "epochs": 2,
        "seeds": [7, 42],
        "num_threads": 1,
        "device": "cpu",
    }


@pytest.fixture
def protocol(study_config):
    return {
        "schema_version": 1,
        "config": study_config,
        "arms": part4.experiment_arms(),
        "folds": [
            {"id": "fold-0", "segments": {"test": ["2026-09-01", "2026-10-30"]}},
            {"id": "fold-1", "segments": {"test": ["2026-09-01", "2026-10-30"]}},
        ],
        "identity_sha256": "a" * 64,
        "comparisons": {"optimizer": ["mixer_muon", "mixer_adamw_matched"]},
    }


def _groups(name):
    return [
        {
            "optimizer": "muon" if name == "mixer_muon" else "adamw",
            "parameter_names": ["blocks.0.feature.0.weight", "blocks.0.feature.3.weight"],
            "parameter_count": 4096,
            "learning_rate": part4.BASELINE["muon_lr"],
            "weight_decay": 0.0,
        },
        {
            "optimizer": "adamw",
            "parameter_names": ["linear_head.weight", "linear_head.bias"],
            "parameter_count": 629,
            "learning_rate": part4.BASELINE["lr"],
            "weight_decay": 0.0,
        },
    ]


def _completed_fits(protocol, output, *, only=None):
    """Write orchestration receipts without pretending to execute market training."""
    output.mkdir(parents=True, exist_ok=True)
    for name, arm in protocol["arms"].items():
        if only is not None and name not in only:
            continue
        for fold in protocol["folds"]:
            for seed in protocol["config"]["seeds"]:
                folder = part4._fit_path(output, name, fold, seed)
                checkpoint = folder / "checkpoint"
                checkpoint.mkdir(parents=True)
                # collect_fits tests custody and recipe identity; neural tensor
                # schema/load behavior is independently tested by trainer tests.
                np.savez(checkpoint / "weights.npz", fixture=np.asarray([seed], dtype=float))
                checksum = hashlib.sha256((checkpoint / "weights.npz").read_bytes()).hexdigest()
                record = {
                    "protocol_sha256": protocol["identity_sha256"],
                    "arm": name,
                    "fold": fold["id"],
                    "seed": seed,
                    "config": arm["config"],
                    "horizons": arm["horizons"],
                    "validation": {"rank_ic": 0.1, "rmse": 0.03},
                    "parameter_count": 10137,
                    "best_epoch": 1,
                    "optimizer_steps": 10,
                    "fit_seconds": 0.2,
                    "initial_state_sha256": "b" * 64,
                    "batch_order_sha256": "c" * 64,
                    "training_endpoints_labels_sha256": "d" * 64,
                    "optimizer_groups": _groups(name),
                    "target_mean": [0.0] * len(arm["horizons"]),
                    "target_std": [1.0] * len(arm["horizons"]),
                    "training_target_counts": [3] * len(arm["horizons"]),
                    "history": [{"epoch": 1}, {"epoch": 2}],
                    "checkpoint_weights_sha256": checksum,
                }
                (folder / "fit.json").write_text(json.dumps(record))
                metadata = {
                    "schema_version": 1,
                    "format": "financial_ts.part4_training.npz",
                    "config": arm["config"],
                    "horizons": arm["horizons"],
                    "seed": seed,
                    "weights_sha256": checksum,
                    "target_mean": [0.0] * len(arm["horizons"]),
                    "target_std": [1.0] * len(arm["horizons"]),
                    **{key: record[key] for key in (
                        "history", "best_epoch", "parameter_count", "optimizer_steps",
                        "fit_seconds", "initial_state_sha256", "batch_order_sha256",
                        "training_endpoints_labels_sha256", "optimizer_groups",
                        "training_target_counts",
                    )},
                }
                (checkpoint / "metadata.json").write_text(json.dumps(metadata))


def _change_fit(protocol, output, name, **changes):
    for fold in protocol["folds"]:
        for seed in protocol["config"]["seeds"]:
            path = part4._fit_path(output, name, fold, seed) / "fit.json"
            record = json.loads(path.read_text())
            record.update(changes)
            path.write_text(json.dumps(record))
            metadata_path = path.parent / "checkpoint" / "metadata.json"
            metadata = json.loads(metadata_path.read_text())
            metadata.update({key: value for key, value in changes.items() if key in metadata})
            metadata_path.write_text(json.dumps(metadata))


def test_configuration_is_frozen_copied_and_budget_explicit(study_config):
    resolved = part4.validate_part4_config(study_config)
    assert resolved == study_config and resolved is not study_config
    resolved["seeds"].append(2026)
    assert study_config["seeds"] == [7, 42]


@pytest.mark.parametrize("change", [
    {"release": "2026-11-27"}, {"release": "latest"},
    {"epochs": 0}, {"epochs": True}, {"seeds": []}, {"seeds": [7, 7]},
    {"seeds": [False]}, {"seeds": [-1]}, {"seeds": [2**32]},
    {"device": "auto"}, {"sequence_length": 16}, {"warmup_sessions": 63},
    {"name": "../outside"}, {"test_end_requested": "2026-11-23T12:00:00"},
    {"extra_option": 1},
])
def test_invalid_protocol_configuration_fails_closed(study_config, change):
    with pytest.raises(ValueError):
        part4.validate_part4_config(study_config | change)


def test_nine_arms_isolate_optimizer_architecture_loss_and_horizon_changes():
    arms = part4.experiment_arms()
    assert set(arms) == {
        "mixer_muon", "mixer_adamw_matched", "transformer", "mixer_moe", "looped_mixer",
        "mixer_rank_01", "mixer_rank_03", "mixer_multihorizon", "combined",
    }
    baseline = arms["mixer_muon"]["config"]
    expected_deltas = {
        "mixer_adamw_matched": {"optimizer"},
        "mixer_moe": {"architecture", "architecture_kwargs"},
        "looped_mixer": {"architecture", "architecture_kwargs"},
        "mixer_rank_01": {"loss"},
        "mixer_rank_03": {"loss", "ranking_weight"},
        "mixer_multihorizon": set(),
    }
    for name, expected in expected_deltas.items():
        changed = {key for key in baseline if arms[name]["config"][key] != baseline[key]}
        assert changed == expected, name
    assert all(arm["config"]["batching"] == "date" for arm in arms.values())
    assert arms["mixer_multihorizon"]["horizons"] == [1, 5, 10]
    assert arms["combined"]["horizons"] == [1, 5, 10]
    assert all(arm["horizons"] == [1] for name, arm in arms.items()
               if name not in {"combined", "mixer_multihorizon"})
    arms["mixer_moe"]["config"]["architecture_kwargs"]["num_experts"] = 99
    assert part4.experiment_arms()["mixer_moe"]["config"]["architecture_kwargs"] == {"num_experts": 3}
    assert baseline["architecture_kwargs"] == {}


def test_daily_scoring_counts_constant_predictions_targets_and_missing_heads():
    index = pd.MultiIndex.from_product(
        [pd.date_range("2026-01-01", periods=5), ["A", "B", "C"]],
        names=["datetime", "instrument"],
    )
    predictions = pd.DataFrame({
        "return_1d": [0, 1, 2, 0, 0, 0, 0, 1, 2, 0, 1, 2, 0, 1, 2],
        "return_5d": [2, 1, 0] * 5,
    }, index=index)
    labels = pd.DataFrame({
        "return_1d": [0, 1, 2, 0, 1, 2, 1, 1, 1, 0, np.nan, np.nan,
                      np.nan, np.nan, np.nan],
        "return_5d": [0, 1, 2] * 5,
    }, index=index)
    metrics, daily = part4._score_frame(predictions, labels)
    assert metrics["rank_ic"] == pytest.approx(0.5)
    assert metrics["rank_ic_days"] == 2
    assert metrics["constant_prediction_days"] == 1
    assert metrics["constant_target_days"] == 1
    assert metrics["undefined_small_days"] == 2
    assert metrics["evaluated_count"] == 10
    assert metrics["missing_labels"] == 5
    five_day = metrics["per_horizon"]["return_5d"]
    assert five_day["rank_ic"] == pytest.approx(-1.0)
    assert five_day["evaluated_count"] == 15 and five_day["missing_labels"] == 0
    assert len(daily) == 10
    constant_row = daily[(daily.datetime == "2026-01-02") & (daily.horizon == "return_1d")]
    assert constant_row.iloc[0].rank_ic == 0.0


def test_rank_ic_weights_dates_equally_and_aligns_labels_by_endpoint():
    index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2026-01-01"), str(i)) for i in range(5)]
        + [(pd.Timestamp("2026-01-02"), str(i)) for i in range(2)],
        names=["datetime", "instrument"],
    )
    predictions = pd.DataFrame({"return_1d": [0, 1, 2, 3, 4, 1, 0]}, index=index)
    labels = pd.DataFrame({"return_1d": [0, 1, 2, 3, 4, 0, 1]}, index=index)
    metrics, _ = part4._score_frame(predictions, labels.iloc[::-1])
    assert metrics["rank_ic"] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="finite"):
        part4._score_frame(predictions.assign(return_1d=np.nan), labels)
    with pytest.raises(ValueError, match="unique"):
        part4._score_frame(pd.concat([predictions, predictions.iloc[:1]]), labels)


def test_partial_shard_does_not_satisfy_selection_or_evaluation(protocol, tmp_path, monkeypatch):
    output = tmp_path / "study"
    _completed_fits(protocol, output, only={"mixer_muon"})
    with pytest.raises(ValueError, match="Missing declared fit"):
        part4.lock_selection(protocol, output)
    assert not (output / "selection_lock.json").exists()
    monkeypatch.setattr(part4, "register_part4", lambda *args: protocol)

    def forbidden_prepare(*args, **kwargs):
        pytest.fail("Historical test data was prepared before all declared training fits completed")

    monkeypatch.setattr(part4, "prepare_part4_dataset", forbidden_prepare)
    with pytest.raises(ValueError, match="Missing declared fit"):
        part4.run_part4(tmp_path / "provider", output, protocol["config"], phase="evaluate")


def test_collect_requires_every_declared_fold_seed_and_checkpoint_identity(protocol, tmp_path):
    _completed_fits(protocol, tmp_path)
    frame, records = part4.collect_fits(protocol, tmp_path)
    assert len(frame) == len(records) == 9 * 2 * 2
    target = part4._fit_path(tmp_path, "combined", protocol["folds"][-1], 42)
    path = target / "fit.json"
    original = path.read_bytes()
    record = json.loads(original)
    record["seed"] = 43
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="identity"):
        part4.collect_fits(protocol, tmp_path)
    path.write_bytes(original)
    with (target / "checkpoint" / "weights.npz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        part4.collect_fits(protocol, tmp_path)


@pytest.mark.parametrize("field,value", [
    ("horizons", [1, 5, 10]), ("seed", 123), ("best_epoch", 2),
    ("initial_state_sha256", "f" * 64), ("target_mean", [0.5]),
    ("target_std", [2.0]), ("training_target_counts", [100]),
])
def test_checkpoint_metadata_cannot_diverge_from_fit_receipt(protocol, tmp_path, field, value):
    _completed_fits(protocol, tmp_path)
    folder = part4._fit_path(tmp_path, "mixer_muon", protocol["folds"][0], 7)
    path = folder / "checkpoint" / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata[field] = value
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="metadata differs"):
        part4.collect_fits(protocol, tmp_path)


@pytest.mark.parametrize("field", [
    "initial_state_sha256", "batch_order_sha256", "training_endpoints_labels_sha256",
    "optimizer_steps", "parameter_count", "learning_rate", "weight_decay", "parameter_names",
])
def test_optimizer_audit_rejects_each_matching_requirement(protocol, tmp_path, field):
    _completed_fits(protocol, tmp_path)
    _, records = part4.collect_fits(protocol, tmp_path)
    assert part4.paired_optimizer_audit(protocol, records)["status"] == "passed"
    key = ("mixer_adamw_matched", "fold-0", 7)
    record = copy.deepcopy(records[key])
    if field in {"learning_rate", "weight_decay"}:
        record["optimizer_groups"][0][field] += 0.01
    elif field == "parameter_names":
        record["optimizer_groups"][0][field] = ["different.weight"]
    elif field.endswith("sha256"):
        record[field] = "e" * 64
    else:
        record[field] += 1
    records[key] = record
    with pytest.raises(ValueError, match="Unmatched optimizer"):
        part4.paired_optimizer_audit(protocol, records)


def test_selection_uses_complete_validation_means_and_declared_tie_breaks(protocol, tmp_path):
    _completed_fits(protocol, tmp_path)
    _change_fit(protocol, tmp_path, "looped_mixer", validation={"rank_ic": 0.3, "rmse": 0.04},
                parameter_count=100)
    _change_fit(protocol, tmp_path, "mixer_moe", validation={"rank_ic": 0.3, "rmse": 0.01},
                parameter_count=120)
    lock = part4.lock_selection(protocol, tmp_path)
    assert lock["selected"] == "looped_mixer"
    assert lock["test_used_for_selection"] is False
    assert len(lock["ranking"]) == 9 and all(row["fits"] == 4 for row in lock["ranking"])
    assert lock["optimizer_pair_audit"]["status"] == "passed"
    assert not (tmp_path / "evaluation").exists()


def test_run_writes_selection_lock_before_evaluation_can_open_data(protocol, tmp_path, monkeypatch):
    output = tmp_path / "study"
    _completed_fits(protocol, output)
    monkeypatch.setattr(part4, "register_part4", lambda *args: protocol)
    observed = []

    def evaluate(received_protocol, provider, received_output, lock):
        stored = json.loads((received_output / "selection_lock.json").read_text())
        assert stored == lock and stored["test_used_for_selection"] is False
        assert len(stored["ranking"]) == len(received_protocol["arms"])
        observed.append(stored["selected"])
        return {"status": "evaluation_boundary_reached"}

    monkeypatch.setattr(part4, "evaluate_part4", evaluate)
    result = part4.run_part4(tmp_path / "provider", output, protocol["config"], phase="evaluate")
    assert result["status"] == "evaluation_boundary_reached" and len(observed) == 1


@pytest.mark.parametrize("tampering", ["absent", "selection", "arms", "test_selection", "audit"])
def test_direct_evaluation_rejects_missing_or_tampered_lock_before_data_access(
    protocol, tmp_path, monkeypatch, tampering,
):
    _completed_fits(protocol, tmp_path)
    lock = part4.lock_selection(protocol, tmp_path)
    if tampering == "absent":
        (tmp_path / "selection_lock.json").unlink()
    elif tampering == "selection":
        lock["selected"] = "not_a_declared_arm"
    elif tampering == "arms":
        lock["evaluated_arms"] = ["mixer_muon"]
    elif tampering == "test_selection":
        lock["test_used_for_selection"] = True
    else:
        lock["optimizer_pair_audit"] = {"status": "passed", "pairs": []}
    if tampering != "absent":
        # Mutate both the in-memory and stored receipt: merely comparing the two
        # is insufficient. The receipt must still agree with completed fits.
        (tmp_path / "selection_lock.json").write_text(json.dumps(lock))

    def forbidden_prepare(*args, **kwargs):
        pytest.fail("Evaluation prepared test data before verifying the selection lock")

    monkeypatch.setattr(part4, "prepare_part4_dataset", forbidden_prepare)
    with pytest.raises((ValueError, FileNotFoundError)):
        part4.evaluate_part4(protocol, tmp_path / "provider", tmp_path, lock)


def test_training_shard_prepares_training_only_and_predicts_only_validation(
    protocol, tmp_path, monkeypatch,
):
    protocol = copy.deepcopy(protocol)
    protocol["config"]["seeds"] = [7]
    protocol["folds"] = protocol["folds"][:1]
    index = pd.MultiIndex.from_product(
        [[pd.Timestamp("2026-01-01")], ["A", "B", "C"]],
        names=["datetime", "instrument"],
    )
    labels = pd.DataFrame({f"return_{h}d": [0.01, 0.02, 0.03] for h in (1, 5, 10)}, index=index)
    reads = []

    class Handler:
        def fetch(self, selector, **kwargs):
            assert selector == "VALIDATION_ONLY"
            reads.append("validation_labels")
            return labels.copy()

    dataset = SimpleNamespace(handler=Handler(), segments={"valid": "VALIDATION_ONLY"})

    def prepare(*args, **kwargs):
        assert kwargs["evaluation"] is False
        reads.append("training_dataset")
        return dataset, {"segments": ["train", "valid"]}

    def predict(received, segment):
        assert received is dataset and segment == "valid"
        reads.append("validation_prediction")
        return labels[["return_1d"]].copy()

    def save(folder):
        folder.mkdir(parents=True)
        np.savez(folder / "weights.npz", fixture=[1.0])
        return {"weights_sha256": hashlib.sha256((folder / "weights.npz").read_bytes()).hexdigest()}

    def train(received, config, **kwargs):
        assert received is dataset and "test" not in received.segments
        assert kwargs["horizons"] == (1,)
        return SimpleNamespace(
            config=config, predict=predict, save=save, parameter_count=10137, best_epoch=1,
            optimizer_steps=2, fit_seconds=0.1, initial_state_sha256="b" * 64,
            batch_order_sha256="c" * 64, training_endpoints_labels_sha256="d" * 64,
            optimizer_groups=_groups("mixer_muon"), history=[{"epoch": 1}, {"epoch": 2}],
            target_mean=np.asarray([0.0]), target_std=np.asarray([1.0]),
            training_target_counts=[3],
        )

    monkeypatch.setattr(part4, "prepare_part4_dataset", prepare)
    monkeypatch.setattr("financial_ts.part4_training.train_part4_candidate", train)
    result = part4.train_part4(protocol, tmp_path / "provider", tmp_path, names=["mixer_muon"])
    assert result == {"status": "training_completed", "arms": ["mixer_muon"]}
    assert reads == ["training_dataset", "validation_labels", "validation_prediction"]
    assert not (tmp_path / "selection_lock.json").exists()
    assert not (tmp_path / "evaluation").exists()
