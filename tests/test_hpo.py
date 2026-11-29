"""HPO protocol, conditional search and interruption behavior without market downloads."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

optuna = pytest.importorskip("optuna")
torch = pytest.importorskip("torch")

from financial_ts import hpo  # noqa: E402
from financial_ts.catalog import NEURAL_MODELS  # noqa: E402
from financial_ts.hpo_training import _network, resolve_config  # noqa: E402

pytestmark = pytest.mark.filterwarnings(
    "ignore:.*experimental.*:optuna.exceptions.ExperimentalWarning"
)


def study_config(**overrides):
    calendar = pd.bdate_range("2024-01-02", periods=240)
    result = {
        "name": "test-hpo",
        "release": str(calendar[-1].date()),
        "test_end": str(calendar[-3].date()),
        "train_sessions": 40,
        "valid_sessions": 10,
        "test_sessions": 15,
        "validation_folds": 2,
        "warmup_sessions": 60,
        "n_trials": 4,
        "max_epochs": 2,
        "min_resource": 1,
        "confirmation_epochs": 2,
        "top_k": 2,
        "search_seed": 17,
        "confirmation_seeds": [7, 42],
        "num_threads": 1,
        "device": "cpu",
        "pruner": "asha",
        "timeout_seconds": 600,
        "space": {
            "architectures": ["transformer", "multiscale_residual_mixer"],
            "widths": [16, 32],
            "depths": [1, 2],
            "lookbacks": [8, 16],
            "heads": [2, 4],
            "optimizers": ["adamw", "sgd"],
            "losses": ["mse", "huber"],
            "batch_sizes": [64, 128],
            "dropouts": [0.0, 0.1],
            "schedules": ["constant", "cosine"],
            "beta1": [0.9],
            "beta2": [0.999],
            "grad_clips": [0.5, 1.0],
        },
    }
    result.update(overrides)
    return result


def protocol(config=None):
    cfg = study_config() if config is None else config
    return {
        "config": cfg,
        "identity_sha256": "test-identity",
        "folds": hpo.make_validation_folds(pd.bdate_range("2024-01-02", periods=240), cfg),
    }


def test_observed_session_purges_keep_label_endpoints_before_later_segments():
    # Deliberately remove business dates: embargo lengths follow observed sessions.
    calendar = pd.bdate_range("2023-01-02", periods=280).delete([40, 71, 72, 191])
    cfg = study_config(test_end=str(calendar[-3].date()))
    folds = hpo.make_validation_folds(calendar, cfg)
    assert len(folds) == 2
    for fold in folds:
        segments = fold["segments"]
        positions = {
            key: calendar.get_indexer(pd.to_datetime(value)) for key, value in segments.items()
        }
        assert positions["train"][1] + hpo.LABEL_HORIZON < positions["valid"][0]
        assert positions["valid"][1] + hpo.LABEL_HORIZON < positions["test"][0]
        assert positions["train"][1] - positions["train"][0] + 1 == 40
        assert positions["valid"][1] - positions["valid"][0] + 1 == 10
        assert positions["test"][1] - positions["test"][0] + 1 == 15
        assert pd.Timestamp(fold["tuning_data_end"]) < pd.Timestamp(segments["test"][0])
    assert folds[0]["segments"]["test"] == folds[1]["segments"]["test"]
    assert folds[0]["segments"]["valid"][1] < folds[1]["segments"]["valid"][0]


@pytest.mark.parametrize(
    "change",
    [
        {"n_trials": True},
        {"n_trials": 0},
        {"confirmation_epochs": 1},
        {"min_resource": 3},
        {"confirmation_seeds": [7, 7]},
        {"search_seed": -1},
        {"device": "mps"},
        {"pruner": "none"},
        {"warmup_sessions": 10},
        {"test_end": "2024/01/01"},
        {"unknown": 1},
    ],
)
def test_invalid_protocol_is_rejected(change):
    with pytest.raises(ValueError):
        hpo.validate_config(study_config(**change))


@pytest.mark.parametrize(
    "dimension,values",
    [
        ("widths", [15]),
        ("depths", [0]),
        ("lookbacks", [128]),
        ("architectures", ["invented_network"]),
        ("optimizers", ["invented_optimizer"]),
        ("losses", ["invented_loss"]),
        ("grad_clips", [float("nan")]),
        ("dropouts", [1.0]),
        ("batch_sizes", [64, 64]),
    ],
)
def test_invalid_search_dimension_is_rejected(dimension, values):
    cfg = study_config()
    cfg["space"][dimension] = values
    with pytest.raises(ValueError):
        hpo.validate_config(cfg)


def test_missing_label_horizon_unsorted_calendar_and_short_history_fail():
    calendar = pd.bdate_range("2024-01-02", periods=240)
    with pytest.raises(ValueError, match="subsequent observed"):
        hpo.make_validation_folds(calendar, study_config(test_end=str(calendar[-1].date())))
    with pytest.raises(ValueError, match="sorted and unique"):
        hpo.make_validation_folds(calendar[::-1], study_config())
    with pytest.raises(ValueError, match="Not enough"):
        hpo.make_validation_folds(calendar, study_config(train_sessions=220))


class FirstChoiceTrial:
    def __init__(self, choices=None, incumbent=False):
        self.choices = choices or {}
        self.user_attrs = {"incumbent": incumbent}
        self.requested = []

    def suggest_categorical(self, name, choices):
        self.requested.append(name)
        return self.choices.get(name, choices[0])

    def suggest_float(self, name, low, high, log=False):
        self.requested.append(name)
        return float(np.sqrt(low * high) if log else (low + high) / 2)


@pytest.mark.parametrize("architecture", NEURAL_MODELS)
def test_conditional_architecture_configuration_builds_real_forecaster(architecture):
    trial = FirstChoiceTrial({"architecture": architecture})
    candidate = hpo.sample_candidate(trial, study_config()["space"])
    recipe = resolve_config(candidate)
    torch.set_num_threads(1)
    model = _network(recipe).eval()
    features = torch.randn(3, recipe["sequence_length"], recipe["d_feat"])
    with torch.inference_mode():
        predicted = model(features, torch.zeros(features.shape[:2], dtype=torch.bool))
    assert predicted.shape == (3,)
    assert torch.isfinite(predicted).all()
    if architecture == "regime_linear_moe":
        assert "num_experts" not in candidate["architecture_kwargs"]
        assert model.num_experts == 3
    if architecture == "transformer":
        assert candidate["architecture_kwargs"] == {}
    assert "huber_delta" not in trial.requested and "ic_weight" not in trial.requested
    assert "warmup_fraction" not in trial.requested


def test_fixed_incumbent_is_not_sampled_from_search_space():
    trial = FirstChoiceTrial(incumbent=True)
    assert hpo.sample_candidate(trial, {}) == hpo.incumbent_config()
    assert trial.requested == []
    recipe = resolve_config(hpo.incumbent_config())
    assert recipe["architecture"] == "transformer"
    assert recipe["decay_mode"] == "all"
    assert recipe["d_model"] == 32 and recipe["sequence_length"] == 32


def install_fake_fitting(monkeypatch, outcomes=None):
    """Keep the real Optuna/study logic while replacing expensive neural fitting."""
    from financial_ts import hpo_training

    calls = []
    monkeypatch.setattr(
        hpo, "prepare_dataset", lambda *args, **kwargs: SimpleNamespace(step_len=32)
    )

    def train(dataset, candidate, *, seed, max_epochs, threads, device, epoch_callback=None):
        candidate = resolve_config(candidate)
        number = len(calls)
        calls.append({"candidate": candidate, "seed": seed})
        score = 1 / candidate["d_model"] + candidate["lr"] + 0.01 * (candidate["loss"] == "huber")
        if outcomes is not None:
            score = outcomes[number]
            if isinstance(score, Exception):
                raise score
        history = []
        for epoch in range(1, max_epochs + 1):
            row = {"rank_ic": score, "best_rank_ic": score, "rmse": 0.02}
            history.append(row)
            if epoch_callback:
                epoch_callback(epoch, row)
        return SimpleNamespace(config=candidate, seed=seed, score=score, history=history)

    def record(model, folder, dataset, *, save_weights):
        result = {
            "config": model.config,
            "seed": model.seed,
            "validation": {"rank_ic": model.score, "rmse": 0.02},
            "parameter_count": model.config["d_model"] * 100,
            "fit_seconds": 1.0,
            "history": model.history,
        }
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "fit.json").write_text(json.dumps(result))
        return result

    monkeypatch.setattr(hpo_training, "train_candidate", train)
    monkeypatch.setattr(hpo, "_record_fit", record)
    return calls


def test_failed_and_pruned_trials_remain_auditable(tmp_path, monkeypatch):
    cfg = study_config()
    cfg["space"]["architectures"].append("timesfm3_mini")
    install_fake_fitting(monkeypatch, [0.1, 0.2, ValueError("non-finite test loss"), -0.1])
    hpo._run_search(protocol(cfg), tmp_path / "provider", tmp_path)
    trials = json.loads((tmp_path / "trials.json").read_text())["trials"]
    assert [trial["state"] for trial in trials] == ["COMPLETE", "COMPLETE", "FAIL", "PRUNED"]
    assert "non-finite test loss" in trials[2]["attributes"]["error"]
    assert trials[2]["value"] is None
    assert trials[3]["intermediate_values"]
    assert (
        len(json.loads((tmp_path / "screening/trial-0003/progress.json").read_text())["history"])
        == 1
    )


def test_sequential_tpe_suggestions_survive_restart_exactly(tmp_path, monkeypatch):
    cfg = study_config(n_trials=13)
    proto = protocol(cfg)
    install_fake_fitting(monkeypatch)
    baseline, interrupted = tmp_path / "baseline", tmp_path / "interrupted"
    baseline.mkdir()
    interrupted.mkdir()
    hpo._run_search(proto, tmp_path / "provider", baseline)
    export = hpo._export_trials

    def interrupt_after_five(study, output):
        export(study, output)
        done = sum(trial.state.is_finished() for trial in study.trials)
        if done == 5:
            raise KeyboardInterrupt("Simulated process interruption between trials")

    monkeypatch.setattr(hpo, "_export_trials", interrupt_after_five)
    with pytest.raises(KeyboardInterrupt):
        hpo._run_search(proto, tmp_path / "provider", interrupted)
    monkeypatch.setattr(hpo, "_export_trials", export)
    hpo._run_search(proto, tmp_path / "provider", interrupted)
    first = json.loads((baseline / "trials.json").read_text())["trials"]
    resumed = json.loads((interrupted / "trials.json").read_text())["trials"]
    keys = ("number", "state", "params", "value", "intermediate_values")
    assert [{key: row[key] for key in keys} for row in resumed] == [
        {key: row[key] for key in keys} for row in first
    ]
    assert [row["attributes"]["sampling_seed"] for row in resumed] == [
        (cfg["search_seed"] + 104729 * i) % 2**32 for i in range(13)
    ]


def test_orphan_running_trial_is_failed_with_reason_and_new_work_continues(tmp_path, monkeypatch):
    cfg = study_config(n_trials=2)
    study = optuna.create_study(
        study_name=cfg["name"],
        direction="maximize",
        storage=f"sqlite:///{tmp_path / 'study.sqlite3'}",
    )
    study.ask()
    install_fake_fitting(monkeypatch)
    hpo._run_search(protocol(cfg), tmp_path / "provider", tmp_path)
    rows = json.loads((tmp_path / "trials.json").read_text())["trials"]
    assert rows[0]["state"] == "FAIL"
    assert rows[0]["attributes"].get("error")
    assert rows[1]["state"] == "COMPLETE"


def test_confirmation_locks_validation_winner_before_evaluation(tmp_path, monkeypatch):
    cfg, proto = study_config(), protocol()
    install_fake_fitting(monkeypatch)
    candidates = {
        "incumbent": resolve_config(hpo.incumbent_config()),
        "trial-0001": resolve_config(hpo.incumbent_config() | {"d_model": 16}),
    }
    monkeypatch.setattr(hpo, "_register", lambda *args: proto)
    monkeypatch.setattr(hpo, "_run_search", lambda *args: candidates)
    evaluated = []

    def evaluate(protocol, provider, output, lock):
        saved = json.loads((output / "selection_lock.json").read_text())
        assert saved == lock
        assert saved["selected"] == "trial-0001"
        assert saved["test_used_for_selection"] is False
        assert saved["ensemble_seeds"] == [7, 42]
        evaluated.append(True)
        return {"selected": saved["selected"]}

    monkeypatch.setattr(hpo, "_evaluate", evaluate)
    output = tmp_path / "study"
    assert hpo.run_hpo(tmp_path / "provider", output, cfg) == {"selected": "trial-0001"}
    assert evaluated == [True]
    table = pd.read_csv(output / "confirmation.csv")
    assert len(table) == 2 * 2 * 2
    assert set(table["candidate"]) == {"incumbent", "trial-0001"}


def test_resume_rejects_selection_lock_from_other_protocol_before_evaluation(tmp_path, monkeypatch):
    monkeypatch.setattr(hpo, "_register", lambda *args: protocol())
    monkeypatch.setattr(
        hpo, "_evaluate", lambda *args: pytest.fail("Evaluation must remain sealed")
    )
    output = tmp_path / "study"
    output.mkdir()
    (output / "selection_lock.json").write_text(json.dumps({"protocol_sha256": "other"}))
    with pytest.raises(ValueError, match="different study"):
        hpo.run_hpo(tmp_path / "provider", output, study_config())


def test_registration_rejects_changed_source_or_configuration(tmp_path, monkeypatch):
    provider, output = tmp_path / "provider", tmp_path / "study"
    (provider / "calendars").mkdir(parents=True)
    output.mkdir()
    calendar = pd.bdate_range("2024-01-02", periods=240)
    (provider / "calendars/day.txt").write_text("\n".join(calendar.strftime("%Y-%m-%d")) + "\n")
    (provider / "metadata.json").write_text(
        json.dumps(
            {
                "source": "chenditc/investment_data",
                "synthetic": False,
                "release_tag": str(calendar[-1].date()),
                "target_trade_date": str(calendar[-1].date()),
            }
        )
    )
    monkeypatch.setattr(hpo, "_code_identity", lambda: {"hpo.py": "original"})
    first = hpo._register(provider, output, study_config())
    assert hpo._register(provider, output, study_config()) == json.loads(json.dumps(first))
    with pytest.raises(ValueError, match="identity changed"):
        hpo._register(provider, output, study_config(search_seed=18))
    monkeypatch.setattr(hpo, "_code_identity", lambda: {"hpo.py": "changed"})
    with pytest.raises(ValueError, match="identity changed"):
        hpo._register(provider, output, study_config())
