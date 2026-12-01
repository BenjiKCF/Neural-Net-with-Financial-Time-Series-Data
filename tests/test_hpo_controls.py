"""Registered controls and scheduling must not change validation selection."""

import json
from concurrent.futures import Future

import pandas as pd
import pytest
from test_hpo import install_fake_fitting, protocol, study_config

from financial_ts import hpo
from financial_ts.hpo_training import resolve_config


def test_registered_reference_is_eligible_and_survives_shortlisting(tmp_path, monkeypatch):
    reference = resolve_config(hpo.incumbent_config() | {"d_model": 16})
    cfg = hpo.validate_config(
        study_config(n_trials=2, reference_candidates={"reference_previous": reference})
    )
    install_fake_fitting(monkeypatch)
    candidates = hpo._run_search(protocol(cfg), tmp_path / "provider", tmp_path)
    assert candidates["reference_previous"] == reference
    lock = hpo._confirm(protocol(cfg), tmp_path / "provider", tmp_path, candidates)
    assert lock["selected"] == "reference_previous"
    assert lock["test_used_for_selection"] is False
    table = pd.read_csv(tmp_path / "confirmation.csv")
    assert len(table.query("candidate == 'reference_previous'")) == 4


def test_out_of_order_workers_preserve_rows_and_selection(tmp_path, monkeypatch):
    install_fake_fitting(monkeypatch)
    candidates = {
        "incumbent": resolve_config(hpo.incumbent_config()),
        "reference_previous": resolve_config(hpo.incumbent_config() | {"d_model": 16}),
    }
    sequential, parallel = tmp_path / "sequential", tmp_path / "parallel"
    sequential.mkdir()
    parallel.mkdir()
    first = hpo._confirm(protocol(), tmp_path / "provider", sequential, candidates)

    class ReverseCompletionExecutor:
        def __init__(self, *, initializer, initargs, **kwargs):
            initializer(*initargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def submit(self, function, task):
            future = Future()
            future.set_result(function(task))
            return future

    monkeypatch.setattr(hpo, "ProcessPoolExecutor", ReverseCompletionExecutor)
    monkeypatch.setattr(hpo, "as_completed", lambda futures: reversed(list(futures)))
    second = hpo._confirm(
        protocol(study_config(confirmation_workers=3)),
        tmp_path / "provider",
        parallel,
        candidates,
    )
    assert first["ranking"] == second["ranking"]
    assert first["selected"] == second["selected"]
    assert (sequential / "confirmation.csv").read_bytes() == (
        parallel / "confirmation.csv"
    ).read_bytes()


def test_final_resource_cannot_be_reclassified_as_pruned(tmp_path, monkeypatch):
    optuna = pytest.importorskip("optuna")
    install_fake_fitting(monkeypatch)
    calls = []

    def prune_only_at_final_epoch(trial):
        last_step = trial._get_latest_trial().last_step
        calls.append(last_step)
        return last_step == 2

    monkeypatch.setattr(optuna.trial.Trial, "should_prune", prune_only_at_final_epoch)
    hpo._run_search(protocol(study_config(n_trials=2)), tmp_path / "provider", tmp_path)
    trials = json.loads((tmp_path / "trials.json").read_text())["trials"]
    assert [trial["state"] for trial in trials if trial["state"] != "WAITING"] == [
        "COMPLETE",
        "COMPLETE",
    ]
    assert calls == [1]


@pytest.mark.parametrize(
    "change",
    [
        {"confirmation_workers": 0},
        {"confirmation_workers": True},
        {"reference_candidates": {"incumbent": {}}},
    ],
)
def test_invalid_control_or_worker_configuration_rejected(change):
    with pytest.raises(ValueError):
        hpo.validate_config(study_config(**change))
