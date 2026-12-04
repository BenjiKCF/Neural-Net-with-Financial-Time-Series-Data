"""Chronological release and authenticated native-replay orchestration checks."""

import copy
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from financial_ts.rl_portfolio import PortfolioEpisode

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("run_rl_comparison")


def episode(year=2025):
    dates = pd.bdate_range(f"{year}-01-02", periods=4)
    rows = []
    for i, date in enumerate(dates[:2]):
        for j, symbol in enumerate(("A", "B", "C")):
            rows.append({"datetime": date, "instrument": symbol,
                         "score": 0.13 if j else -0.07, "score_rank": [1/3, 5/6, 5/6][j],
                         "momentum_5": 0.01 * j, "momentum_20": 0.02 * j,
                         "volatility_20": 0.01, "log_volume": 8.0 + j,
                         "raw_return": [-0.01, 0.02, 0.01][j],
                         "entry_date": dates[i + 1], "exit_date": dates[i + 2],
                         "benchmark_return": 0.002})
    panel = pd.DataFrame(rows).set_index(["datetime", "instrument"])
    return PortfolioEpisode(str(year), panel, {
        "score_source": "prequential_oos", "source": "synthetic-test-only",
        "latest_forecaster_label_date": f"{year-1}-12-20",
    })


@pytest.fixture
def native_case(study, tmp_path, monkeypatch):
    import qlib.backtest

    item = episode()
    forecasts = item.panel[["score"]].copy()
    config = study.read(study.DEFAULT_CONFIG)["native_backtest"]
    observed = []

    def backtest(**kwargs):
        observed.append(kwargs)
        dates = pd.bdate_range(kwargs["start_time"], kwargs["end_time"])
        report = pd.DataFrame({"return": 0.0, "cost": 0.0, "bench": 0.0,
                               "turnover": 0.0, "account": config["account"]}, index=dates)
        position = SimpleNamespace(get_stock_weight_dict=lambda only_stock=False: {},
                                   get_cash=lambda: config["account"],
                                   calculate_value=lambda: config["account"])
        return {"1day": (report, {date: position for date in dates})}, {}

    monkeypatch.setattr(qlib.backtest, "backtest", backtest)
    return item, forecasts, config, tmp_path / "native" / "topk", observed


def test_native_replay_keeps_raw_signal_dates_and_includes_final_exit(study, native_case):
    item, forecasts, config, output, observed = native_case
    result = study.native_replay(None, item, forecasts, output, config, "protocol", "mixer")
    assert len(observed) == 1
    call = observed[0]
    assert call["start_time"] == item.panel.entry_date.min()
    assert call["end_time"] == item.last_exit
    first_date = item.first_signal
    native_scores = call["strategy"].signal.get_signal(first_date, first_date)
    if isinstance(native_scores, pd.DataFrame):
        native_scores = native_scores.iloc[:, 0]
    expected = forecasts.score.xs(first_date, level="datetime")
    pd.testing.assert_series_equal(native_scores, expected, check_names=False)
    assert result["days"] == 3  # First execution-cost bar plus two realized returns.
    assert result["prediction_pre_shifted"] is False
    assert result["information_ratio"] is None
    # Reusing a complete run verifies the files and does not call the executor again.
    replay = study.native_replay(None, item, forecasts, output, config, "protocol", "mixer")
    assert replay == result
    assert len(observed) == 1


def test_interrupted_native_directory_is_preserved_then_replayed(study, native_case):
    item, forecasts, config, output, observed = native_case
    output.mkdir(parents=True)
    (output / "partial.txt").write_text("Interrupted executor evidence")
    study.native_replay(None, item, forecasts, output, config, "protocol", "mixer")
    preserved = list((output.parent / "interrupted").glob("topk-*/partial.txt"))
    assert len(preserved) == 1
    assert preserved[0].read_text() == "Interrupted executor evidence"
    assert (output / "complete.json").is_file()
    assert len(observed) == 1


def test_native_resume_rejects_changed_forecasts_and_changed_evidence(study, native_case):
    item, forecasts, config, output, observed = native_case
    study.native_replay(None, item, forecasts, output, config, "protocol", "mixer")
    altered = forecasts.copy()
    altered.iloc[0, 0] += 0.001
    with pytest.raises(ValueError, match="input identity"):
        study.native_replay(None, item, altered, output, config, "protocol", "mixer")
    with (output / "portfolio_daily.csv").open("a") as stream:
        stream.write("corrupted evidence\n")
    identity = study.native_identity(None, item, forecasts, config, "protocol", "mixer")
    with pytest.raises(ValueError, match="completion hashes"):
        study.verify_native(output, identity)
    assert len(observed) == 1


def test_native_summary_is_recomputed_even_if_its_checksum_was_updated(study, native_case):
    item, forecasts, config, output, _ = native_case
    study.native_replay(None, item, forecasts, output, config, "protocol", "mixer")
    summary = study.read(output / "summary.json")
    summary["net_return"] = 0.75
    (output / "summary.json").write_text(json.dumps(summary))
    completion = study.read(output / "complete.json")
    completion["files"]["summary.json"] = study.sha(output / "summary.json")
    (output / "complete.json").write_text(json.dumps(completion))
    identity = study.native_identity(None, item, forecasts, config, "protocol", "mixer")
    with pytest.raises(ValueError, match="does not reproduce"):
        study.verify_native(output, identity)


class FinalTestReached(Exception):
    pass


@pytest.fixture
def locked_policy_study(study, tmp_path, monkeypatch):
    config = copy.deepcopy(study.read(study.DEFAULT_CONFIG))
    config["num_threads"] = 1
    config["policy"].update(hidden_size=2, epochs=1, max_positions=2, max_weight=0.475)
    protocol = {"identity_sha256": "synthetic-test-protocol", "config": config}
    accessed = []

    def prepare(provider, forecast_root, output, model, fold):
        accessed.append(fold)
        if fold == "2025":
            lock = study.read(output / "selection_lock.json")
            assert lock["seeds"] == config["policy_seeds"]
            assert len(lock["policy_hashes"]) == 5
            for seed in config["policy_seeds"]:
                for filename, digest in lock["policy_hashes"][str(seed)].items():
                    assert study.sha(output / "policies" / f"seed-{seed}" / filename) == digest
            raise FinalTestReached
        item = episode(int(fold))
        return item, item.panel[["score"]].copy()

    monkeypatch.setattr(study, "init_qlib", lambda *_: None)
    monkeypatch.setattr(study, "prepare_episode", prepare)
    with pytest.raises(FinalTestReached):
        study.run_model(tmp_path / "provider", tmp_path / "forecasts", tmp_path, protocol, "mixer")
    return tmp_path, protocol, accessed


def test_final_test_is_opened_only_after_all_five_policy_checkpoints_lock(
    study, locked_policy_study, monkeypatch,
):
    output, protocol, accessed = locked_policy_study
    assert accessed == ["2019", "2021", "2023", "2025"]

    def forbid_refit(*args, **kwargs):
        raise AssertionError("A selected policy must not be retrained after final test access")

    monkeypatch.setattr(study, "fit_rl_portfolio", forbid_refit)
    with pytest.raises(FinalTestReached):
        study.run_model(output / "provider", output / "forecasts", output, protocol, "mixer")
    assert accessed[-4:] == ["2019", "2021", "2023", "2025"]


def test_corrupted_locked_policy_blocks_test_read(study, locked_policy_study):
    output, protocol, accessed = locked_policy_study
    accessed.clear()
    weights = output / "mixer/policies/seed-7/weights.npz"
    weights.write_bytes(weights.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="hash"):
        study.run_model(output / "provider", output / "forecasts", output, protocol, "mixer")
    assert "2025" not in accessed


def test_forecaster_registration_cannot_trust_a_stale_identity_field(study, tmp_path):
    forecasts = tmp_path / "forecasts"
    forecasts.mkdir()
    (forecasts / "protocol.json").write_text(json.dumps({
        "identity_sha256": "stale-identity", "registered_at_utc": "earlier",
        "provider": {"sha256": "changed-provider"},
    }))
    with pytest.raises(ValueError, match="protocol digest"):
        study.register(tmp_path / "provider", forecasts, tmp_path / "output", study.DEFAULT_CONFIG)


def test_completed_study_requires_the_expected_model_and_protocol(study, tmp_path):
    (tmp_path / "result.json").write_text(json.dumps({
        "protocol_sha256": "p1", "model": "mixer", "status": "completed",
    }))
    (tmp_path / "complete.json").write_text(json.dumps({
        "protocol_sha256": "p1", "files": {"result.json": study.sha(tmp_path / "result.json")},
    }))
    with pytest.raises(ValueError, match="study identity"):
        study.verify_completed(tmp_path, "p2", "mixer")
    with pytest.raises(ValueError, match="study identity"):
        study.verify_completed(tmp_path, "p1", "moe")
