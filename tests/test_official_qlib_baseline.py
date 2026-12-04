"""Provenance and chronology contracts for the directly official Qlib baseline."""

import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_official_qlib_baseline.py"
SPEC = importlib.util.spec_from_file_location("official_qlib_baseline", SCRIPT)
baseline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(baseline)


def test_upstream_blob_is_exact_and_any_recipe_edit_is_rejected(tmp_path):
    config, provenance = baseline.load_official_config()
    assert provenance["workflow_git_blob_sha1"] == "5ae316801531f606a593f5a1bbe418d619533e98"
    assert config["task"]["model"]["kwargs"]["learning_rate"] == 0.2
    changed = tmp_path / "modified.yaml"
    changed.write_bytes(baseline.CONFIG_PATH.read_bytes().replace(b"topk: 50", b"topk: 25"))
    with pytest.raises(ValueError, match="pinned upstream blob"):
        baseline.load_official_config(changed)


def test_canonical_run_changes_only_environment_and_thread_count(tmp_path):
    original, _ = baseline.load_official_config()
    untouched = copy.deepcopy(original)
    effective, _ = baseline.build_run_config(original, tmp_path, tmp_path / "result")
    assert original == untouched
    task_without_resource_override = copy.deepcopy(effective["task"])
    task_without_resource_override["model"]["kwargs"]["num_threads"] = 20
    assert task_without_resource_override == original["task"]
    assert effective["port_analysis_config"] == original["port_analysis_config"]
    assert "infer_processors" not in effective["data_handler_config"]
    assert effective["task"]["dataset"]["kwargs"]["handler"]["class"] == "Alpha158"


def test_matched_dates_reach_the_official_portfolio_record(tmp_path):
    original, _ = baseline.load_official_config()
    segments = {"train": ["2008-01-01", "2013-12-27"],
                "valid": ["2014-01-02", "2014-12-29"],
                "test": ["2015-01-05", "2015-12-31"]}
    effective, _ = baseline.build_run_config(original, tmp_path, tmp_path, segments=segments)
    official_record = effective["task"]["record"][-1]
    assert official_record["class"] == "PortAnaRecord"
    assert official_record["kwargs"]["config"]["backtest"]["start_time"] == "2015-01-05"
    assert official_record["kwargs"]["config"]["backtest"]["end_time"] == "2015-12-31"
    assert effective["task"]["dataset"]["kwargs"]["handler"]["kwargs"]["fit_end_time"] == "2013-12-27"
    assert effective["task"]["model"] == {
        **original["task"]["model"],
        "kwargs": {**original["task"]["model"]["kwargs"], "num_threads": 2},
    }


def test_matched_segments_reject_label_maturity_overlap(tmp_path):
    (tmp_path / "calendars").mkdir()
    calendar = pd.bdate_range("2020-01-01", periods=16)
    (tmp_path / "calendars/day.txt").write_text("\n".join(calendar.strftime("%Y-%m-%d")))
    segments = {"train": [str(calendar[0].date()), str(calendar[3].date())],
                "valid": [str(calendar[4].date()), str(calendar[7].date())],
                "test": [str(calendar[8].date()), str(calendar[11].date())]}
    original, _ = baseline.load_official_config()
    config, _ = baseline.build_run_config(original, tmp_path, tmp_path, segments=segments)
    with pytest.raises(ValueError, match="two-session label purges"):
        baseline.validate_calendar(tmp_path, config, matched=True)
    notes = baseline.validate_calendar(tmp_path, config, matched=False)
    assert len(notes["canonical_boundary_notes"]) == 2


def test_prediction_export_preserves_ties_raw_scores_and_dates(tmp_path):
    index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2020-01-03"), "SH000002"),
         (pd.Timestamp("2020-01-03"), "SH000001"),
         (pd.Timestamp("2020-01-06"), "SH000001")], names=["datetime", "instrument"])
    predictions = pd.DataFrame({"score": [0.23, 0.23, -1.1]}, index=index)
    path = tmp_path / "predictions.csv.gz"
    baseline.export_signal_frame(predictions, path)
    restored = pd.read_csv(path, parse_dates=["datetime"]).set_index(["datetime", "instrument"])
    pd.testing.assert_frame_equal(restored, predictions)


def test_official_strategy_reads_previous_trading_session_not_current():
    from qlib.contrib.strategy import TopkDropoutStrategy

    dates = pd.bdate_range("2020-01-01", periods=5)
    observations = []

    class Calendar:
        @staticmethod
        def get_trade_step():
            return 3

        @staticmethod
        def get_step_time(trade_step=None, shift=0):
            index = 3 if trade_step is None else trade_step
            return dates[index - shift], dates[index - shift]

    def signal(**kwargs):
        observations.append(kwargs)
        return None

    strategy = TopkDropoutStrategy.__new__(TopkDropoutStrategy)
    strategy.level_infra = {"trade_calendar": Calendar()}
    strategy.signal = SimpleNamespace(get_signal=signal)
    decision = strategy.generate_trade_decision()
    assert observations == [{"start_time": dates[2], "end_time": dates[2]}]
    assert decision.get_decision() == []


def test_installed_core_sources_match_the_released_official_implementation():
    _, provenance = baseline.load_official_config()
    evidence = baseline.runtime_evidence(provenance)
    assert evidence["packages"]["pyqlib"] == "0.9.7"
    assert len(evidence["qlib_release_sources"]) == 11
    assert all(row["matches_pinned_release"]
               for row in evidence["qlib_release_sources"].values())
