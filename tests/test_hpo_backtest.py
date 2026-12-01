"""Backtest adapters must preserve forecast selection, missing-label rows and costs."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "backtest_hpo_evidence.py"
SPEC = importlib.util.spec_from_file_location("backtest_hpo_evidence", SCRIPT)
BACKTEST = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BACKTEST)


@pytest.fixture
def study(tmp_path):
    from financial_ts.hpo import _score
    from financial_ts.workflow import LABEL

    root = tmp_path / "study"
    root.mkdir()
    dates = pd.bdate_range("2026-01-05", periods=4)
    index = pd.MultiIndex.from_product(
        [dates, ["SH000001", "SZ000002", "NA"]], names=["datetime", "instrument"]
    )
    labels = np.tile([-0.01, 0.02, 0.03], len(dates)).astype(float)
    labels[-1] = np.nan
    models = {"selected": [0.2, 0.1, 0.3], "incumbent": [0.1, 0.3, 0.2]}
    period = [str(dates[0].date()), str(dates[-1].date())]
    protocol = {
        "identity_sha256": "fixture-identity",
        "label": LABEL,
        "provider": {"sha256": "fixture-provider", "file_count": 1, "bytes": 100},
        "config": {"name": "fixture", "release": "2026-11-26"},
        "folds": [{"segments": {"test": period}}],
    }
    lock = {
        "selected": "selected",
        "test_used_for_selection": False,
        "protocol_sha256": protocol["identity_sha256"],
        "candidates": {name: {"architecture": "transformer"} for name in models},
    }
    for name, value in (("protocol.json", protocol), ("selection_lock.json", lock)):
        (root / name).write_text(json.dumps(value))
    result = {
        "status": "completed",
        "selected": "selected",
        "selection_lock_sha256": BACKTEST.sha256(root / "selection_lock.json"),
        "test_period": period,
        "test": {},
    }
    for name, raw in models.items():
        frame = pd.DataFrame({"score": np.tile(raw, len(dates)), "label": labels}, index=index)
        result["test"][name] = _score(frame.score, frame.label)[0]
        frame.to_csv(root / f"test-{name}.csv.gz")
    (root / "result.json").write_text(json.dumps(result))
    return root


def test_adapter_preserves_missing_label_predictions_and_original_selection(study, tmp_path):
    data = BACKTEST.load_study(study)
    assert data["candidates"] == ["selected", "incumbent"]
    source = BACKTEST.prepare_replay_source(data, "selected", tmp_path / "forecast")
    assert BACKTEST.sha256(source / "predictions.csv.gz") == BACKTEST.sha256(
        study / "test-selected.csv.gz"
    )
    forecast = BACKTEST.predictions(source / "predictions.csv.gz")
    assert len(forecast) == 12 and forecast.label.isna().sum() == 1
    assert "NA" in forecast.index.get_level_values("instrument")
    run = BACKTEST.read_json(source / "run.json")
    assert run["validation_selected"] is True
    config = BACKTEST.read_json(source / "resolved_config.json")
    assert config["backtest"]["open_cost"] == 0.0005
    assert config["backtest"]["close_cost"] == 0.0015


def test_backtest_rejects_selection_made_on_test(study):
    lock = BACKTEST.read_json(study / "selection_lock.json")
    lock["test_used_for_selection"] = True
    (study / "selection_lock.json").write_text(json.dumps(lock))
    with pytest.raises(ValueError, match="validation before test"):
        BACKTEST.load_study(study)


def test_backtest_requires_locked_evaluated_control(study):
    with pytest.raises(ValueError, match="already evaluated locked forecast"):
        BACKTEST.load_study(study, ["unseen-candidate"])


def test_backtest_rejects_changed_forecast_values(study):
    frame = BACKTEST.predictions(study / "test-selected.csv.gz")
    frame["score"] *= -1
    frame.to_csv(study / "test-selected.csv.gz")
    with pytest.raises(ValueError, match="does not reproduce"):
        BACKTEST.load_study(study)


def test_drawdown_includes_initial_capital_and_is_compounded():
    assert BACKTEST.compounded_drawdown([-0.10, 0.05]) == pytest.approx(-0.10)
    assert BACKTEST.compounded_drawdown([0.10, -0.10, -0.10]) == pytest.approx(-0.19)
    with pytest.raises(ValueError, match="positive NAV"):
        BACKTEST.compounded_drawdown([-1.0])
