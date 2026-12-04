"""Actual failure modes in shared-row paper-period feature preparation."""

import json

import numpy as np
import pandas as pd
import pytest
from qlib.data.dataset.processor import RobustZScoreNorm

from financial_ts.paper_financial_data import (
    build_history_index,
    file_sha256,
    fit_robust_scaler,
    write_panel_cache,
)


@pytest.fixture
def panel():
    calendar = pd.bdate_range("2020-01-01", periods=8)
    index = pd.MultiIndex.from_product(
        [calendar, ["AAA", "BBB"]], names=["datetime", "instrument"],
    ).drop((calendar[1], "BBB"))
    frame = pd.DataFrame({
        "factor": np.arange(len(index), dtype=np.float32),
        "market": np.repeat(np.arange(8, dtype=np.float32), 2)[
            np.arange(16) != 3
        ],
    }, index=index)
    frame.loc[(calendar[2], "AAA"), "factor"] = np.nan
    close = pd.Series(1., index=index, dtype=np.float32)
    close.loc[(calendar[3], "BBB")] = np.nan
    frame.loc[(calendar[3], "BBB"), :] = np.float32(1e20)
    labels = pd.Series(np.arange(len(index), dtype=np.float32) / 100, index=index)
    labels.loc[(calendar[5], "AAA")] = np.nan
    contract = {
        "lookback_sessions": 3,
        "nominal_segments": {
            "train": [str(calendar[0].date()), str(calendar[3].date())],
            "valid": [str(calendar[4].date()), str(calendar[5].date())],
            "test": [str(calendar[6].date()), str(calendar[7].date())],
        },
        "partitions": {
            name: {"eligible_dates": days.strftime("%Y-%m-%d").tolist()}
            for name, days in (
                ("train", calendar[:4]), ("valid", calendar[4:6]), ("test", calendar[6:]),
            )
        },
    }
    return frame, labels, close, calendar, contract


def test_scaler_matches_native_qlib_float32_estimator_and_ignores_future(panel):
    frame, _, close, _, contract = panel
    dates = frame.index.get_level_values("datetime")
    mask = np.asarray(dates <= contract["nominal_segments"]["train"][1]) & close.notna().values
    actual = fit_robust_scaler(frame.values, mask)
    native = RobustZScoreNorm(*contract["nominal_segments"]["train"])
    native.fit(frame.loc[close.notna()].copy())
    np.testing.assert_array_equal(actual["median"], native.mean_train)
    np.testing.assert_array_equal(actual["scale"], native.std_train)
    revised = frame.values.copy()
    revised[~mask] = -1e30
    changed = fit_robust_scaler(revised, mask)
    np.testing.assert_array_equal(actual["median"], changed["median"])
    np.testing.assert_array_equal(actual["scale"], changed["scale"])


def test_history_preserves_membership_invalid_close_and_whole_day_holes():
    calendar = pd.bdate_range("2020-01-01", periods=5)
    index = pd.MultiIndex.from_tuples([
        (calendar[0], "A"), (calendar[0], "B"),
        (calendar[1], "A"),
        (calendar[3], "A"), (calendar[3], "B"),
        (calendar[4], "A"), (calendar[4], "B"),
    ], names=["datetime", "instrument"])
    observed = np.array([True, True, True, False, True, True, True])
    history, ids, names = build_history_index(index, calendar, observed, 3)
    np.testing.assert_array_equal(history[5], [0, 0, 6])
    np.testing.assert_array_equal(history[6], [0, 5, 7])
    np.testing.assert_array_equal(history[4], [0, 0, 5])
    assert names == ["A", "B"] and ids[6] == 1


def test_cache_preserves_full_inference_universe_raw_labels_and_padding(panel, tmp_path):
    frame, labels, close, calendar, contract = panel
    out = tmp_path / "cache"
    receipt = write_panel_cache(frame, labels, close, calendar, contract, out)
    features = np.load(out / "features.npy", mmap_mode="r")
    history = np.load(out / "history.npy")
    valid = np.load(out / "valid_indices.npy")
    raw = np.load(out / "labels.npy")
    invalid = frame.index.get_loc((calendar[3], "BBB"))
    assert features.shape == (len(frame) + 1, 2)
    assert history[invalid, -1] == 0
    np.testing.assert_array_equal(features[invalid + 1], np.zeros(2))
    np.testing.assert_array_equal(features[0], np.zeros(2))
    assert len(valid) == 4 and np.isnan(raw[valid]).sum() == 1
    assert receipt["splits"]["valid"]["rows"] == 4
    assert receipt["splits"]["valid"]["finite_labels"] == 3
    assert receipt["splits"]["train"]["invalid_current_bars"] == 1
    missing_factor = frame.index.get_loc((calendar[2], "AAA"))
    assert features[missing_factor + 1, 0] == 0
    assert history[missing_factor, -1] == missing_factor + 1
    assert np.abs(features).max() <= 3
    np.testing.assert_array_equal(np.load(out / "valid_group_offsets.npy"), [0, 2, 4])
    saved = json.loads((out / "manifest.json").read_text())
    assert saved["files"]["features.npy"]["sha256"] == file_sha256(out / "features.npy")


def test_missing_whole_date_aborts_atomically_and_existing_cache_is_untouched(panel, tmp_path):
    frame, labels, close, calendar, contract = panel
    out = tmp_path / "cache"
    broken = frame.index.get_level_values("datetime") != calendar[-1]
    with pytest.raises(ValueError, match="missing whole eligible"):
        write_panel_cache(
            frame.loc[broken], labels.loc[broken], close.loc[broken], calendar, contract, out,
        )
    assert not out.exists()
    assert not list(tmp_path.glob(".cache.*"))
    out.mkdir()
    (out / "existing.txt").write_text("preserve")
    with pytest.raises(FileExistsError):
        write_panel_cache(frame, labels, close, calendar, contract, out)
    assert (out / "existing.txt").read_text() == "preserve"


def test_infinite_or_entirely_missing_training_factor_is_rejected():
    with pytest.raises(ValueError, match="Infinite"):
        fit_robust_scaler(np.array([[1., np.inf], [2., 3.]]), np.array([True, True]))
    with pytest.raises(ValueError, match="no observed training"):
        fit_robust_scaler(np.array([[1., np.nan], [2., np.nan]]), np.array([True, True]))


def test_misaligned_labels_cannot_silently_attach_to_different_stocks(panel, tmp_path):
    frame, labels, close, calendar, contract = panel
    with pytest.raises(ValueError, match="identities must match"):
        write_panel_cache(frame, labels.iloc[::-1], close, calendar, contract, tmp_path / "bad")
