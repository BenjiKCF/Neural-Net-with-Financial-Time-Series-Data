"""Observed-session chronology and raw multi-horizon Qlib target integrity."""

import copy
import json

import numpy as np
import pandas as pd
import pytest

from financial_ts.part4_data import (
    HORIZONS,
    LABEL_COLUMNS,
    LABEL_EXPRESSIONS,
    MAX_LABEL_ENDPOINT,
    build_part4_task,
    make_part4_folds,
    prepare_part4_dataset,
)


def _config(calendar, **changes):
    result = {
        "train_sessions": 40,
        "valid_sessions": 10,
        "test_sessions": 15,
        "validation_folds": 2,
        "warmup_sessions": 64,
        "sequence_length": 32,
        "test_end_requested": calendar[-1].strftime("%Y-%m-%d"),
    }
    return result | changes


def _irregular_calendar():
    # The supplied observations, not weekday arithmetic, define every offset.
    return pd.date_range("2025-01-03", periods=450).delete(
        [i for i in range(450) if i % 9 in {1, 3, 4}]
    )


def test_every_arm_and_fold_shares_observed_dates_and_longest_label_purge():
    calendar = _irregular_calendar()
    config = _config(calendar)
    folds = make_part4_folds(calendar, config)
    assert len(folds) == 2
    assert [fold["id"] for fold in folds] == ["fold-0", "fold-1"]
    assert folds[0]["segments"]["test"] == folds[1]["segments"]["test"]
    assert folds[0]["segments"]["valid"][1] < folds[1]["segments"]["valid"][0]
    for fold in folds:
        positions = {
            name: calendar.get_indexer(pd.to_datetime(bounds))
            for name, bounds in fold["segments"].items()
        }
        for left, right in (("train", "valid"), ("valid", "test")):
            assert positions[left][1] + MAX_LABEL_ENDPOINT < positions[right][0]
        assert positions["train"][1] + MAX_LABEL_ENDPOINT + 1 == positions["valid"][0]
        for name in ("train", "valid", "test"):
            assert positions[name][1] - positions[name][0] + 1 == config[f"{name}_sessions"]
        assert calendar.get_loc(pd.Timestamp(fold["data_start"])) == (
            positions["train"][0] - config["warmup_sessions"]
        )
        assert (
            pd.Timestamp(fold["tuning_data_end"])
            == calendar[positions["valid"][1] + MAX_LABEL_ENDPOINT]
        )
        assert pd.Timestamp(fold["tuning_data_end"]) < pd.Timestamp(fold["segments"]["test"][0])
        assert fold["evaluation_data_end"] == calendar[-1].strftime("%Y-%m-%d")
        assert fold["horizons"] == [1, 5, 10]
        assert fold["purge_sessions"] == 11


def test_frozen_november26_provider_cannot_label_november23_ten_day_forecast():
    # Spell out the relevant actual session positions; no business-day offset
    # can accidentally turn the future calendar into observed closes.
    tail = pd.to_datetime(
        [
            "2026-11-09",
            "2026-11-10",
            "2026-11-11",
            "2026-11-12",
            "2026-11-13",
            "2026-11-16",
            "2026-11-17",
            "2026-11-18",
            "2026-11-19",
            "2026-11-20",
            "2026-11-23",
            "2026-11-24",
            "2026-11-25",
            "2026-11-26",
        ]
    )
    calendar = pd.date_range("2025-09-01", "2026-11-06").append(tail)
    config = _config(
        calendar,
        train_sessions=120,
        valid_sessions=20,
        test_sessions=40,
        test_end_requested="2026-11-23",
    )
    fold = make_part4_folds(calendar, config)[-1]
    assert fold["test_end_requested"] == "2026-11-23"
    assert fold["test_end_resolved"] == "2026-11-11"
    assert fold["evaluation_data_end"] == "2026-11-26"
    adjustment = fold["test_end_adjustment"]
    assert adjustment["adjusted"] is True
    assert adjustment["latest_fully_observed_signal_date"] == "2026-11-11"
    assert adjustment["reason"] == "insufficient_future_observed_sessions_for_10d_target"


def test_earlier_supported_request_remains_exact_and_off_calendar_request_is_recorded():
    calendar = _irregular_calendar()
    requested = calendar[-20].strftime("%Y-%m-%d")
    fold = make_part4_folds(calendar, _config(calendar, test_end_requested=requested))[-1]
    assert fold["test_end_resolved"] == requested
    assert fold["test_end_adjustment"]["adjusted"] is False
    assert fold["test_end_adjustment"]["reason"] == "requested_date_has_complete_horizon_coverage"
    for i in range(len(calendar) - 30, len(calendar) - 20):
        if (calendar[i + 1] - calendar[i]).days > 1:
            requested = (calendar[i] + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            break
    else:
        pytest.fail("Fixture needs a missing observed date")
    fold = make_part4_folds(calendar, _config(calendar, test_end_requested=requested))[-1]
    assert fold["test_end_resolved"] == calendar[i].strftime("%Y-%m-%d")
    assert fold["test_end_adjustment"]["reason"] == "requested_date_not_an_observed_session"


@pytest.mark.parametrize(
    "calendar",
    [
        [],
        ["2026-01-02", "2026-01-01"],
        ["2026-01-02", "2026-01-02"],
        ["2026-01-02", pd.NaT],
        pd.date_range("2026-01-01", periods=20, tz="UTC"),
        pd.date_range("2026-01-01 01:00", periods=20),
    ],
)
def test_non_observed_daily_calendars_rejected(calendar):
    config = _config(_irregular_calendar())
    with pytest.raises(ValueError, match="calendar|daily"):
        make_part4_folds(calendar, config)


@pytest.mark.parametrize(
    "changes",
    [
        {"train_sessions": 0},
        {"validation_folds": True},
        {"warmup_sessions": -1},
        {"test_end_requested": "2026/01/01"},
        {"test_end_requested": "2026-01-01T12:00:00"},
        {"test_end_requested": None},
        {"test_end_requested": "2000-01-01"},
        {"train_sessions": 1000},
    ],
)
def test_invalid_sizes_dates_and_insufficient_history_rejected(changes):
    calendar = _irregular_calendar()
    with pytest.raises(ValueError):
        make_part4_folds(calendar, _config(calendar, **changes))


def test_calendar_without_horizon_coverage_rejected():
    calendar = pd.to_datetime(["2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26"])
    with pytest.raises(ValueError, match="eleven-session"):
        make_part4_folds(calendar, _config(calendar))


def test_task_uses_training_only_factor_processing_and_preserves_all_raw_targets():
    calendar = _irregular_calendar()
    config = _config(calendar)
    fold = make_part4_folds(calendar, config)[-1]
    task = build_part4_task(calendar, fold, config)
    dataset = task["dataset"]
    assert dataset["class"] == "SharedTSDatasetH"
    assert dataset["kwargs"]["step_len"] == 32
    assert set(dataset["kwargs"]["segments"]) == {"train", "valid"}
    handler = dataset["kwargs"]["handler"]["kwargs"]
    assert (handler["fit_start_time"], handler["fit_end_time"]) == fold["segments"]["train"]
    assert handler["end_time"] == fold["tuning_data_end"]
    assert handler["learn_processors"] == []
    assert [item["class"] for item in handler["infer_processors"]] == [
        "FiniteFeatures",
        "RobustZScoreNorm",
        "Fillna",
    ]
    for item in handler["infer_processors"][1:]:
        assert item["kwargs"]["fields_group"] == "feature"
    assert handler["label"] == (
        [
            "Ref($close, -2) / Ref($close, -1) - 1",
            "Ref($close, -6) / Ref($close, -1) - 1",
            "Ref($close, -11) / Ref($close, -1) - 1",
        ],
        ["return_1d", "return_5d", "return_10d"],
    )
    evaluation = build_part4_task(calendar, fold, config, evaluation=True)["dataset"]["kwargs"]
    assert set(evaluation["segments"]) == {"train", "valid", "test"}
    assert evaluation["handler"]["kwargs"]["end_time"] == fold["evaluation_data_end"]
    # Inspection and evaluation construction must not mutate the sealed fold.
    assert fold == make_part4_folds(calendar, config)[-1]


def test_tampered_fold_boundaries_cannot_open_test_during_tuning():
    calendar = _irregular_calendar()
    config = _config(calendar)
    original = make_part4_folds(calendar, config)[-1]
    fold = copy.deepcopy(original)
    fold["tuning_data_end"] = fold["segments"]["test"][0]
    with pytest.raises(ValueError, match="endpoint"):
        build_part4_task(calendar, fold, config)
    fold = copy.deepcopy(original)
    fold["segments"]["valid"] = (
        fold["segments"]["valid"][0],
        calendar[calendar.get_loc(pd.Timestamp(fold["segments"]["test"][0])) - 3].strftime(
            "%Y-%m-%d"
        ),
    )
    with pytest.raises(ValueError, match="overlap"):
        build_part4_task(calendar, fold, config)


@pytest.mark.integration
def test_native_qlib_label_algebra_and_partial_horizon_masks_preserve_factor_history(tmp_path):
    from qlib.data.dataset.handler import DataHandlerLP

    from financial_ts.data import import_csv

    calendar = pd.date_range("2025-01-02", periods=280)
    config = _config(calendar, instruments="all", output_dir=str(tmp_path / "study"))
    fold = make_part4_folds(calendar, config)[-1]
    first_valid = calendar.get_loc(pd.Timestamp(fold["segments"]["valid"][0]))
    missing_close_position = first_valid + 11
    rows = []
    for symbol, offset in (("AAA", 0.0), ("BBB", 25.0)):
        for i, date in enumerate(calendar):
            if symbol == "BBB" and i == missing_close_position:
                continue
            close = 100.0 + offset + i + 0.01 * i * i
            rows.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "symbol": symbol,
                    "open": close,
                    "close": close,
                    "high": 1.01 * close,
                    "low": 0.99 * close,
                    "volume": 1000.0 + i,
                }
            )
    source = tmp_path / "prices.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    provider = tmp_path / "provider"
    import_csv(source, provider)
    dataset, task = prepare_part4_dataset(provider, fold, config)
    assert dataset.part4_label_horizons == HORIZONS
    assert dataset.part4_label_columns == LABEL_COLUMNS
    assert task["targets"]["expressions"] == list(LABEL_EXPRESSIONS)
    assert set(dataset.segments) == {"train", "valid"}
    labels = dataset.handler.fetch(
        slice(*fold["segments"]["valid"]),
        col_set="label",
        data_key=DataHandlerLP.DK_I,
    )
    assert tuple(labels.columns) == LABEL_COLUMNS
    signal = calendar[first_valid]
    for horizon, column in zip(HORIZONS, LABEL_COLUMNS):
        entry = np.float32(100.0 + (first_valid + 1) + 0.01 * (first_valid + 1) ** 2)
        exit_position = first_valid + horizon + 1
        exit_price = np.float32(100.0 + exit_position + 0.01 * exit_position**2)
        expected = exit_price / entry - 1
        assert labels.loc[(signal, "AAA"), column] == pytest.approx(expected, abs=2e-7)
    assert np.isfinite(labels.loc[(signal, "BBB"), "return_1d"])
    assert np.isnan(labels.loc[(signal, "BBB"), "return_10d"])
    learning = dataset.handler.fetch(
        slice(*fold["segments"]["valid"]),
        col_set="label",
        data_key=DataHandlerLP.DK_L,
    )
    pd.testing.assert_frame_equal(labels, learning)
    features = dataset.prepare("valid", col_set="feature", data_key=DataHandlerLP.DK_I)
    assert (signal, "BBB") in features.get_index()
    next_row = features.get_index().get_loc((calendar[first_valid + 1], "BBB"))
    assert np.isfinite(features[next_row][-2]).all()
    assert features[next_row].shape == (32, 157)


def test_provider_future_calendar_rejected_before_qlib_initialization(tmp_path):
    calendar = _irregular_calendar()
    config = _config(calendar)
    fold = make_part4_folds(calendar, config)[-1]
    provider = tmp_path / "provider"
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars/day.txt").write_text("\n".join(calendar.strftime("%Y-%m-%d")) + "\n")
    (provider / "metadata.json").write_text(
        json.dumps(
            {
                "target_trade_date": calendar[-2].strftime("%Y-%m-%d"),
            }
        )
    )
    with pytest.raises(ValueError, match="unobserved future"):
        prepare_part4_dataset(provider, fold, config)
