import hashlib
import random

import numpy as np
import pytest

from financial_ts.hydrology_protocol import (
    HORIZON,
    INPUT_LEN,
    PROTOCOL_VERSION,
    TEST_END_EXCLUSIVE,
    TEST_START,
    TRAIN_END_EXCLUSIVE,
    TRAIN_START,
    PreparedHydrology,
    load_prepared,
    released_test_origins,
    released_validation_origins,
    rolling_metrics,
    save_prepared,
    verify_archive,
    window_disjoint_sensitivity,
)


def fixture_prepared():
    values = np.arange(2200, dtype=np.float64)
    timestamps = TRAIN_START + np.arange(2200).astype("timedelta64[h]")
    return PreparedHydrology(
        values, timestamps, np.array([400, 1000, 1600]), np.array([800]),
        np.array([1900, 1908]), np.array([0, 1, 0], dtype=np.int8), 10.0, 2.0,
        {"protocol_version": PROTOCOL_VERSION, "sensor": "test", "profile": "test",
         "train_pool_rows": 1800},
    )


def test_exact_released_validation_roster_and_no_global_rng_mutation():
    # The independent golden hash pins all 60 indices and their draw order.
    pool_length = int((TRAIN_END_EXCLUSIVE - TRAIN_START) / np.timedelta64(1, "h"))
    assert pool_length == 236664
    random.seed(891)
    state = random.getstate()
    origins = released_validation_origins(pool_length)
    assert random.getstate() == state
    assert len(origins) == 60
    assert hashlib.sha256(origins.astype("<i8").tobytes()).hexdigest() == (
        "77aa09f09d508c1939a76e50de42988be881bdbd58b1f86096db3886f61542b3")
    assert origins.min() >= INPUT_LEN + HORIZON
    assert origins.max() + HORIZON < pool_length


def test_released_test_endpoint_is_preserved_not_silently_extended():
    begin = int((TEST_START - TRAIN_START) / np.timedelta64(1, "h"))
    end = int((TEST_END_EXCLUSIVE - TRAIN_START) / np.timedelta64(1, "h"))
    origins = released_test_origins(begin, end)
    assert len(origins) == 1086
    assert TRAIN_START + np.timedelta64(int(origins[0]), "h") == TEST_START
    assert TRAIN_START + np.timedelta64(int(origins[-1]), "h") == np.datetime64(
        "2019-06-27T16:30:00")
    # This extra origin could fit, but the public release's range omits it.
    assert origins[-1] + 8 + HORIZON == end


def test_windows_are_history_only_and_scaler_round_trips():
    prepared = fixture_prepared()
    x, y = prepared.windows("train", [0, 2])
    assert x.shape == (2, 360, 1)
    assert y.shape == (2, 72, 1)
    assert x.dtype == y.dtype == np.float32
    np.testing.assert_allclose(prepared.inverse_transform(x[:, -1, 0]), [399, 1599])
    np.testing.assert_allclose(prepared.inverse_transform(y[:, 0, 0]), [400, 1600])
    np.testing.assert_allclose(prepared.inverse_transform(y[:, -1, 0]), [471, 1671])
    original_x, _ = prepared.windows("test", [0])
    prepared.values[1900:] += 100000  # Future targets must not enter model input.
    perturbed_x, _ = prepared.windows("test", [0])
    np.testing.assert_array_equal(original_x, perturbed_x)


def test_sensitivity_purges_full_windows_and_excludes_validation_scaling():
    original = fixture_prepared()
    sensitivity = window_disjoint_sensitivity(original)
    np.testing.assert_array_equal(original.train_origins, [400, 1000, 1600])
    np.testing.assert_array_equal(sensitivity.train_origins, [1600])
    assert sensitivity.metadata["profile"] == "window_disjoint_sensitivity"
    assert sensitivity.metadata["sensitivity_purged_training_windows"] == 2
    assert sensitivity.metadata["scaler_count"] == 1800 - 432
    original.values[800 - 360:800 + 72] += 99999
    perturbed = window_disjoint_sensitivity(original)
    assert perturbed.scaler_mean == sensitivity.scaler_mean
    assert perturbed.scaler_std == sensitivity.scaler_std


def test_metrics_use_prefix_not_only_last_horizon_point():
    target = np.ones((2, 72, 1)) * 9
    prediction = target.copy()
    prediction[:, :8] += 2
    first8 = rolling_metrics(prediction, target, 8)
    full72 = rolling_metrics(prediction, target, 72)
    assert first8["rmse"] == pytest.approx(2)
    assert first8["mape_percent"] == pytest.approx(20)
    assert full72["rmse"] == pytest.approx(2 / 3)
    assert full72["mape_percent"] == pytest.approx(20 / 9)


def test_prepared_round_trip_hash_check_and_fail_closed_inputs(tmp_path):
    path = tmp_path / "reservoir.npz"
    artifact = save_prepared(fixture_prepared(), path)
    loaded = load_prepared(path, expected_sha256=artifact["sha256"])
    np.testing.assert_array_equal(loaded.train_origins, [400, 1000, 1600])
    assert loaded.target_sensor == "test"
    with pytest.raises(FileExistsError):
        save_prepared(loaded, path)
    with pytest.raises(ValueError, match="hash mismatch"):
        load_prepared(path, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="pinned release"):
        verify_archive(path)
    loaded.test_origins = np.array([-1])
    invalid = tmp_path / "invalid.npz"
    save_prepared(loaded, invalid)
    with pytest.raises(ValueError, match="Invalid prepared test origins"):
        load_prepared(invalid)


def test_invalid_metrics_are_rejected():
    with pytest.raises(ValueError, match="first 8 or 72"):
        rolling_metrics(np.ones((1, 72)), np.ones((1, 72)), 24)
    with pytest.raises(ValueError, match="Nonfinite"):
        rolling_metrics(np.full((1, 72), np.nan), np.ones((1, 72)), 72)
