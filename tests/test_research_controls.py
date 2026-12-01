"""Regression coverage for Qlib flat-group selection and input qualification."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


def module(name):
    path = Path(__file__).parents[1] / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def test_control_flat_group_fetch():
    m = module("run_matched_qlib_controls")
    idx = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2026-01-05"), "SH600000"), (pd.Timestamp("2026-01-05"), "SH600001")],
        names=["datetime", "instrument"],
    )
    features = pd.DataFrame({"factor": [1., 2.]}, index=idx)
    labels = pd.DataFrame({"LABEL0": [0.01, 0.02]}, index=idx)

    def fetch(segment, *, col_set, data_key):
        assert (col_set, data_key) in (("feature", "infer"), ("label", "learn"))
        return {"feature": features, "label": labels}[col_set]

    dataset = SimpleNamespace(segments={"train": ["2026-01-05", "2026-01-05"]},
                              handler=SimpleNamespace(fetch=fetch))
    frame = m.frame(dataset, "train", True)
    pd.testing.assert_frame_equal(frame["feature"], features)
    pd.testing.assert_frame_equal(frame["label"], labels)
    pd.testing.assert_frame_equal(m.frame(dataset, "train", False), features)
    labels = labels.iloc[::-1].iloc[:1]
    aligned = m.frame(dataset, "train", True)
    pd.testing.assert_frame_equal(aligned["feature"], features.reindex(labels.index))
    labels.index = pd.MultiIndex.from_tuples([(pd.Timestamp("2026-01-05"), "MISSING")], names=idx.names)
    with pytest.raises(ValueError, match="matching feature endpoints"):
        m.frame(dataset, "train", True)


def test_native_binary_coverage(tmp_path):
    m = module("qualify_alpha158_context")
    path = tmp_path / "close.day.bin"
    np.asarray([1, 2, np.nan, 4], dtype="<f4").tofile(path)
    np.testing.assert_equal(m.observed(path, 5), [np.nan, 2, np.nan, 4, np.nan])
    assert np.isnan(m.observed(tmp_path / "absent.day.bin", 5)).all()
    with pytest.raises(ValueError, match="range"):
        m.observed(path, 3)


def test_membership_intervals_deduplicated(tmp_path):
    m = module("qualify_alpha158_context")
    (tmp_path / "instruments").mkdir()
    (tmp_path / "instruments/csi300.txt").write_text(
        "SH600000\t2026-01-05\t2026-01-06\nSH600000\t2026-01-06\t2026-01-07\n"
    )
    masks, scope = m.membership(tmp_path, pd.date_range("2026-01-05", periods=4),
                                "2026-01-05", "2026-01-07")
    assert scope.sum() == masks["sh600000"].sum() == 3


def test_real_shared_handler_learning_roster():
    from test_shared_panel import _datasets

    native, shared = _datasets()
    m = module("run_matched_qlib_controls")
    for segment in ("train", "valid"):
        actual = m.frame(shared, segment, True)
        expected_features = native.handler.fetch(native.segments[segment], col_set="feature",
                                                 data_key="learn")
        expected_labels = native.handler.fetch(native.segments[segment], col_set="label",
                                               data_key="learn")
        pd.testing.assert_frame_equal(actual["feature"], expected_features)
        pd.testing.assert_frame_equal(actual["label"], expected_labels)


def test_panel_json_undefined_correlations_are_null(tmp_path):
    import json

    m = module("run_panel_five_day")
    path = tmp_path / "result.json"
    m.save(path, {"zero_return": {"ic": float("nan"), "rank_ic": np.float64("nan"),
                                 "rmse": 0.058}})
    assert json.loads(path.read_text()) == {
        "zero_return": {"ic": None, "rank_ic": None, "rmse": 0.058}
    }


def test_native_label_name_survives_actual_control_fit_and_score():
    from sklearn.linear_model import Ridge
    import lightgbm as lgb

    m = module("run_matched_qlib_controls")
    rng = np.random.default_rng(42)
    idx = pd.MultiIndex.from_product(
        [pd.bdate_range("2026-01-05", periods=8), [f"S{i:03d}" for i in range(40)]],
        names=["datetime", "instrument"],
    )
    features = pd.DataFrame(rng.normal(size=(len(idx), 3)), index=idx,
                            columns=["x", "y", "z"])
    labels = pd.DataFrame({"LABEL0": features.x * 0.02 + features.y * 0.01},
                          index=idx)
    dataset = SimpleNamespace(segments={"train": slice(None, idx[199]),
                                       "valid": slice(idx[200], None)},
                              handler=SimpleNamespace(fetch=lambda segment, **kw:
                                  {"feature": features, "label": labels}[kw["col_set"]].loc[segment]))
    x, y = m.supervised_xy(m.frame(dataset, "train", True))
    vx, vy = m.supervised_xy(m.frame(dataset, "valid", True))
    assert y.name == vy.name == "label"
    models = [Ridge(alpha=1), lgb.LGBMRegressor(n_estimators=8, n_jobs=1,
                                               verbosity=-1, min_child_samples=5)]
    for model in models:
        model.fit(x, y)
        metrics, daily, joined = m._score(pd.Series(model.predict(vx), index=vx.index), vy)
        assert joined.columns.tolist() == ["score", "label"]
        assert joined.index.equals(vx.index)
        assert np.isfinite(metrics["rank_ic"])
        assert np.isfinite(metrics["rmse"])
        assert len(daily) == 3
