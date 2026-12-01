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
        assert col_set in ("feature", "label")
        return {"feature": features, "label": labels}[col_set]

    dataset = SimpleNamespace(segments={"train": ["2026-01-05", "2026-01-05"]},
                              handler=SimpleNamespace(fetch=fetch))
    frame = m.frame(dataset, "train", True)
    pd.testing.assert_frame_equal(frame["feature"], features)
    pd.testing.assert_frame_equal(frame["label"], labels)
    pd.testing.assert_frame_equal(m.frame(dataset, "train", False), features)
    labels = labels.iloc[::-1]
    with pytest.raises(ValueError, match="ordered endpoints"):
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
