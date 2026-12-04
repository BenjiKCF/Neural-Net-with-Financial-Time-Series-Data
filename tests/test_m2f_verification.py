import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pywt")

from financial_ts.m2f_verification import export_numeric_state, independent_metrics  # noqa: E402


def test_safe_weight_export_handles_real_complex_and_integer_state(tmp_path):
    checkpoint = {"model_state_dict": {"weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
                                       "complex_weight": torch.tensor([1 + 2j, 3 + 4j]),
                                       "batches": torch.tensor(17, dtype=torch.int64)}}
    path = tmp_path / "weights.npz"
    result = export_numeric_state(checkpoint, path)
    assert result["format"] == "numpy_npz_allow_pickle_false"
    with np.load(path, allow_pickle=False) as arrays:
        assert set(arrays.files) == {"weight", "complex_weight", "batches"}
        assert arrays["complex_weight"].dtype == np.complex64
        assert arrays["batches"].shape == ()
        np.testing.assert_array_equal(arrays["weight"], checkpoint["model_state_dict"]["weight"].numpy())
    assert export_numeric_state(checkpoint, path)["sha256"] == result["sha256"]
    checkpoint["model_state_dict"]["weight"][0, 0] += 1
    with pytest.raises(ValueError, match="Existing numerical state differs"):
        export_numeric_state(checkpoint, path)


def test_numeric_export_rejects_python_state(tmp_path):
    with pytest.raises(ValueError, match="only tensors"):
        export_numeric_state({"model_state_dict": {"not_a_tensor": object()}}, tmp_path / "weights.npz")


def test_independent_metrics_confirm_prefixes_and_mape_units():
    target = np.ones((2, 72, 1)) * 9
    prediction = target.copy()
    prediction[:, :8] += 2
    observed = independent_metrics(prediction, target)
    assert observed["first8"]["rmse"] == pytest.approx(2)
    assert observed["full72"]["rmse"] == pytest.approx(2 / 3)
    assert observed["first8"]["mape"] == pytest.approx(0.2)
    assert observed["first8"]["mape_percent"] == pytest.approx(20)
    assert observed["selection_original_units_sse"] == pytest.approx(64)
