"""Tests for the algebra, origin matching, and block-bootstrap implementation."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from financial_ts.ramanujan_reservoir import _DAILY_BASES, PERIODS

spec = importlib.util.spec_from_file_location(
    "audit_reservoir_modal", Path(__file__).resolve().parents[1] / "scripts/audit_reservoir_modal.py"
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class ReservoirAuditTests(unittest.TestCase):
    def test_daily_subspaces_are_complete_orthogonal_and_period_correct(self):
        frame = np.column_stack([np.ones(24) / np.sqrt(24), *_DAILY_BASES])
        np.testing.assert_allclose(frame.T @ frame, np.eye(24), atol=1e-12)
        hours = np.arange(24)
        for period, basis in zip(PERIODS, _DAILY_BASES):
            np.testing.assert_allclose(np.roll(basis, period, axis=0), basis, atol=1e-12)
            harmonic = np.cos(2 * np.pi * hours / period)
            np.testing.assert_allclose(basis @ (basis.T @ harmonic), harmonic, atol=1e-12)


    def test_circular_weighting_matches_explicit_paired_resampling(self):
        rng = np.random.default_rng(2)
        y, a, b = rng.normal(size=(3, 11, 72))
        n, block, replicates, seed = len(y), 4, 53, 278
        actual = audit.paired_intervals(a, b, y, block, replicates=replicates, seed=seed)
        starts = np.random.default_rng(seed).integers(n, size=(replicates, 3))
        idx = (starts[:, :, None] + np.arange(block)) % n
        idx = idx.reshape(replicates, -1)[:, :n]
        for h in audit.HORIZONS:
            error_a = np.sqrt(np.mean(((a - y)[idx, :h]) ** 2, axis=(1, 2)))
            error_b = np.sqrt(np.mean(((b - y)[idx, :h]) ** 2, axis=(1, 2)))
            delta = np.quantile(error_a - error_b, [.025, .975])
            gain = np.quantile(100 * (1 - error_a / error_b), [.025, .975])
            np.testing.assert_allclose(actual[str(h)]["candidate_minus_official_rmse_95pct_ci"], delta)
            np.testing.assert_allclose(actual[str(h)]["percent_improvement_95pct_ci"], gain)


    def test_reject_reordered_forecasts_or_modified_targets(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp_path = Path(tmp.name)
        orig = 100 + 8 * np.arange(audit.N_ORIGINS)
        dates = np.datetime64("2005-10-01T00") + orig.astype("timedelta64[h]")
        coords = {"origins": orig, "timestamps": dates}
        with self.assertRaisesRegex(ValueError, "Origin"):
            audit.check_coordinates(dict(coords, origins=orig[::-1]), coords)
        with self.assertRaisesRegex(ValueError, "Timestamps"):
            audit.check_coordinates(dict(coords, timestamps=dates[::-1]), coords)
        target = np.ones((audit.N_ORIGINS, 72, 1), dtype=np.float32)
        record = {"paired": {"test_targets": audit.array_digest(target, "<f4")}}
        path = tmp_path / "targets.npz"
        np.savez(path, target=target, **coords)
        np.testing.assert_equal(audit.canonical_targets(None, path, record, coords), target[..., 0])
        target[0, 0, 0] = 1.01
        np.savez(path, target=target, **coords)
        with self.assertRaisesRegex(ValueError, "target digest"):
            audit.canonical_targets(None, path, record, coords)


if __name__ == "__main__":
    unittest.main()
