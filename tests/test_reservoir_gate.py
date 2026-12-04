"""Trajectory mixing preserves constants and the per-lead expert bounds."""

import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is an optional neural dependency")
class TestReservoirGate(unittest.TestCase):
    def test_constant_histories_and_anchor_bounds(self):
        from financial_ts.reservoir_gate import ReservoirGate, _paths

        constant = np.full((20, 360), 8, dtype=np.float32)
        y = np.full((20, 72), 8, dtype=np.float32)
        gate = ReservoirGate(seed=0, epochs=1).fit(constant, y)
        np.testing.assert_array_equal(gate.predict(constant), y)
        x = np.random.default_rng(187).normal(size=(20, 360)).astype(np.float32)
        design, amplitudes, periodic, last = gate._inputs(x)
        with torch.no_grad():
            residual = gate.model_(design, amplitudes, periodic).numpy()
        candidates = np.concatenate(
            (amplitudes.numpy()[:, :, None] * _paths()[None, :, :], periodic.numpy()[:, None, :]),
            axis=1,
        )
        self.assertTrue(np.all(candidates.min(1) - 1e-5 <= residual))
        self.assertTrue(np.all(residual <= candidates.max(1) + 1e-5))
        np.testing.assert_allclose(gate.predict(x), last[:, None] + residual)


if __name__ == "__main__":
    unittest.main()
