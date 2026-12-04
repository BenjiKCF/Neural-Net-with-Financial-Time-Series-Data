import numpy as np

from financial_ts.reservoir_bootstrap import synchronized_rmse_ratios


def test_constant_error_ratio_has_point_interval():
    rng = np.random.default_rng(10)
    truth = rng.normal(size=(5, 100, 72))
    residual = rng.uniform(.1, 1.0, size=truth.shape)
    results = synchronized_rmse_ratios(truth + residual, truth + residual * 2, truth, 21, replicates=200)
    for row in results.values():
        assert np.isclose(row["geometric_rmse_ratio"], .5)
        assert np.allclose(row["geometric_rmse_ratio_95pct_ci"], [.5, .5])


def test_inverse_site_pairs_share_calendar_draws():
    # Complementary site gains exactly cancel in every jointly sampled block.
    observed = np.zeros((2, 80, 72))
    ar = np.repeat(np.linspace(1, 20, 80)[:, None], 72, axis=1)
    br = np.repeat(np.linspace(20, 1, 80)[:, None], 72, axis=1)
    forecast = np.stack((ar, br))
    reference = np.stack((br, ar))
    results = synchronized_rmse_ratios(forecast, reference, observed, 13, replicates=500)
    for row in results.values():
        assert np.allclose(row["geometric_rmse_ratio_95pct_ci"], [1, 1])
