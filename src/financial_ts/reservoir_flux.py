"""Univariate storage forecasting with learned flux and Ramanujan-periodic features.

The discrete storage balance is S[t+h] = S[t] + h * mean_flux[t+1:t+h].
All inputs to the learned flux estimator are historical storage observations.
"""

from math import gcd

# Exact-period decomposition: P. P. Vaidyanathan, IEEE TSP (2014),
# doi:10.1109/TSP.2014.2331617.

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def _matrix(array, width):
    matrix = np.asarray(array, dtype=np.float32)
    if matrix.ndim == 3 and matrix.shape[-1] == 1:
        matrix = matrix[..., 0]
    if matrix.ndim != 2 or matrix.shape[1] != width or not np.isfinite(matrix).all():
        raise ValueError(f"Expected finite (origins, {width}) or (origins, {width}, 1)")
    return matrix


def _features(history, periodic=True):
    """Estimate the current level, multiscale flow and integer-period flow components."""
    diff = np.diff(history, axis=1)
    level = history[:, -1]
    columns = [level, *diff[:, -8:].T]
    for span in (3, 6, 12, 24, 48, 96, 168, 336):
        segment = diff[:, -span:]
        columns.extend(
            (
                segment.mean(axis=1),
                np.mean(np.abs(segment), axis=1),
                segment.std(axis=1),
                level - history[:, -span:].min(axis=1),
                history[:, -span:].max(axis=1) - level,
            )
        )
    if not periodic:
        return np.column_stack(columns).astype(np.float32, copy=False)
    # Orthogonal projections onto the exact-period parts of the 24-hour grid.
    # Each q uses precisely the Fourier bins with denominator q in lowest terms.
    # Four complete daily cycles reduce single-sensor quantization noise.
    folded = diff[:, -96:].reshape(-1, 4, 24).mean(axis=1)
    spectrum = np.fft.rfft(folded, axis=1)
    for period in (6, 8, 12, 24):
        bins = [k for k in range(1, 13) if 24 // gcd(k, 24) == period]
        band = np.zeros_like(spectrum)
        band[:, bins] = spectrum[:, bins]
        wave = np.fft.irfft(band, n=24, axis=1)
        columns.extend([wave[:, 0], wave[:, 1], wave[:, :4].mean(axis=1),
                        wave[:, :8].mean(axis=1), wave.std(axis=1)])
    return np.column_stack(columns).astype(np.float32, copy=False)


class FluxForecaster:
    """Learn a global linear flow and condition its residual on the observed regime.

    The temporal low-rank basis is fitted only to training fluxes. Its mean-flow
    parameterization weights short horizons against the naturally more variable
    long-horizon displacements. The tree ensemble estimates a vector of basis
    coefficients, allowing one split to serve all 72 horizons.
    """

    periodic = True

    def __init__(self, *, min_samples_leaf=8, tree_weight=1.0, n_estimators=48,
                 random_state=1010, n_jobs=2, linear_anchor=0.5, periodic=True):
        self.min_samples_leaf = min_samples_leaf
        self.tree_weight = tree_weight
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.linear_anchor = linear_anchor
        self.periodic = periodic

    def fit(self, x, y):
        history = _matrix(x, 360)
        target = _matrix(y, 72)
        if len(history) != len(target) or not len(history):
            raise ValueError("History and target must have matching nonzero sample counts")
        horizon = np.arange(1, 73, dtype=np.float32)
        flux = (target - history[:, -1:]) / horizon
        self.mean_flux_ = np.mean(flux, axis=0, dtype=np.float64)
        centered = flux.astype(np.float64) - self.mean_flux_
        with threadpool_limits(limits=self.n_jobs):
            _, vectors = np.linalg.eigh(centered.T @ centered)
            self.basis_ = vectors[:, -8:]
            coordinates = centered @ self.basis_
            features = _features(history, self.periodic)
            self.scaler_ = StandardScaler().fit(features)
            scaled = self.scaler_.transform(features)
            self.ridge_ = Ridge(alpha=100.0).fit(scaled, coordinates)
            residual = coordinates - self.linear_anchor * self.ridge_.predict(scaled)
            self.trees_ = ExtraTreesRegressor(
                n_estimators=self.n_estimators,
                min_samples_leaf=self.min_samples_leaf,
                max_features=0.65,
                max_samples=0.8,
                bootstrap=True,
                n_jobs=self.n_jobs,
                random_state=self.random_state,
            ).fit(features, residual)
        return self

    def predict(self, x):
        history = _matrix(x, 360)
        features = _features(history, self.periodic)
        with threadpool_limits(limits=self.n_jobs):
            coordinates = self.linear_anchor * self.ridge_.predict(self.scaler_.transform(features))
            coordinates += self.tree_weight * self.trees_.predict(features)
            flux = self.mean_flux_ + coordinates @ self.basis_.T
        return history[:, -1:] + np.arange(1, 73) * flux
