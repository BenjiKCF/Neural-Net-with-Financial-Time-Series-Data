"""Direct multihorizon ridge network for a 360-hour reservoir history.

The level branch projects recent changes and gated secant slopes onto the
future trajectory. The seasonal branch represents 24-hour phase profiles
in the Ramanujan subspaces for the divisors of 24. At each period it gates
the recent coefficients by their agreement with earlier cycles.
See P. P. Vaidyanathan, IEEE TSP 62(16), 2014, doi:10.1109/TSP.2014.2331617.
Only the input window is used to construct forecast features.
"""

from math import gcd

import numpy as np
from scipy.linalg import solve


# Fixed before evaluation. Each full model has a matched ablation obtained
# with seasonal=False and identical ridge strength and local features.
RAMANUJAN_CONFIGS = {
    "ramanujan_ridge_light": {"ridge": 0.001, "seasonal": True},
    "ramanujan_ridge_medium": {"ridge": 0.01, "seasonal": True},
    "ramanujan_ridge_strong": {"ridge": 0.05, "seasonal": True},
}
LAGS = (1, 2, 3, 4, 6, 8, 12, 18, 24, 36, 48, 72, 120, 168, 240, 359)
PERIODS = (2, 3, 4, 6, 8, 12, 24)


def _daily_bases():
    """Real orthonormal Fourier bases grouped by exact period on 24 hours."""
    time = np.arange(24)
    bases = []
    for period in PERIODS:
        columns = []
        for k in range(1, period // 2 + 1):
            if gcd(k, period) != 1:
                continue
            phase = 2 * np.pi * k * time / period
            columns.append(np.cos(phase))
            if 2 * k != period:
                columns.append(np.sin(phase))
        matrix = np.column_stack(columns)
        bases.append(matrix / np.linalg.norm(matrix, axis=0))
    return bases


_DAILY_BASES = _daily_bases()


def _phase_profile(days):
    """Average by hour and remove leakage from a linear trend in the window."""
    day_levels = days.mean(axis=2)
    hourly_slope = (day_levels[:, -1] - day_levels[:, 0]) / (24 * (days.shape[1] - 1))
    profile = days.mean(axis=1)
    return profile - profile.mean(axis=1, keepdims=True) - hourly_slope[:, None] * (np.arange(24) - 11.5)


def _features(x, seasonal, level_center, level_scale, activity_floor):
    n = len(x)
    last = x[:, -1]
    lags = np.asarray(LAGS)
    changes = last[:, None] - x[:, -1 - lags]
    velocities = changes / lags
    level = (last - level_center) / level_scale
    diff = np.diff(x[:, -169:], axis=1)
    direction = []
    variation = []
    for w in (4, 12, 24, 72, 168):
        travel = np.abs(diff[:, -w:]).sum(axis=1)
        direction.append((last - x[:, -1-w]) / (travel + activity_floor))
        variation.append(travel / w)
    # Include delayed slopes so that plateaus, pulses, and unbroken trends
    # with the same last-hour change can produce different trajectories.
    block = x.reshape(n, 15, 24).mean(axis=2)
    day_change = np.diff(block[:, -8:], axis=1)
    halfdays = x[:, -72:].reshape(n, 6, 12).mean(axis=2)
    local = np.column_stack([changes, day_change, np.diff(halfdays, axis=1)])
    features = [local, np.column_stack(variation), level[:, None]]
    # Products with soft direction/level gates are a piecewise-smooth
    # multiscale readout. They remain bounded multiples of observed slopes.
    key = velocities[:, [0, 2, 4, 5, 6, 8, 10, 11, 13]]
    for gate in direction + [np.tanh(level), np.tanh(2*level)]:
        features.append(key * gate[:, None])
    variation = np.column_stack(variation)
    burst = (variation[:, 0] - variation[:, 2]) / (
        variation[:, 0] + variation[:, 2] + activity_floor
    )
    accel = velocities[:, 2] - velocities[:, 8]
    reversal = accel / (np.abs(velocities[:, 2]) + np.abs(velocities[:, 8]) + activity_floor)
    features.extend((key * burst[:, None], key * reversal[:, None]))

    if seasonal:
        days = x.reshape(n, 15, 24)
        earlier = _phase_profile(days[:, :-3])
        recent = _phase_profile(days[:, -3:])
        for basis in _DAILY_BASES:
            past = earlier @ basis
            now = recent @ basis
            # Direction and amplitude agreement, bounded in [-1,1].
            agreement = 2 * np.sum(past * now, axis=1) / (
                np.sum(past*past + now*now, axis=1) + activity_floor**2
            )
            features.extend((past, now, now * agreement[:, None]))
    return np.column_stack(features)


class RamanujanReservoir:
    """Deterministic CPU forecaster. x is (origins, 360), y is (origins, H)."""

    def __init__(self, ridge=0.01, seasonal=True):
        if not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("ridge must be a positive finite number")
        self.ridge = float(ridge)
        self.seasonal = seasonal

    @staticmethod
    def _history(x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 360 or not np.isfinite(x).all():
            raise ValueError("x must be a finite (origins, 360) matrix")
        return x

    def _transform(self, x):
        return _features(x, self.seasonal, self.level_center_, self.level_scale_, self.activity_floor_)

    def fit(self, x, y):
        x = self._history(x)
        y = np.asarray(y, dtype=np.float64)
        if not len(x) or y.ndim != 2 or y.shape[0] != len(x) or not y.shape[1] or not np.isfinite(y).all():
            raise ValueError("y must hold finite forecast targets for all training histories")
        last = x[:, -1]
        self.level_center_ = np.median(last)
        q1, q3 = np.percentile(last, [25, 75])
        self.level_scale_ = max(q3 - q1, np.std(last) * .05, np.finfo(float).eps)
        hourly_change = np.abs(x[:, -1] - x[:, -2])
        self.activity_floor_ = max(np.median(hourly_change), np.mean(hourly_change) * .05,
                                   self.level_scale_ * 1e-8)
        design = np.concatenate([self._transform(x[i:i+2048]) for i in range(0, len(x), 2048)])
        self.center_ = design.mean(axis=0)
        self.scale_ = design.std(axis=0)
        self.scale_[self.scale_ < 1e-12] = 1
        design -= self.center_
        design /= self.scale_
        residual = y - last[:, None]
        self.intercept_ = residual.mean(axis=0)
        residual -= self.intercept_
        gram = design.T @ design
        gram.flat[::len(gram)+1] += self.ridge * len(x)
        self.coef_ = solve(gram, design.T @ residual, assume_a="pos", check_finite=False)
        return self

    def predict(self, x):
        if not hasattr(self, "coef_"):
            raise ValueError("call fit before predict")
        x = self._history(x)
        if not len(x):
            return np.empty((0, len(self.intercept_)))
        out = []
        for i in range(0, len(x), 2048):
            batch = x[i:i+2048]
            standardized = (self._transform(batch) - self.center_) / self.scale_
            out.append(batch[:, -1:] + self.intercept_ + standardized @ self.coef_)
        return np.concatenate(out)
