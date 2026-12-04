"""Regularized multiscale storage-rate forecasts in original sensor units."""

from __future__ import annotations

import numpy as np


class InertialRidgeForecaster:
    """Predict the change from the last observation as a function of local rate.

    Each horizon learns how quickly rates of change at different timescales
    persist or diminish. Rates interact with the observed direction, coherence,
    variability, and storage level. The coefficients are fitted by ridge
    regression on the supplied training windows.
    """

    def __init__(self, strength: float = 0.003):
        if not np.isfinite(strength) or strength <= 0:
            raise ValueError("strength must be positive")
        self.strength = float(strength)

    def _features(self, x):
        level = x[:, -1]
        rates = {
            width: (level - x[:, -width - 1]) / width
            for width in (1, 2, 3, 4, 6, 8, 12, 16, 18, 24, 32, 36, 48, 60, 72, 96, 120, 168, 240, 336)
        }
        differences = np.diff(x[:, -73:], axis=1)
        scale = self.rate_scale
        activity = np.sqrt(np.mean(differences[:, -24:] ** 2, axis=1) + (scale / 10) ** 2)
        coherence = np.clip(rates[8] / activity, -1, 1)
        direction = rates[4] / (scale + np.abs(rates[4]))
        gates = (np.ones(len(x)), direction, coherence, np.tanh(np.log(activity / scale)),
                 np.tanh((level - self.level_center) / self.level_scale))

        features = [np.ones(len(x))]
        for rate in rates.values():
            features.extend(rate / scale * gate for gate in gates)
        for width in (8, 24, 72):
            magnitude = np.sqrt(np.mean(differences[:, -width:] ** 2, axis=1)) / scale
            features.extend((magnitude, magnitude * direction))
        for width in (1, 2, 4, 8, 12, 24, 48):
            rate = rates[width] / scale
            features.extend(np.clip(rate, -cap, cap) for cap in (0.3, 1, 3, 10))
        for width in (1, 2, 4, 8, 12, 24):
            for delay in (24, 48, 72):
                rate = (x[:, -delay - 1] - x[:, -delay - width - 1]) / (width * scale)
                features.extend((rate, rate * coherence, rate * direction))
        return np.column_stack(features)

    @staticmethod
    def _history(x):
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != 360:
            raise ValueError("expected 360 hourly observations per window")
        return x

    def fit(self, x, y):
        x = self._history(x)
        y = np.asarray(y)
        if not len(x) or y.shape != (len(x), 72):
            raise ValueError("expected 72 targets per training window")
        levels = x[:, -1].astype(np.float64)
        self.level_center = float(np.median(levels))
        self.level_scale = max(float(np.std(levels)), 1e-8)
        # Origins sample the whole training pool. A 24-hour slice from each
        # history estimates an increment scale with bounded working memory.
        sum_squares = 0.0
        for start in range(0, len(x), 512):
            d = np.diff(x[start:start + 512, -25:].astype(np.float64), axis=1)
            sum_squares += float(np.sum(d ** 2))
        self.rate_scale = max(float(np.sqrt(sum_squares / (24 * len(x)))), 1e-8)
        size = self._features(x[:1].astype(np.float64)).shape[1]
        gram = np.zeros((size, size))
        moment = np.zeros((size, 72))
        for start in range(0, len(x), 512):
            history = x[start:start + 512].astype(np.float64)
            residual = (y[start:start + 512].astype(np.float64) - history[:, -1:]) / self.rate_scale
            features = self._features(history)
            gram += features.T @ features
            moment += features.T @ residual
        penalty = self.strength * np.maximum(0.01 * len(x), np.diag(gram))
        self.coef_ = np.linalg.solve(gram + np.diag(penalty), moment)
        return self

    def predict(self, x):
        x = self._history(x)
        if not hasattr(self, "coef_"):
            raise ValueError("fit the forecaster before predicting")
        prediction = np.empty((len(x), 72))
        for start in range(0, len(x), 512):
            history = x[start:start + 512].astype(np.float64)
            delta = self._features(history) @ self.coef_
            prediction[start:start + 512] = history[:, -1:] + self.rate_scale * delta
        return prediction
