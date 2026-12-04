"""Convex neural mixing of causal storage forecast trajectories for 8 and 72 hours.

Each expert extrapolates a measured level, displacement, or local rate of storage
change. The optional daily expert integrates exact-period components of the last
four days of increments (Vaidyanathan, IEEE TSP 2014, doi:10.1109/TSP.2014.2331617).
"""

from math import gcd

import numpy as np
import torch
from torch import nn

LEADS = np.arange(1, 73, dtype=np.float32)
SLOPE_WIDTHS = (2, 6, 12, 24, 48, 96)
DECAYS = (6, 24, 72, 240)
DAILY_MASK = np.array([24 // gcd(k, 24) in (3, 4, 6, 8, 12, 24) for k in range(13)])


def _decay_integral(tau):
    return -tau * np.expm1(-LEADS / tau)


def _paths():
    rows = [np.ones_like(LEADS)]  # zero displacement = last observed storage
    for w in (3, 12, 24, 72):
        rows.extend((np.ones_like(LEADS), -np.expm1(-LEADS / w)))
    for _ in SLOPE_WIDTHS:
        rows.extend(_decay_integral(tau) for tau in DECAYS)
    for _ in (3, 12, 24):
        rows.extend((_decay_integral(12), _decay_integral(48)))
    return np.stack(rows)


def _encode(x, periodic):
    last = x[:, -1]
    differences = np.diff(x, axis=1)
    history = [last]
    amplitudes = [np.zeros_like(last)]
    for w in (3, 12, 24, 72):
        level_shift = x[:, -w:].mean(1) - last
        amplitudes.extend((level_shift, level_shift))
    for w in SLOPE_WIDTHS:
        # Mean-to-mean secants reduce sensitivity to the final sensor reading.
        recent, previous = x[:, -w:], x[:, -2*w:-w]
        slope = (recent.mean(1) - previous.mean(1)) / w
        amplitudes.extend([slope] * len(DECAYS))
        delta = differences[:, -w:]
        history.extend((slope, delta.mean(1), np.abs(delta).mean(1), delta.std(1),
                        recent.max(1)-last, last-recent.min(1)))
    for w in (3, 12, 24):
        recent = differences[:, -w:].mean(1)
        previous = differences[:, -2*w:-w].mean(1)
        # Extrapolate half the change in local rate, with a bounded correction.
        accel = np.clip(.5 * (recent - previous), -np.abs(recent), np.abs(recent))
        amplitudes.extend([recent + accel] * 2)
    history.extend(differences[:, -8:].T)
    for w in (24, 72, 168, 336):
        history.append(last - x[:, -w:].mean(1))
    activity = np.abs(differences[:, -24:]).mean(1)
    seasonal = np.zeros((len(x), len(LEADS)), dtype=np.float32)
    if periodic:
        daily = differences[:, -96:].reshape(len(x), 4, 24).mean(1)
        spectrum = np.fft.rfft(daily, axis=1) * DAILY_MASK
        wave = np.fft.irfft(spectrum, n=24, axis=1)
        integrated = np.cumsum(wave, axis=1)
        # The zero-mean projected increment has zero net change per complete day.
        integrated[:, -1] = 0
        seasonal = integrated[:, (LEADS.astype(int)-1) % 24].astype(np.float32)
        history.extend((np.sqrt(np.mean(wave**2, axis=1)), wave[:, 0], wave[:, 1]))
    return tuple(np.asarray(a, dtype=np.float32) for a in (
        np.column_stack(history), np.column_stack(amplitudes), seasonal, activity, last))


class _Gate(nn.Module):
    def __init__(self, inputs, periodic, width):
        super().__init__()
        self.periodic = periodic
        paths = _paths()
        self.rate_experts = len(paths)
        self.expert_count = self.rate_experts + int(periodic)
        self.register_buffer("paths", torch.tensor(paths))
        # Convex linear interpolation among gates for three fixed lead times.
        controls = [1, 8, 72]
        weights = np.stack([np.interp(LEADS, controls, np.eye(3)[i]) for i in range(3)])
        self.register_buffer("interpolation", torch.tensor(weights, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, 3*self.expert_count))
        nn.init.normal_(self.net[-1].weight, std=.015)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].bias.view(3, self.expert_count)[:, 0] = 2

    def forward(self, x, amplitudes, seasonal):
        weights = self.net(x).view(-1, 3, self.expert_count).softmax(dim=-1)
        paths = (weights[:, :, :self.rate_experts] * amplitudes[:, None, :]) @ self.paths
        if self.periodic:
            paths = paths + weights[:, :, -1:] * seasonal[:, None, :]
        return (paths * self.interpolation).sum(1)


class ReservoirGate:
    """Train on raw (N,360) histories and (N,72) targets in original units."""

    def __init__(self, seed=1010, epochs=24, periodic=True, width=32):
        self.seed = seed
        self.epochs = epochs
        self.periodic = periodic
        self.width = width

    def _inputs(self, x, fit=False):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 360 or not len(x) or not np.isfinite(x).all():
            raise ValueError("Expected nonempty finite (origins,360) histories")
        batches = [_encode(x[i:i+2048], self.periodic) for i in range(0, len(x), 2048)]
        history, amplitudes, seasonal, activity, last = [np.concatenate(v) for v in zip(*batches)]
        if fit:
            self.center_ = np.median(history, axis=0)
            self.spread_ = np.maximum(history.std(axis=0, dtype=np.float64), 1e-6).astype(np.float32)
            self.activity_floor_ = max(float(activity.mean() * .1), 1e-6)
        design = np.arcsinh((history - self.center_) / self.spread_)
        # Additional scale-invariant descriptions of shape during slow and fast flow.
        shape = np.arcsinh(history[:, 1:] / (activity[:, None] + self.activity_floor_))
        f = np.column_stack((design, shape)).astype(np.float32)
        return torch.from_numpy(f), torch.from_numpy(amplitudes), torch.from_numpy(seasonal), last

    def fit(self, x, y):
        design, amplitudes, seasonal, last = self._inputs(x, fit=True)
        y = np.asarray(y, dtype=np.float32)
        if y.shape != (len(last), 72) or not np.isfinite(y).all():
            raise ValueError("Expected finite 72-hour training targets")
        residual = y - last[:, None]
        errors = np.array([np.mean(residual[:, :h]**2, dtype=np.float64) for h in (8, 72)])
        errors = np.maximum(errors, 1e-12)
        weights = np.full(72, .5 / (72 * errors[1]))
        weights[:8] += .5 / (8 * errors[0])
        scale = torch.tensor(np.sqrt(weights), dtype=torch.float32)
        target = torch.from_numpy(residual)
        torch.manual_seed(self.seed)
        self.model_ = _Gate(design.shape[1], self.periodic, self.width)
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=.002, weight_decay=.01)
        batch = 384
        steps = self.epochs * ((len(y) + batch - 1) // batch)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.0002)
        rng = torch.Generator().manual_seed(self.seed)
        self.model_.train()
        for _ in range(self.epochs):
            for select in torch.randperm(len(y), generator=rng).split(batch):
                pred = self.model_(design[select], amplitudes[select], seasonal[select])
                loss = ((pred - target[select]) * scale).square().sum(1).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=2.)
                optimizer.step()
                schedule.step()
        self.model_.eval()
        return self

    def predict(self, x):
        design, amplitudes, seasonal, last = self._inputs(x)
        with torch.no_grad():
            pred = self.model_(design, amplitudes, seasonal).numpy()
        return last[:, None] + pred
