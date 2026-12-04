"""A causal neural forecast head for fixed-length hourly storage histories."""
import numpy as np
import torch
from torch import nn


def propagator(hours):
    """Integrate real and imaginary parts of damped complex-exponential modes."""
    time = np.asarray(hours, dtype=np.float64)[:, None]
    decay = np.array([3., 12., 48., 168.])
    columns = [time, -decay * np.expm1(-time / decay)]
    for period in (12., 24., 72.):
        rate = complex(-1. / period, 2. * np.pi / period)
        integral = np.expm1(rate * time) / rate
        columns.extend([integral.real, integral.imag])
    basis = np.column_stack(columns)
    # Coefficients carry the scale of the average flux over a horizon.
    return (basis / time).astype(np.float32)


def features(history):
    x = np.asarray(history, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 360 or not np.isfinite(x).all():
        raise ValueError("Expected finite histories of 360 hours")
    d = np.diff(x, axis=1)
    columns = [x[:, -1], x.mean(axis=1), x.std(axis=1)]
    columns.extend(d[:, -24:].T)
    for width in (2, 4, 8, 12, 24, 48, 96, 168):
        recent = d[:, -width:]
        previous = d[:, -2*width:-width]
        columns.extend([recent.mean(1), previous.mean(1), recent.std(1),
                        recent.min(1), recent.max(1)])
    return np.column_stack(columns), x[:, -1:], d


class ModalMixer(nn.Module):
    """The input sets the signed amplitudes of decaying and oscillatory fluxes."""
    def __init__(self, width_in, hidden=64):
        super().__init__()
        basis = torch.from_numpy(propagator(np.arange(1, 73)))
        self.register_buffer("basis", basis)
        self.network = nn.Sequential(nn.Linear(width_in, hidden), nn.SiLU(),
                                     nn.Linear(hidden, hidden), nn.SiLU(),
                                     nn.Linear(hidden, basis.shape[1]))
        nn.init.normal_(self.network[-1].weight, std=.005)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, x):
        return self.network(x) @ self.basis.T


class ReservoirModalForecast:
    """Last storage plus the integrated latent flux, using only 360 past levels."""
    def __init__(self, seed=1010, epochs=24):
        self.seed = seed
        self.epochs = epochs

    def _inputs(self, x, fit=False):
        f, last, d = features(x)
        if fit:
            self.center = np.median(f, axis=0)
            self.spread = np.maximum(np.std(f, axis=0), 1.e-5)
            self.flux_scale = max(float(d.std()), 1.e-5)
        z = (f - self.center) / self.spread
        # Row-specific amplitude preserves storm magnitudes, with a quiet-period floor.
        amplitude = self.flux_scale * .35 + np.abs(d[:, -12:]).mean(1, keepdims=True)
        normalized = f[:, 3:] / amplitude
        design = np.concatenate((np.arcsinh(z), np.arcsinh(normalized)), axis=1)
        return torch.from_numpy(design.astype(np.float32)), last, amplitude

    def fit(self, x, y):
        torch.manual_seed(self.seed)
        features_in, last, amplitude = self._inputs(x, fit=True)
        y = np.asarray(y, dtype=np.float32)
        if y.shape != (len(last), 72) or not np.isfinite(y).all():
            raise ValueError("Expected 72 finite target levels per history")
        lead = np.arange(1, 73, dtype=np.float32)
        target = torch.from_numpy((y - last) / (lead * amplitude))
        # Reweight average-flux errors toward long-lead displacement and active events.
        scale = np.sqrt(amplitude / self.flux_scale).clip(.35, 6.)
        row = torch.from_numpy(scale.astype(np.float32))
        weight = torch.from_numpy((lead / lead.mean()) ** .50)
        self.model = ModalMixer(features_in.shape[1])
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=.0018, weight_decay=.005)
        batches = 384
        steps = self.epochs * ((len(row) + batches - 1) // batches)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00015)
        generator = torch.Generator().manual_seed(self.seed)
        self.model.train()
        for _ in range(self.epochs):
            for idx in torch.randperm(len(target), generator=generator).split(batches):
                difference = self.model(features_in[idx]) - target[idx]
                loss = (difference.square() * row[idx] * weight).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 2.)
                optimizer.step()
                scheduler.step()
        self.model.eval()
        return self

    def predict(self, x):
        f, last, amplitude = self._inputs(x)
        with torch.no_grad():
            flux = self.model(f).numpy()
        return last + np.arange(1, 73, dtype=np.float32) * amplitude * flux
