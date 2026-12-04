"""Select the second-stage reservoir forecaster on pre-July-2018 development data."""
import argparse
import inspect
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from financial_ts.hydrology_protocol import RESERVOIRS
from financial_ts.inertial_reservoir import InertialRidgeForecaster
from financial_ts.modal_reservoir import ReservoirModalForecast
from financial_ts.reservoir_flux import FluxForecaster
from financial_ts.reservoir_gate import ReservoirGate
from run_reservoir_math import digest, dump, read_site, rmse, windows

FAMILIES = ("stage1", "modal", "gate", "persistence")
SEED = 1010
FIRST_LOCK = "8e963e4a52cb22d86f2c1667c1fa47fae238cc9f73de959737826819766481c7"


def sources():
    objects = [InertialRidgeForecaster, ReservoirModalForecast, FluxForecaster, ReservoirGate,
               read_site]
    paths = [Path(inspect.getfile(obj)) for obj in objects]
    paths.append(Path(__file__))
    return {p.name: digest(p.read_bytes()) for p in paths}


def rolling_panel(p):
    first = np.datetime64("2017-08-01T00:30:00")
    stop = np.datetime64("2018-07-01T00:30:00")
    start, end = np.searchsorted(p.timestamps, (first, stop))
    origins = np.arange(start, end - 72 + 1, 8)
    if (p.timestamps[start] != first or p.timestamps[end] != stop
            or origins[0] - 360 <= max(p.train_origins) + 71
            or origins[-1] + 72 > p.test_origins.min()):
        raise ValueError("Pretest rolling development overlaps training or test")
    x = p.values[origins[:, None] + np.arange(-360, 0)].astype(np.float32)
    y = p.values[origins[:, None] + np.arange(72)].astype(np.float32)
    return x, y, origins


class ConfirmationForecast:
    def __init__(self, models, weights):
        self.models = models
        self.weights = weights

    def predict(self, history):
        x = np.asarray(history, dtype=np.float32)
        members = self.members(x)
        return sum(self.weights[k] * pred for k, pred in members.items())

    def members(self, x):
        out = {}
        for name, weight in self.weights.items():
            if not weight:
                continue
            if name == "stage1":
                tree, ridge = self.models[name]
                out[name] = .75 * tree.predict(x) + .25 * ridge.predict(x)
            elif name == "persistence":
                out[name] = np.broadcast_to(x[:, -1:], (len(x), 72))
            else:
                out[name] = self.models[name].predict(x)
        return out


def train(p, weights, seed=SEED):
    x, y = p.windows("train", scaled=False)
    x, y = x[..., 0], y[..., 0]
    models = {}
    with threadpool_limits(1):
        torch.set_num_threads(1)
        if weights["stage1"]:
            models["stage1"] = (FluxForecaster(random_state=seed).fit(x, y),
                                InertialRidgeForecaster(strength=.0001).fit(x, y))
        if weights["modal"]:
            models["modal"] = ReservoirModalForecast(seed=seed).fit(x, y)
        if weights["gate"]:
            models["gate"] = ReservoirGate(seed=seed).fit(x, y)
    return ConfirmationForecast(models, weights)


def dataset_identity(p):
    return {split: digest(p.origins(split).astype("<i8").tobytes()) for split in ("train", "valid", "test")} | {
        "archive": p.metadata["dataset_zip_sha256"],
        "values": digest(p.values.astype("<f8").tobytes()),
        "scaler": [p.scaler_mean, p.scaler_std],
    }


def fit_confirmation(site, p, lock, seed=SEED):
    if site != p.metadata["reservoir"] or lock["sites"][site]["identity"] != dataset_identity(p):
        raise ValueError("Different site, values, split or normalization")
    return train(p, lock["sites"][site]["weights"], seed)


def read_lock(path, sha):
    path = Path(path)
    if digest(path.read_bytes()) != sha:
        raise ValueError("Second-stage lock digest differs")
    lock = json.loads(path.read_text())
    if lock["sources"] != sources() or lock["first_lock"] != FIRST_LOCK:
        raise ValueError("The second-stage implementation differs from its registration")
    return lock


def select(data_dir, out):
    candidates = [np.bincount(g, minlength=4) / 4
                  for g in itertools.combinations_with_replacement(range(4), 4)]
    objectives = {}
    sites = {}
    for site in RESERVOIRS:
        p, _ = read_site(data_dir, site)
        predictor = train(p, dict.fromkeys(FAMILIES, 1.))
        x, y, origins = rolling_panel(p)
        panels = [(*windows(p, "valid"), .25), (x, y, .75)]
        site_scores = np.zeros(len(candidates))
        component_metrics = []
        for obs, truth, panel_weight in panels:
            preds = np.stack([v for v in predictor.members(obs).values()]).astype(np.float64)
            ref = np.array([rmse(preds[-1], truth, h) for h in (8, 72)])
            component_metrics.append({k: [rmse(row.clip(0), truth, h) for h in (8, 72)]
                                      for k, row in zip(FAMILIES, preds)})
            for i, w in enumerate(candidates):
                combined = np.maximum(np.einsum("f,fnh->nh", w, preds), 0.)
                score = np.array([rmse(combined, truth, h) for h in (8, 72)])
                site_scores[i] += panel_weight * np.mean(np.log(score / ref))
        objectives[site] = site_scores
        sites[site] = {"identity": dataset_identity(p), "roster_count": len(origins),
                       "rolling_sha256": digest(origins.astype("<i8").tobytes()),
                       "component_rmse_valid_then_rolling": component_metrics}
        print("Validated", site, flush=True)
    shared = np.mean(list(objectives.values()), axis=0)
    for site, local in objectives.items():
        combined = .65 * local + .35 * shared
        best = min(range(len(candidates)), key=lambda i: (round(combined[i], 14),
                   np.count_nonzero(candidates[i]), tuple(-v for v in candidates[i])))
        sites[site]["weights"] = dict(zip(FAMILIES, candidates[best]))
        sites[site]["validation_objective"] = list(combined)
        print(site, sites[site]["weights"], flush=True)
    dump(out, {"first_lock": FIRST_LOCK, "sources": sources(), "site_fit_seed": SEED,
               "order": FAMILIES, "grid": [list(w) for w in candidates], "sites": sites})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    select(args.data_dir, args.output)
