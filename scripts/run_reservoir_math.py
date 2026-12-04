"""Select a common architecture on validation or score the frozen recipe across reservoirs."""
import argparse
import hashlib
import inspect
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from financial_ts.hydrology_protocol import DATASET_SHA256, RESERVOIRS, load_prepared, rolling_metrics
from financial_ts.modal_reservoir import ReservoirModalForecast
from financial_ts.ramanujan_reservoir import RamanujanReservoir
from financial_ts.reservoir_flux import FluxForecaster
from financial_ts.inertial_reservoir import InertialRidgeForecaster

FAMILIES = ("periodic_ridge", "flux_tree", "modal_neural", "inertial_ridge", "persistence")
SEEDS = (1010, 1011, 1012, 1013, 1014)
PAPER = {
    "Almaden": (7.990, 54.120), "Coyote": (48.797, 449.944),
    "Lexington": (251.957, 772.836), "Stevens_Creek": (10.559, 76.939),
    "Vasona": (5.129, 19.571),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def source_identity():
    objects = (ReservoirModalForecast, RamanujanReservoir, FluxForecaster, InertialRidgeForecaster,
               load_prepared)
    paths = [Path(inspect.getfile(obj)) for obj in objects] + [Path(__file__)]
    return {path.name: digest(path.read_bytes()) for path in paths}


def read_site(data_dir, site):
    p = load_prepared(data_dir / (site + ".npz"))
    if (p.metadata["reservoir"] != site or p.metadata["profile"] != "paper_reconstructed"
            or p.metadata["dataset_zip_sha256"] != DATASET_SHA256
            or p.metadata["sampling"]["gmm_seed"] != 2025):
        raise ValueError(f"Wrong reconstruction for {site}")
    rosters = {key: digest(p.origins(key).astype("<i8").tobytes()) for key in ("train", "valid", "test")}
    if any(p.metadata["origin_audit"][k]["origin_array_sha256"] != v for k, v in rosters.items()):
        raise ValueError("Origin hash mismatch")
    return p, {**rosters, "values": digest(p.values.astype("<f8").tobytes()),
               "scaler": [p.scaler_mean, p.scaler_std]}


def windows(p, split):
    raw, _ = p.windows(split, scaled=False)
    _, standardized = p.windows(split)
    target = (torch.from_numpy(standardized) * p.scaler_std + p.scaler_mean).numpy()
    return raw[:, :, 0], target[:, :, 0]


def fit_component(name, seed, x, y):
    if name == "flux_tree":
        return FluxForecaster(random_state=seed).fit(x, y)
    if name == "modal_neural":
        return ReservoirModalForecast(seed=seed).fit(x, y)
    if name == "periodic_ridge":
        return RamanujanReservoir().fit(x, y)
    if name == "inertial_ridge":
        return InertialRidgeForecaster(strength=.0001).fit(x, y)
    raise ValueError(name)


def predict_components(x, y, obs, seed, families):
    outputs = {}
    for name in families:
        if name == "persistence":
            pred = np.broadcast_to(obs[:, -1:], (len(obs), 72))
        else:
            pred = fit_component(name, seed, x, y).predict(obs)
        if pred.shape != (len(obs), 72) or not np.isfinite(pred).all():
            raise ValueError(f"Invalid forecast from {name}")
        outputs[name] = np.asarray(pred, dtype=np.float64)
    return outputs


def rmse(pred, truth, horizon):
    return float(np.sqrt(np.mean((pred[:, :horizon] - truth[:, :horizon]) ** 2)))


def weight_grid():
    # Stars and bars enumerates 70 points of a five-component simplex.
    for group in itertools.combinations_with_replacement(range(len(FAMILIES)), 4):
        yield np.bincount(group, minlength=len(FAMILIES)) / 4


def select(data_dir, out):
    panels = {}
    identity = {}
    validation = {}
    for site in RESERVOIRS:
        p, identity[site] = read_site(data_dir, site)
        obs, truth = windows(p, "valid")
        x, y = p.windows("train", scaled=False)
        members = predict_components(x[..., 0], y[..., 0], obs, 1010, FAMILIES)
        pred = np.stack([members[key] for key in FAMILIES])
        reference = [rmse(members["persistence"], truth, h) for h in (8, 72)]
        panels[site] = (pred, truth, reference)
        validation[site] = {key: [rmse(val.clip(0), truth, h) for h in (8, 72)]
                            for key, val in members.items()}
        print("Validation", site, flush=True)
    grid = []
    for weights in weight_grid():
        ratios = []
        for preds, truth, reference in panels.values():
            combined = np.maximum(np.einsum("f,fnh->nh", weights, preds), 0.)
            ratios.extend(rmse(combined, truth, h) / base for h, base in zip((8, 72), reference))
        grid.append((float(np.mean(np.log(ratios))), int(np.count_nonzero(weights)), tuple(weights)))
    # Use a negative weight tuple solely for the registered component-order tie break.
    objective, _, chosen = min(grid, key=lambda r: (round(r[0], 14), r[1], tuple(-w for w in r[2])))
    weights = dict(zip(FAMILIES, chosen))
    ledger = [{"mean_log_ratio": r[0], "weights": list(r[2])} for r in grid]
    lock = {"sources": source_identity(), "archive_sha256": DATASET_SHA256, "sites": identity,
            "family_order": FAMILIES, "seed_for_selection": 1010, "seeds_for_test": SEEDS,
            "weights": weights, "selection_mean_log_ratio": objective,
            "validation_rmse_8h_72h": validation, "validation_search": ledger}
    dump(out / "lock.json", lock)
    print("Frozen", weights, "lock SHA256", digest((out / "lock.json").read_bytes()), flush=True)


def evaluate(data_dir, out, lockfile, lock_sha, seed):
    if digest(lockfile.read_bytes()) != lock_sha:
        raise ValueError("Frozen recipe digest differs")
    lock = json.loads(lockfile.read_text())
    if lock["sources"] != source_identity() or lock["archive_sha256"] != DATASET_SHA256:
        raise ValueError("Source differs from frozen selection")
    if seed not in lock["seeds_for_test"]:
        raise ValueError("Unregistered seed")
    active = {key: val for key, val in lock["weights"].items() if val}
    results = {}
    for site in RESERVOIRS:
        p, identity = read_site(data_dir, site)
        if identity != lock["sites"][site]:
            raise ValueError("Changed input")
        obs, truth = windows(p, "test")
        x, y = p.windows("train", scaled=False)
        members = predict_components(x[..., 0], y[..., 0], obs, seed, active)
        pred = sum(active[key] * members[key] for key in active)
        file = out / f"{site}-{seed}.npz"
        np.savez_compressed(file, origins=p.test_origins, timestamps=p.timestamps[p.test_origins],
                            prediction=pred)
        matched = {str(h): rolling_metrics(pred, truth, h) for h in (8, 72)}
        persist = np.broadcast_to(obs[:, -1:], truth.shape)
        results[site] = {"metrics": matched, "persistence": {str(h): rolling_metrics(persist, truth, h)
                                                            for h in (8, 72)},
                         "sha256": digest(file.read_bytes()), "targets_sha256": digest(truth.astype("<f4").tobytes())}
        print("Scored", site, seed, flush=True)
    dump(out / f"seed-{seed}.json", {"seed": seed, "lock_sha256": lock_sha, "sites": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("select", "evaluate"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--lock-sha256")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=1010)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with threadpool_limits(1):
        if args.mode == "select":
            select(args.data_dir, args.output)
        elif args.lock and args.lock_sha256:
            evaluate(args.data_dir, args.output, args.lock, args.lock_sha256, args.seed)
        else:
            parser.error("evaluate requires --lock and --lock-sha256")


if __name__ == "__main__":
    main()
