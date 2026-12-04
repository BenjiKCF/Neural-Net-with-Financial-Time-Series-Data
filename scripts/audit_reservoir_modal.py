#!/usr/bin/env python3
"""Paired circular-block confidence intervals for the frozen Almaden test forecasts.

Run with the target-free GitHub Actions artifact 15832957016 and a candidate NPZ
holding prediction, origins and timestamps. The canonical test targets come from
the prepared reservoir or a target NPZ with matching coordinates. The confidence
intervals condition on the two fitted forecasters and resample forecast origins.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from financial_ts.hydrology_protocol import load_prepared, rolling_metrics, sha256_file


# GitHub Actions run 47312779618, artifact 15832957016, confirmed by PR #38.
ARCHIVE_SHA256 = "0a21833f73ba01d3da5f453ca4c934a61b5ca73e099d435cb8e12e9fca6d65d8"
CHECKOUT = "a4062d787ff3360bd8a1e65339040fbb487ce477"
N_ORIGINS = 1086
HORIZONS = (8, 72)
BLOCKS = (90, 21)
REPLICATES = 10_000
SEED = 1204


def array_digest(array, dtype):
    return hashlib.sha256(np.asarray(array, dtype=dtype).tobytes(order="C")).hexdigest()


def require(predicate, message):
    if not predicate:
        raise ValueError(message)


def unpack_npz(source):
    with np.load(source, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def official_record(path):
    require(sha256_file(path) == ARCHIVE_SHA256, "Official Actions archive SHA-256 differs")
    with ZipFile(path) as archive:
        record = json.loads(archive.read("verified/verification.json"))
        prediction_bytes = archive.read("verified/test_forecasts.npz")
    require(record["verified"] is True and record["model"] == "official_m2fmoe",
            "Expected the verified official model")
    require(str(record["run_id"]) == "47312779618" and record["checkout"] == CHECKOUT
            and record["test_origins"] == N_ORIGINS and record["budget"]["seeds"] == [1010]
            and record["budget"]["reservoir"] == "Almaden", "Wrong official benchmark record")
    require(hashlib.sha256(prediction_bytes).hexdigest() == record["published_files"]["test_forecasts.npz"],
            "Official forecast digest differs from the published verification")
    data = unpack_npz(io.BytesIO(prediction_bytes))
    require(set(data) == {"prediction", "origins", "timestamps"}, "Wrong official NPZ format")
    require(data["origins"].shape == (N_ORIGINS,)
            and np.issubdtype(data["origins"].dtype, np.integer)
            and np.all(np.diff(data["origins"]) == 8)
            and array_digest(data["origins"], "<i8") == record["paired"]["test_origins"],
            "Official origins/hash do not match the eight-hour grid")
    require(data["timestamps"].shape == (N_ORIGINS,)
            and data["timestamps"].dtype.kind == "M"
            and np.all(np.diff(data["timestamps"]) == np.timedelta64(8, "h")),
            "Official timestamps do not match the eight-hour grid")
    return record, data


def check_coordinates(data, reference):
    require(np.issubdtype(data["origins"].dtype, np.integer)
            and np.array_equal(data["origins"], reference["origins"]), "Origin arrays differ")
    require(data["timestamps"].dtype.kind == "M"
            and np.array_equal(data["timestamps"], reference["timestamps"]), "Timestamps differ")


def matrix(values):
    values = np.asarray(values)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[..., 0]
    require(values.shape == (N_ORIGINS, 72) and np.issubdtype(values.dtype, np.floating)
            and np.isfinite(values).all(), "Expected finite floating-point values for 1,086 × 72 cells")
    return values


def canonical_targets(prepared_path, targets_path, record, official):
    if prepared_path is not None:
        p = load_prepared(prepared_path)
        require(p.metadata["reservoir"] == "Almaden"
                and p.metadata["dataset_zip_sha256"] == record["paired"]["data_archive"]
                and array_digest(p.values, "<f8") == record["paired"]["dataset_values"]
                and [p.scaler_mean, p.scaler_std] == record["paired"]["scaler"],
                "Prepared reservoir values, source digest or scaler differ")
        for split in ("train", "valid", "test"):
            require(array_digest(p.origins(split), "<i8") == record["paired"][split + "_origins"],
                    f"{split} origins differ from the official fit")
        check_coordinates({"origins": p.test_origins, "timestamps": p.timestamps[p.test_origins]}, official)
        # PR #38 reverses scaling on float32 tensors before hashing. Reading raw
        # levels from storage yields different low-order bits for some targets.
        _, scaled = p.windows("test")
        truth = scaled * np.float32(p.scaler_std) + np.float32(p.scaler_mean)
    else:
        data = unpack_npz(targets_path)
        check_coordinates(data, official)
        truth = data["target"]
        require(truth.dtype == np.dtype("<f4"), "Target package must contain canonical float32 values")
    truth = matrix(truth)
    require(array_digest(truth, "<f4") == record["paired"]["test_targets"],
            "Canonical target digest differs from PR #38")
    return truth


def paired_intervals(candidate, official, truth, block, *, replicates=REPLICATES, seed=SEED):
    """Resample contiguous paired origins, retaining all leads within each origin."""
    n = len(truth)
    if not 1 <= block <= n or replicates < 1:
        raise ValueError("Invalid block length or replicate count")
    if candidate.shape != official.shape or candidate.shape != truth.shape:
        raise ValueError("Paired arrays must have the same shape")
    losses = []
    for pred in (candidate, official):
        squared = (pred.astype(np.float64) - truth.astype(np.float64)) ** 2
        losses.extend(squared[:, :h].mean(axis=1) for h in HORIZONS)
    losses = np.column_stack(losses)
    point = np.sqrt(losses.mean(axis=0))
    circular = np.concatenate((losses, losses[:block]))
    prefix = np.vstack((np.zeros((1, losses.shape[1])), np.cumsum(circular, axis=0)))
    whole, remainder = divmod(n, block)
    rng = np.random.default_rng(seed)
    starts = rng.integers(n, size=(replicates, whole + bool(remainder)))
    complete = starts[:, :whole]
    totals = (prefix[complete + block] - prefix[complete]).sum(axis=1)
    if remainder:
        final = starts[:, -1]
        totals += prefix[final + remainder] - prefix[final]
    sample = np.sqrt(np.maximum(totals, 0) / n)
    results = {}
    for i, h in enumerate(HORIZONS):
        j = len(HORIZONS) + i
        if point[j] <= 0 or (sample[:, j] <= 0).any():
            raise ValueError("A zero official RMSE precludes a percentage comparison")
        difference = sample[:, i] - sample[:, j]
        percent_gain = 100 * (sample[:, j] - sample[:, i]) / sample[:, j]
        results[str(h)] = {
            "candidate_rmse": float(point[i]),
            "official_rmse": float(point[j]),
            "candidate_minus_official_rmse": float(point[i] - point[j]),
            "candidate_minus_official_rmse_95pct_ci": np.quantile(difference, [.025, .975]).tolist(),
            "percent_improvement": float(100 * (point[j] - point[i]) / point[j]),
            "percent_improvement_95pct_ci": np.quantile(percent_gain, [.025, .975]).tolist(),
        }
    return results


def audit(args):
    record, official = official_record(args.official_archive)
    candidate = unpack_npz(args.candidate)
    check_coordinates(candidate, official)
    truth = canonical_targets(args.prepared, args.targets, record, official)
    comparable = matrix(official["prediction"])
    forecasts = matrix(candidate["prediction"])
    for h in HORIZONS:
        metrics = rolling_metrics(comparable, truth, h)
        expected = record["test"][f"{h}h"]
        require(all(np.isclose(metrics[k], expected[k], rtol=2e-6, atol=1e-9)
                    for k in ("rmse", "mape")), "Official score does not reproduce")
    out = {
        "reservoir": "Almaden", "model_seed_official": 1010, "origins": N_ORIGINS,
        "archive_id": "15832957016", "official_artifact_sha256": ARCHIVE_SHA256,
        "official_forecasts_sha256": record["published_files"]["test_forecasts.npz"],
        "candidate_forecasts_sha256": sha256_file(args.candidate),
        "test_targets_sha256_f32": record["paired"]["test_targets"],
        "test_origins_sha256_i64": record["paired"]["test_origins"],
        "method": "paired circular block percentile bootstrap of chronological eight-hour origins",
        "uncertainty_scope": "temporal sampling conditional on this test year and the fitted models",
        "primary_block_origins": BLOCKS[0], "sensitivity_block_origins": BLOCKS[1],
        "replicates": REPLICATES, "rng": "numpy.default_rng/PCG64", "random_seed": SEED,
        "block_results": {str(b): paired_intervals(forecasts, comparable, truth, b) for b in BLOCKS},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-archive", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    targets = parser.add_mutually_exclusive_group(required=True)
    targets.add_argument("--prepared", type=Path)
    targets.add_argument("--targets", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    audit(parser.parse_args())
