"""Independent numerical-evidence checks for the validation-only reservoir screen."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from financial_ts.hydrology_protocol import sha256_file
from financial_ts.m2f_experiment import (
    _evaluate,
    _verify_registered_inputs,
    build_model,
    canonical_hash,
    ensure_cwt_cache,
    load_development,
    write_json,
)


def export_numeric_state(checkpoint: dict, path: Path) -> dict:
    """Export only state tensors; never embed Python pickle payloads in the NPZ."""
    state = checkpoint["model_state_dict"]
    if not state or any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("Checkpoint state must contain only tensors")
    arrays = {name: tensor.detach().cpu().numpy().copy() for name, tensor in state.items()}
    if any(value.dtype.hasobject for value in arrays.values()):
        raise ValueError("Object arrays are forbidden in numerical model artifacts")
    if path.exists():
        with np.load(path, allow_pickle=False) as stored:
            if set(stored.files) != set(arrays):
                raise ValueError("Existing numerical state has a different key set")
            for name, array in arrays.items():
                if not np.array_equal(stored[name], array):
                    raise ValueError(f"Existing numerical state differs: {name}")
    else:
        np.savez_compressed(path, **arrays)
    return {"path": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size,
            "format": "numpy_npz_allow_pickle_false", "arrays": {
                name: {"shape": list(array.shape), "dtype": str(array.dtype),
                       "array_sha256": hashlib.sha256(array.tobytes()).hexdigest()}
                for name, array in arrays.items()}}


def independent_metrics(prediction: np.ndarray, target: np.ndarray) -> dict:
    """Recompute reported metrics without calling the training metric helper."""
    if (prediction.shape != target.shape or target.ndim != 3 or target.shape[1:] != (72, 1)
            or not np.isfinite(prediction).all() or not np.isfinite(target).all()
            or np.any(target < 0)):
        raise ValueError("Invalid forecast/target arrays for independent metric audit")
    metrics = {}
    for name, horizon in (("first8", 8), ("full72", 72)):
        errors = prediction[:, :horizon] - target[:, :horizon]
        squared = errors * errors
        percentage = np.abs(errors) / (target[:, :horizon] + 1.0)
        metrics[name] = {"rmse": float(np.sqrt(np.sum(squared) / squared.size)),
                         "mape": float(np.sum(percentage) / percentage.size),
                         "mape_percent": float(100 * np.sum(percentage) / percentage.size),
                         "hours": horizon, "origins": len(target)}
    metrics["selection_original_units_sse"] = float(np.square(prediction - target).sum())
    return metrics


def _assert_metrics_match(observed: dict, expected: dict) -> None:
    for horizon in ("first8", "full72"):
        for name in ("rmse", "mape", "mape_percent"):
            if not np.isclose(observed[horizon][name], expected[horizon][name], rtol=1e-12, atol=1e-9):
                raise ValueError(f"Independent metric mismatch: {horizon}/{name}")
    if not np.isclose(observed["selection_original_units_sse"],
                      expected["selection_original_units_sse"], rtol=1e-12, atol=1e-6):
        raise ValueError("Independent checkpoint-selection metric mismatch")


def _read_forecasts(path: Path, data) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as arrays:
        raw, prediction, target = arrays["raw_prediction"], arrays["prediction"], arrays["target"]
        if not np.array_equal(arrays["origins"], data.valid_origins):
            raise ValueError("Forecast validation origins changed")
        if not np.array_equal(arrays["timestamps"], data.timestamps[data.valid_origins]):
            raise ValueError("Forecast validation timestamps changed")
        metadata = json.loads(str(arrays["metadata_json"]))
    if not np.array_equal(target, data.raw_targets("valid")):
        raise ValueError("Forecast targets differ from the frozen development data")
    if not np.array_equal(prediction, np.maximum(raw, 0.0)):
        raise ValueError("Saved nonnegative predictions are inconsistent with raw output")
    return raw, prediction, target, metadata


def verify_comparison(output_dir: str | Path, official_source: str | Path,
                       cache_dir: str | Path) -> dict:
    """Verify all registered fits, replay numerical weights, and report validation only."""
    output = Path(output_dir)
    registration = json.loads((output / "registration.json").read_text())
    config = registration["config"]
    config_sha = canonical_hash(config)
    if config_sha != registration["config_sha256"]:
        raise ValueError("Registration content was modified")
    development_path = output / "data" / "Almaden_development_v1.npz"
    data = load_development(development_path)
    if data.artifact_sha256 != registration["development_sha256"]:
        raise ValueError("Archived development data differ from the executed artifact")
    _verify_registered_inputs(config, data, official_source)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cache = ensure_cwt_cache(data, "valid", cache_dir, config["training"]["batch_size"])
    parity = json.loads((output / "source_parity" / "cwt_parity.json").read_text())
    if parity.get("passed") is not True or parity["split_used"] != "train":
        raise ValueError("Actual training-input CWT source parity is missing")
    audits, rows = {}, []
    for seed in config["seeds"]:
        for name in config["models"]:
            key = f"{name}_seed{seed}"
            run = output / key
            result = json.loads((run / "result.json").read_text())
            if (result["status"] != "completed" or result["config_sha256"] != config_sha
                    or result["test_evaluated"] is not False
                    or result["development_sha256"] != data.artifact_sha256
                    or result["origin_sha256"] != config["origin_sha256"]):
                raise ValueError(f"Run provenance mismatch: {key}")
            for filename, evidence in result["artifacts"].items():
                if sha256_file(run / filename) != evidence["sha256"]:
                    raise ValueError(f"Run artifact hash mismatch: {key}/{filename}")
                if (run / filename).stat().st_size != evidence["bytes"]:
                    raise ValueError(f"Run artifact size mismatch: {key}/{filename}")
            history = json.loads((run / "history.json").read_text())
            if len(history) != config["training"]["epochs"]:
                raise ValueError(f"Incomplete epoch history: {key}")
            if (result["completed_epochs"] != len(history)
                    or result["total_updates"] != config["training"]["updates_per_fit"]):
                raise ValueError(f"Completed run budget differs from registration: {key}")
            epoch_audits = []
            for index, entry in enumerate(history):
                if (entry["epoch"] != index + 1 or entry["updates"] != config["training"]["updates_per_epoch"]
                        or entry["train_samples"] != len(data.train_origins)):
                    raise ValueError(f"Training budget mismatch: {key}, epoch {index + 1}")
                expected_lr = config["training"]["learning_rate"] * 0.98 ** max(0, index - 1)
                if not np.isclose(entry["learning_rate"], expected_lr, rtol=1e-14, atol=0):
                    raise ValueError(f"Learning-rate schedule mismatch: {key}, epoch {index + 1}")
                forecast_path = run / f"validation_epoch_{index + 1:03d}.npz"
                raw, prediction, target, forecast_metadata = _read_forecasts(forecast_path, data)
                if (forecast_metadata["model"] != name or forecast_metadata["seed"] != seed
                        or forecast_metadata["config_sha256"] != config_sha
                        or forecast_metadata["split"] != "valid"
                        or forecast_metadata["epoch"] != index + 1):
                    raise ValueError(f"Forecast provenance mismatch: {key}")
                computed = independent_metrics(prediction, target)
                _assert_metrics_match(computed, entry["validation"])
                if entry["validation"]["negative_raw_forecast_count"] != int((raw < 0).sum()):
                    raise ValueError(f"Negative-forecast audit mismatch: {key}")
                epoch_audits.append({"epoch": index + 1, "independent_metrics": computed,
                                     "forecast_sha256": sha256_file(forecast_path)})
            best_index = int(np.argmin([e["independent_metrics"]["selection_original_units_sse"]
                                       for e in epoch_audits]))
            if result["selected_epoch"] != best_index + 1:
                raise ValueError(f"Selected checkpoint is not the best eligible validation epoch: {key}")
            _assert_metrics_match(epoch_audits[best_index]["independent_metrics"], result["validation"])
            raw, prediction, target, _ = _read_forecasts(run / "validation_forecasts.npz", data)
            if sha256_file(run / "validation_forecasts.npz") != epoch_audits[best_index]["forecast_sha256"]:
                raise ValueError(f"Selected forecast file differs from selected epoch: {key}")
            # Restricted loader is used on the locally authored training checkpoint.
            checkpoint = torch.load(run / "best_checkpoint.pt", map_location="cpu", weights_only=True)
            if (checkpoint["model"] != name or checkpoint["seed"] != seed
                    or checkpoint["epoch"] != best_index + 1
                    or checkpoint["config_sha256"] != config_sha
                    or canonical_hash(checkpoint["config"]) != config_sha
                    or checkpoint["development_sha256"] != data.artifact_sha256):
                raise ValueError(f"Checkpoint provenance mismatch: {key}")
            _assert_metrics_match(checkpoint["validation"], result["validation"])
            numeric = export_numeric_state(checkpoint, run / "weights.npz")
            model = build_model(name, seed, config, official_source)
            with np.load(run / "weights.npz", allow_pickle=False) as state:
                tensors = {key: torch.from_numpy(state[key].copy()) for key in state.files}
            model.load_state_dict(tensors, strict=True)
            replay_raw, replay_clipped, replay_target, replay_metrics = _evaluate(
                model, name, data, config["training"]["batch_size"],
                cache if name == "official_m2fmoe" else None)
            if not np.array_equal(replay_target, target):
                raise ValueError("Replay target mismatch")
            max_raw = float(np.max(np.abs(replay_raw - raw)))
            max_clipped = float(np.max(np.abs(replay_clipped - prediction)))
            if (not np.allclose(replay_raw, raw, rtol=0, atol=1e-6)
                    or not np.allclose(replay_clipped, prediction, rtol=0, atol=1e-6)):
                raise ValueError(f"Numerical-weight validation replay mismatch: {key}")
            _assert_metrics_match(replay_metrics, result["validation"])
            audit = {"passed": True, "run_artifact_hashes_verified": True,
                     "every_epoch_metrics_recomputed": True, "selected_epoch_verified": True,
                     "checkpoint_loaded_with_weights_only": True, "numerical_state": numeric,
                     "replay": {"raw_prediction_max_abs_difference": max_raw,
                                "clipped_prediction_max_abs_difference": max_clipped,
                                "tolerance_absolute_original_units": 1e-6,
                                "tolerance_relative": 0, "all_values_bitwise_equal": bool(
                                    np.array_equal(replay_raw, raw) and np.array_equal(replay_clipped, prediction))},
                     "epochs": epoch_audits, "test_evaluated": False}
            write_json(run / "verification.json", audit)
            audits[key] = audit
            rows.append({"model": name, "seed": seed, "selected_epoch": best_index + 1,
                         "parameters": result["parameters"], "completed_epochs": len(history),
                         "optimizer_updates": sum(e["updates"] for e in history),
                         "validation_rmse8": result["validation"]["first8"]["rmse"],
                         "validation_rmse72": result["validation"]["full72"]["rmse"],
                         "validation_mape8_percent": result["validation"]["first8"]["mape_percent"],
                         "validation_mape72_percent": result["validation"]["full72"]["mape_percent"],
                         "training_seconds": result["elapsed_seconds"], "forecast_replay_verified": True})
    with (output / "validation_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    aggregates = {}
    columns = [column for column in rows[0] if column.startswith("validation_")]
    for name in config["models"]:
        selected = [row for row in rows if row["model"] == name]
        aggregates[name] = {"runs": len(selected), "parameters": selected[0]["parameters"],
                            "seeds": [row["seed"] for row in selected],
                            "training_seconds_total": sum(row["training_seconds"] for row in selected),
                            **{metric: {"mean": float(np.mean([row[metric] for row in selected])),
                                        "sample_std": float(np.std([row[metric] for row in selected], ddof=1))}
                               for metric in columns}}
    summary = {"config_sha256": config_sha, "development_sha256": data.artifact_sha256,
               "all_registered_runs_completed_and_verified": True, "fit_count": len(rows),
               "total_optimizer_updates": sum(row["optimizer_updates"] for row in rows),
               "test_evaluated": False, "selection_and_reporting_split": "original_random_validation_windows",
               "validation_origins": len(data.valid_origins), "models": aggregates,
               "limitations": config["deviations_from_full_paper_reproduction"],
               "run_audit_files": {key: {"path": f"{key}/verification.json",
                                         "sha256": sha256_file(output / key / "verification.json")}
                                   for key in audits},
               "validation_summary_csv_sha256": sha256_file(output / "validation_summary.csv")}
    write_json(output / "verification_summary.json", summary)
    return summary
