"""Frozen B1 Mixer/MoE recipes on four earlier chronological market windows.

No hyperparameter search is performed. All five seed checkpoints of a cell are
selected and locked on its validation period before its test handler is opened.
The recipes were selected in 2026: these earlier tests are retrospective.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock

from financial_ts.hpo import (
    _digest,
    _labels,
    _now,
    _paired_interval,
    _record_fit,
    _save_json,
    _score,
    prepare_dataset,
)
from financial_ts.hpo_training import TrainedCandidate, _network, resolve_config, train_candidate
from financial_ts.workflow import LABEL, _provider_fingerprint, _read_calendar, resolve_segments

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "configs/temporal_generalization.json"
MODELS = {"mixer": ("multiscale_residual_mixer", 10137), "moe": ("regime_linear_moe", 2210)}
RTOL, ATOL = 2e-7, 2e-9


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_config(config):
    """Keep recipes, selection budget and portfolio-development roles frozen."""
    source = read(REPO / "configs/balanced_family_validation.json")
    result = read(REPO / "reports/balanced_family/20261203/result.json")
    if (config["schema_version"] != 1 or config["release"] != "2026-11-26"
            or config["years"] != [2019, 2021, 2023, 2025]
            or config["train_sessions"] != 120 or config["valid_sessions"] != 20
            or config["test_sessions"] != 60 or config["warmup_sessions"] != 64
            or config["label_horizon"] != 2 or config["epochs"] != 12
            or config["seeds"] != [7, 42, 101, 913, 2026]
            or config["device"] != "cpu" or config["expected_fits"] != 40
            or config["test_start_rule"] != "first observed session on or after January 1"
            or config["policy_roles"] != {"2019": "train", "2021": "train",
                                           "2023": "validation", "2025": "test"}
            or set(config["models"]) != set(MODELS)):
        raise ValueError("The registered temporal design or policy chronology differs")
    if type(config["num_threads"]) is not int or not 1 <= config["num_threads"] <= 8:
        raise ValueError("num_threads must be an integer in [1, 8]")
    if config["source_study"]["protocol_sha256"] != result["protocol_sha256"]:
        raise ValueError("B1 source-study identity differs")
    resolved = {}
    for alias, (architecture, parameters) in MODELS.items():
        item = config["models"][alias]
        expected = resolve_config({**source["shared_candidate"],
                                   **source["families"][architecture],
                                   **source["recipes"]["adamw_huber"],
                                   "architecture": architecture})
        recipe = resolve_config(item["recipe"])
        row = next(row for row in result["matched_family_confirmation"]
                   if row["candidate"] == f"{architecture}/adamw_huber")
        if (recipe != expected or item["architecture"] != architecture
                or item["expected_parameters"] != parameters
                or row["parameter_count"] != parameters):
            raise ValueError("A frozen B1 recipe or parameter count differs")
        # Only dimensions matter here; preserve the caller's random state.
        import torch

        with torch.random.fork_rng(devices=[]):
            actual = sum(p.numel() for p in _network(recipe).parameters())
        if actual != parameters:
            raise ValueError("The implemented architecture differs from its frozen recipe")
        resolved[alias] = recipe
    return resolved


def temporal_folds(calendar, config):
    """Resolve windows on actual observed sessions and purge every label endpoint."""
    cal = pd.DatetimeIndex(calendar)
    if (cal.empty or cal.hasnans or cal.tz is not None or not cal.is_unique
            or not cal.is_monotonic_increasing or not (cal == cal.normalize()).all()):
        raise ValueError("Require a sorted, unique, observed daily calendar")
    folds = []
    horizon = config["label_horizon"]
    for year in config["years"]:
        start = int(cal.searchsorted(pd.Timestamp(year=year, month=1, day=1)))
        end = start + config["test_sessions"] - 1
        valid_end = start - horizon - 1
        valid_start = valid_end - config["valid_sessions"] + 1
        train_end = valid_start - horizon - 1
        train_start = train_end - config["train_sessions"] + 1
        data_start = train_start - config["warmup_sessions"]
        if data_start < 0 or end + horizon >= len(cal) or cal[start].year != year:
            raise ValueError(f"Insufficient observed calendar for the {year} fold")
        segments = resolve_segments(cal, {
            "train": [cal[train_start].strftime("%Y-%m-%d"),
                      cal[train_end].strftime("%Y-%m-%d")],
            "valid": [cal[valid_start].strftime("%Y-%m-%d"),
                      cal[valid_end].strftime("%Y-%m-%d")],
            "test": [cal[start].strftime("%Y-%m-%d"), cal[end].strftime("%Y-%m-%d")],
        })
        fold = {
            "id": str(year), "segments": segments,
            "data_start": cal[data_start].strftime("%Y-%m-%d"),
            "tuning_data_end": cal[valid_end + horizon].strftime("%Y-%m-%d"),
            "evaluation_data_end": cal[end + horizon].strftime("%Y-%m-%d"),
            "train_label_available_through": cal[train_end + horizon].strftime("%Y-%m-%d"),
            "selection_label_available_through": cal[valid_end + horizon].strftime("%Y-%m-%d"),
            "policy_role": config["policy_roles"][str(year)],
            "test_signal_clock": [
                {"datetime": cal[i].strftime("%Y-%m-%d"),
                 "execution_datetime": cal[i + 1].strftime("%Y-%m-%d"),
                 "label_available_datetime": cal[i + horizon].strftime("%Y-%m-%d")}
                for i in range(start, end + 1)
            ],
        }
        assert_time_fences(fold)
        folds.append(fold)
    return json.loads(json.dumps(folds))


def assert_time_fences(fold):
    if not (fold["train_label_available_through"] < fold["segments"]["valid"][0]
            and fold["selection_label_available_through"] < fold["segments"]["test"][0]):
        raise ValueError("Training or checkpoint-selection labels overlap a later segment")
    for row in fold["test_signal_clock"]:
        if not (fold["selection_label_available_through"] < row["datetime"]
                < row["execution_datetime"] < row["label_available_datetime"]):
            raise ValueError("Signal/selection/execution/label availability is not causal")


def _source_files(config_path):
    files = [Path(__file__), config_path,
             REPO / "configs/balanced_family_validation.json",
             REPO / "reports/balanced_family/20261203/result.json"]
    names = ["hpo", "hpo_training", "workflow", "model", "handler", "shared_panel",
             "catalog", "objectives", "baselines", "cross_sectional"]
    files += [REPO / "src/financial_ts" / f"{name}.py" for name in names]
    files += sorted((REPO / "src/financial_ts/architectures").glob("*.py"))
    return sorted(set(path.resolve() for path in files))


def register(provider, root, config, config_path):
    recipes = validate_config(config)
    metadata = read(provider / "metadata.json")
    if (metadata.get("source") != "chenditc/investment_data" or metadata.get("synthetic")
            or metadata.get("release_tag") != config["release"]):
        raise ValueError("Use the declared real frozen chenditc provider")
    calendar = _read_calendar(provider)
    if calendar[-1].strftime("%Y-%m-%d") != metadata.get("target_trade_date"):
        raise ValueError("Observed provider calendar and metadata disagree")
    files = _source_files(config_path)
    design = {
        "schema_version": 1, "config": config, "resolved_candidates": recipes,
        "folds": temporal_folds(calendar, config), "provider": _provider_fingerprint(provider),
        "provider_metadata_sha256": sha(provider / "metadata.json"), "label": LABEL,
        "label_normalization": "raw returns; model target normalization fits train only",
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                cwd=REPO, text=True).strip(),
        "source_sha256": {p.relative_to(REPO).as_posix(): sha(p) for p in files},
        "packages": {name: importlib.metadata.version(name)
                     for name in ["torch", "pyqlib", "numpy", "pandas", "scipy"]},
        "python": platform.python_version(),
        "selection": "Per seed, maximum mean daily validation Rank IC over exactly 12 epochs; "
                     "earliest epoch resolves exact ties. Five seeds are equally averaged.",
        "historical_test_use": "Retrospective evaluation; recipes were selected in 2026.",
    }
    digest = _digest(design)
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".registration.lock"), timeout=120):
        if (root / "protocol.json").exists():
            prior = read(root / "protocol.json")
            if prior["identity_sha256"] != digest:
                raise ValueError("Existing output has a different immutable study identity")
            return prior
        for path in files:
            target = root / "source" / path.relative_to(REPO)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        protocol = {**design, "identity_sha256": digest, "registered_at_utc": _now()}
        _save_json(root / "protocol.json", protocol)
        return protocol


def read_predictions(path):
    frame = pd.read_csv(path, parse_dates=["datetime"], dtype={"instrument": str},
                        float_precision="round_trip").set_index(["datetime", "instrument"])
    if (frame.empty or frame.index.has_duplicates or set(frame.columns) != {"score", "label"}
            or not np.isfinite(frame.score).all() or np.isinf(frame.label).any()):
        raise ValueError("Prediction evidence is empty, duplicated or nonfinite")
    return frame.sort_index()


def save_predictions(path, frame):
    frame.sort_index().to_csv(path, float_format="%.17g", compression={"method": "gzip", "mtime": 0})


def check_matching_frames(frames):
    if not frames:
        raise ValueError("No forecasts to ensemble")
    reference = frames[0]
    for frame in frames[1:]:
        if (not frame.index.equals(reference.index)
                or not np.array_equal(frame.label.to_numpy(), reference.label.to_numpy(), equal_nan=True)):
            raise ValueError("Forecast date/instrument or raw-label rosters differ")


def ensemble(frames):
    check_matching_frames(frames)
    result = frames[0].copy()
    result["score"] = np.mean(np.stack([frame.score.to_numpy() for frame in frames]), axis=0)
    return result


def _fit_manifest(folder):
    return {p.relative_to(folder).as_posix(): sha(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name != "fit_complete.json"}


def verify_fit(folder, protocol, model_name, fold, seed):
    completion, fit = read(folder / "fit_complete.json"), read(folder / "fit.json")
    expected = {"protocol_sha256": protocol["identity_sha256"], "model": model_name,
                "fold": fold["id"], "seed": seed}
    if completion["identity"] != expected or completion["files"] != _fit_manifest(folder):
        raise ValueError("Fit identity or artifact hashes differ")
    recipe = protocol["resolved_candidates"][model_name]
    if fit["config"] != recipe or fit["seed"] != seed:
        raise ValueError("Saved fit recipe or seed differs")
    if ([row["epoch"] for row in fit["history"]]
            != list(range(1, protocol["config"]["epochs"] + 1))):
        raise ValueError("Incomplete registered epoch budget")
    best = max(fit["history"], key=lambda row: row["rank_ic"])
    if fit["best_epoch"] != best["epoch"]:
        raise ValueError("Checkpoint was not selected exclusively by validation Rank IC")
    checkpoint = TrainedCandidate.load(folder / "checkpoint", threads=1)
    if (checkpoint.config != recipe or checkpoint.seed != seed
            or checkpoint.best_epoch != fit["best_epoch"]
            or checkpoint.parameter_count != fit["parameter_count"]):
        raise ValueError("Numerical checkpoint does not agree with its fit receipt")
    frame = read_predictions(folder / "validation_predictions.csv")
    metrics, _, _ = _score(frame.score, frame.label)
    for key in ("rank_ic", "ic", "rmse"):
        if not np.isclose(metrics[key], fit["validation"][key], rtol=RTOL, atol=ATOL):
            raise ValueError("Validation metrics do not reproduce from saved forecasts")
    return fit


def lock_checkpoints(cell, protocol, model_name, fold):
    """Require the complete seed roster; this runs before any test preparation."""
    seeds = protocol["config"]["seeds"]
    files = {}
    for seed in seeds:
        folder = cell / "fits" / f"seed-{seed}"
        verify_fit(folder, protocol, model_name, fold, seed)
        files[f"seed-{seed}"] = sha(folder / "fit_complete.json")
    design = {"protocol_sha256": protocol["identity_sha256"], "fold": fold["id"],
              "model": model_name, "seeds": seeds, "fit_completions": files,
              "selection_label_available_through": fold["selection_label_available_through"],
              "test_start": fold["segments"]["test"][0]}
    lock_path = cell / "selection_lock.json"
    if lock_path.exists():
        lock = read(lock_path)
        if {k: v for k, v in lock.items() if k != "locked_at_utc"} != design:
            raise ValueError("Checkpoint selection changed after test release")
    else:
        _save_json(lock_path, {**design, "locked_at_utc": _now()})
    return read(lock_path)


def run_cell(provider, root, protocol, model_name, fold):
    config = protocol["config"]
    cell = root / fold["id"] / model_name
    cell.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cell / ".run.lock"), timeout=0):
        if (cell / "complete.json").exists():
            return verify_cell(root, protocol, model_name, fold)
        recipe = protocol["resolved_candidates"][model_name]
        dataset = None
        for seed in config["seeds"]:
            folder = cell / "fits" / f"seed-{seed}"
            if (folder / "fit_complete.json").exists():
                verify_fit(folder, protocol, model_name, fold, seed)
                continue
            if (cell / "selection_lock.json").exists():
                raise ValueError("Cannot train after this cell's test release")
            if folder.exists():
                destination = cell / "interrupted" / f"seed-{seed}-{pd.Timestamp.now().value}"
                destination.parent.mkdir(parents=True, exist_ok=True)
                folder.rename(destination)
            if dataset is None:
                dataset = prepare_dataset(provider, fold, cell / "runtime/train",
                                          sequence_length=recipe["sequence_length"], evaluation=False)
                if set(dataset.segments) != {"train", "valid"}:
                    raise ValueError("Training handler must exclude test data")
            fitted = train_candidate(dataset, recipe, seed=seed, max_epochs=config["epochs"],
                                     threads=config["num_threads"], device=config["device"])
            fit = _record_fit(fitted, folder, dataset, save_weights=True)
            expected_count = config["models"][model_name]["expected_parameters"]
            if fit["parameter_count"] != expected_count:
                raise ValueError("Actual parameter count differs from the frozen recipe")
            _save_json(folder / "fit_complete.json", {
                "identity": {"protocol_sha256": protocol["identity_sha256"],
                             "fold": fold["id"], "model": model_name, "seed": seed},
                "files": _fit_manifest(folder),
            })
            print(json.dumps({"phase": "fit_complete", "fold": fold["id"],
                              "model": model_name, "seed": seed,
                              "validation_rank_ic": fit["validation"]["rank_ic"],
                              "fit_seconds": fit["fit_seconds"]}), flush=True)
            del fitted
        del dataset
        gc.collect()
        lock_checkpoints(cell, protocol, model_name, fold)
        # Selection is immutable before the first operation capable of reading test.
        dataset = prepare_dataset(provider, fold, cell / "runtime/evaluation",
                                  sequence_length=recipe["sequence_length"], evaluation=True)
        labels = _labels(dataset, "test")
        test_frames, valid_frames, seed_metrics = [], [], []
        for seed in config["seeds"]:
            folder = cell / "fits" / f"seed-{seed}"
            fitted = TrainedCandidate.load(folder / "checkpoint", threads=config["num_threads"])
            predictions = fitted.predict(dataset, "test")
            metrics, daily, joined = _score(predictions, labels)
            joined = joined.sort_index()
            test_frames.append(joined)
            valid_frames.append(read_predictions(folder / "validation_predictions.csv"))
            seed_dir = cell / "test" / f"seed-{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            save_predictions(seed_dir / "predictions.csv.gz", joined)
            daily.to_csv(seed_dir / "daily_ic.csv", float_format="%.17g")
            _save_json(seed_dir / "metrics.json", metrics)
            seed_metrics.append({"seed": seed, **metrics})
            del fitted
        del dataset
        gc.collect()
        combined = ensemble(test_frames)
        valid_combined = ensemble(valid_frames)
        save_predictions(cell / "test_predictions.csv.gz", combined)
        save_predictions(cell / "validation_predictions.csv.gz", valid_combined)
        metrics, daily, _ = _score(combined.score, combined.label)
        valid_metrics, _, _ = _score(valid_combined.score, valid_combined.label)
        daily.to_csv(cell / "test_daily_ic.csv", float_format="%.17g")
        pd.DataFrame(fold["test_signal_clock"]).to_csv(cell / "test_signal_clock.csv", index=False)
        _save_json(cell / "prediction_provenance.json", {
            "protocol_sha256": protocol["identity_sha256"], "fold": fold["id"], "model": model_name,
            "label": LABEL, "label_unit": "raw fractional close return",
            "signal_timestamp": "feature observation day; not shifted for Qlib",
            "train_label_available_through": fold["train_label_available_through"],
            "selection_label_available_through": fold["selection_label_available_through"],
            "test_bounds": fold["segments"]["test"], "policy_role": fold["policy_role"],
            "test_predictions_eligible_for_policy_stage": True,
            "validation_predictions_eligible_for_policy_training": False,
            "reason": "Forecaster validation selects epochs; only the later test forecasts "
                      "have both training and model selection completed before their first signal.",
            "selection_lock_sha256": sha(cell / "selection_lock.json"),
            "test_predictions_sha256": sha(cell / "test_predictions.csv.gz"),
            "historical_limitation": config["interpretation"],
            "episode_boundary": "Reset portfolio/cash across noncontiguous year windows.",
        })
        result = {"fold": fold["id"], "model": model_name, "status": "completed",
                  "protocol_sha256": protocol["identity_sha256"], "seeds": config["seeds"],
                  "parameter_count": config["models"][model_name]["expected_parameters"],
                  "ensemble_test": metrics, "ensemble_validation": valid_metrics,
                  "seed_test_metrics": seed_metrics, "completed_at_utc": _now(),
                  "interpretation": config["interpretation"]}
        _save_json(cell / "result.json", result)
        manifest = {p.relative_to(cell).as_posix(): sha(p) for p in sorted(cell.rglob("*"))
                    if p.is_file() and not set(p.relative_to(cell).parts)
                    & {"runtime", "interrupted"} and p.name not in {".run.lock", "complete.json"}}
        _save_json(cell / "complete.json", {"protocol_sha256": protocol["identity_sha256"],
                                            "files": manifest})
        audit = verify_cell(root, protocol, model_name, fold)
        print(json.dumps({"phase": "cell_verified", "fold": fold["id"], "model": model_name,
                          "ensemble_test_rank_ic": metrics["rank_ic"]}), flush=True)
        return audit


def verify_cell(root, protocol, model_name, fold):
    cell = root / fold["id"] / model_name
    complete, result = read(cell / "complete.json"), read(cell / "result.json")
    if complete["protocol_sha256"] != protocol["identity_sha256"]:
        raise ValueError("Completed cell belongs to a different protocol")
    for name, expected in complete["files"].items():
        path = (cell / name).resolve()
        if not path.is_relative_to(cell.resolve()) or sha(path) != expected:
            raise ValueError("Cell artifact hash mismatch")
    lock = lock_checkpoints(cell, protocol, model_name, fold)
    if (result["protocol_sha256"] != protocol["identity_sha256"]
            or result["fold"] != fold["id"] or result["model"] != model_name
            or result["seeds"] != protocol["config"]["seeds"]):
        raise ValueError("Cell result roster differs")
    provenance = read(cell / "prediction_provenance.json")
    if (provenance["selection_lock_sha256"] != sha(cell / "selection_lock.json")
            or provenance["test_predictions_sha256"] != sha(cell / "test_predictions.csv.gz")
            or provenance["selection_label_available_through"]
            != fold["selection_label_available_through"]
            or provenance["policy_role"] != fold["policy_role"]):
        raise ValueError("Prediction provenance does not match its locked fit")
    assert_time_fences(fold)
    frames = [read_predictions(cell / "test" / f"seed-{seed}" / "predictions.csv.gz")
              for seed in lock["seeds"]]
    expected = ensemble(frames)
    actual = read_predictions(cell / "test_predictions.csv.gz")
    check_matching_frames([expected, actual])
    np.testing.assert_allclose(actual.score, expected.score, rtol=RTOL, atol=ATOL)
    for frame, recorded in zip(frames, result["seed_test_metrics"], strict=True):
        metrics, _, _ = _score(frame.score, frame.label)
        for key in ("ic", "rank_ic", "rmse"):
            if not np.isclose(metrics[key], recorded[key], rtol=RTOL, atol=ATOL):
                raise ValueError("Seed test metrics do not reproduce")
    metrics, daily, _ = _score(actual.score, actual.label)
    expected_dates = pd.DatetimeIndex([r["datetime"] for r in fold["test_signal_clock"]])
    if not actual.index.get_level_values("datetime").unique().equals(expected_dates):
        raise ValueError("Test prediction dates differ from the registered session roster")
    for key in ("ic", "rank_ic", "rmse"):
        if not np.isclose(metrics[key], result["ensemble_test"][key], rtol=RTOL, atol=ATOL):
            raise ValueError("Ensemble test metrics do not reproduce")
    return {"status": "verified", "fold": fold["id"], "model": model_name,
            "test": metrics, "parameter_count": result["parameter_count"],
            "seed_fits": len(frames), "inference_replayed_in_audit": False}


def aggregate(root):
    protocol = read(root / "protocol.json")
    design = {k: v for k, v in protocol.items() if k not in {"identity_sha256", "registered_at_utc"}}
    if _digest(design) != protocol["identity_sha256"]:
        raise ValueError("Protocol digest does not reproduce")
    for name, expected in protocol["source_sha256"].items():
        if sha(root / "source" / name) != expected:
            raise ValueError("Archived source hash mismatch")
    audits, comparisons = [], []
    for fold in protocol["folds"]:
        pair = {}
        for name in MODELS:
            audit = verify_cell(root, protocol, name, fold)
            audits.append(audit)
            pair[name] = read_predictions(root / fold["id"] / name / "test_predictions.csv.gz")
        check_matching_frames([pair["mixer"], pair["moe"]])
        daily = {name: _score(frame.score, frame.label)[1] for name, frame in pair.items()}
        interval = _paired_interval(daily["mixer"].rank_ic, daily["moe"].rank_ic)
        comparisons.append({"fold": fold["id"], "mixer_minus_moe_daily_rank_ic": interval})
    if sum(row["seed_fits"] for row in audits) != protocol["config"]["expected_fits"]:
        raise ValueError("The full registered 40-fit roster is incomplete")
    rows = [{"fold": row["fold"], "model": row["model"],
             "parameters": row["parameter_count"], **row["test"]} for row in audits]
    pd.DataFrame(rows).to_csv(root / "ensemble_results.csv", index=False)
    result = {"status": "complete_verified", "protocol_sha256": protocol["identity_sha256"],
              "fits": sum(row["seed_fits"] for row in audits), "cells": audits,
              "paired_comparisons": comparisons, "aggregated_at_utc": _now(),
              "interpretation": protocol["config"]["interpretation"],
              "selection": "No recipe or portfolio strategy is selected using these test metrics."}
    _save_json(root / "result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--provider", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/temporal_generalization"))
    parser.add_argument("--fold", choices=["2019", "2021", "2023", "2025"])
    parser.add_argument("--model", choices=list(MODELS))
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--register-only", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    config = read(args.config)
    if args.validate_config:
        validate_config(config)
        print(json.dumps({"status": "config_valid", "expected_fits": config["expected_fits"]}))
        return 0
    root = args.output.expanduser().resolve()
    if args.aggregate:
        print(json.dumps(aggregate(root), indent=2))
        return 0
    if args.verify:
        protocol = read(root / "protocol.json")
    else:
        if args.provider is None:
            parser.error("--provider is required for registration or execution")
        provider = args.provider.expanduser().resolve()
        if provider == root or provider in root.parents or root in provider.parents:
            raise ValueError("Provider and output directories must be separate")
        protocol = register(provider, root, config, args.config.resolve())
    if args.register_only:
        print(json.dumps({"status": "registered", "identity": protocol["identity_sha256"],
                          "folds": protocol["folds"]}, indent=2))
        return 0
    for fold in protocol["folds"]:
        if args.fold is not None and fold["id"] != args.fold:
            continue
        for name in MODELS:
            if args.model is not None and name != args.model:
                continue
            action = verify_cell(root, protocol, name, fold) if args.verify else run_cell(
                provider, root, protocol, name, fold)
            print(json.dumps(action, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
