"""Matched, opt-in Part 4 neural experiments on one frozen Qlib vintage.

All variants are declared before fitting. Checkpoints and the winning variant
are chosen using validation only, before any historical test dataset is built.
The historical period is exploratory and never authorizes live promotion.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock

from financial_ts.hpo import _code_identity, _digest, _now, _paired_interval, _save_json
from financial_ts.part4_data import HORIZONS, make_part4_folds, prepare_part4_dataset
from financial_ts.part4_provenance import immutable_source_identity, protocol_identity_fields
from financial_ts.workflow import _provider_fingerprint, _read_calendar

BASELINE = {
    "architecture": "multiscale_residual_mixer",
    "d_feat": 157,
    "d_model": 32,
    "nhead": 2,
    "num_layers": 1,
    "dropout": 0.0,
    "architecture_kwargs": {},
    "sequence_length": 32,
    "optimizer": "muon",
    "lr": 0.000589898886829059,
    "weight_decay": 0.0,
    "decay_mode": "selective",
    "batch_size": 256,
    "loss": "huber",
    "huber_delta": 0.25201303004629527,
    "grad_clip": 2.0,
    "schedule": "constant",
    "warmup_fraction": 0.0,
    "min_lr_ratio": 0.05,
    "beta1": 0.9,
    "beta2": 0.98,
    "momentum": 0.95,
    "aux_loss_weight": 0.01,
    "muon_lr": 0.0010372401839298237,
    "muon_adjust_lr_fn": None,
    "batching": "date",
    "ranking_weight": 0.1,
    "ranking_temperature": 1.0,
}


def experiment_arms():
    """A fixed factorial-style screen, with single-change paired comparisons."""
    from financial_ts.part4_training import resolve_part4_config

    recipes = {
        "mixer_muon": ({}, (1,), "Retrained published Mixer recipe with common date batches"),
        "mixer_adamw_matched": (
            {"optimizer": "adamw_matched"},
            (1,),
            "Only hidden-weight update changes; parameter groups and rates match Muon",
        ),
        "transformer": (
            {"architecture": "transformer", "num_layers": 2, "optimizer": "adamw"},
            (1,),
            "Transformer reference under common data, objective and epoch budget",
        ),
        "mixer_moe": (
            {"architecture": "mixer_moe", "architecture_kwargs": {"num_experts": 3}},
            (1,),
            "Multiscale temporal representation with feature-regime expert routing",
        ),
        "looped_mixer": (
            {"architecture": "looped_mixer", "architecture_kwargs": {"loop_steps": 3}},
            (1,),
            "Three passes through exactly the same Mixer block parameters",
        ),
        "mixer_rank_01": (
            {"loss": "huber_rank", "ranking_weight": 0.1},
            (1,),
            "Huber plus same-date pairwise logistic ranking, weight 0.1",
        ),
        "mixer_rank_03": (
            {"loss": "huber_rank", "ranking_weight": 0.3},
            (1,),
            "Huber plus same-date pairwise logistic ranking, weight 0.3",
        ),
        "mixer_multihorizon": (
            {},
            HORIZONS,
            "One shared Mixer backbone with 1/5/10-session return heads",
        ),
        "combined": (
            {
                "architecture": "looped_mixer_moe",
                "architecture_kwargs": {
                    "num_experts": 3,
                    "loop_steps": 3,
                },
                "loss": "huber_rank",
                "ranking_weight": 0.1,
            },
            HORIZONS,
            "Joint hybrid, shared loops, ranking and multiple return horizons",
        ),
    }
    return {
        name: {
            "config": resolve_part4_config(copy.deepcopy(BASELINE) | changes),
            "horizons": list(horizons),
            "purpose": purpose,
        }
        for name, (changes, horizons, purpose) in recipes.items()
    }


def validate_part4_config(config):
    config = copy.deepcopy(config)
    required = {
        "name",
        "release",
        "test_end_requested",
        "train_sessions",
        "valid_sessions",
        "test_sessions",
        "validation_folds",
        "warmup_sessions",
        "sequence_length",
        "epochs",
        "seeds",
        "num_threads",
        "device",
    }
    if not isinstance(config, dict) or set(config) != required:
        raise ValueError("Part 4 configuration has missing or unknown fields")
    if not isinstance(config["name"], str) or not re.fullmatch(r"[A-Za-z0-9_-]+", config["name"]):
        raise ValueError("Study name must contain only letters, digits, underscores or hyphens")
    for key in required - {"name", "release", "test_end_requested", "seeds", "device"}:
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["sequence_length"] != BASELINE["sequence_length"]:
        raise ValueError("This matched experiment fixes sequence_length=32")
    if config["warmup_sessions"] < 64:
        raise ValueError("Feature warmup must include at least 64 observed sessions")
    seeds = config["seeds"]
    if (
        not isinstance(seeds, list)
        or not seeds
        or len(seeds) != len(set(seeds))
        or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
    ):
        raise ValueError("Seeds must be distinct integers in [0,2**32)")
    if config["device"] not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
    for key in ("release", "test_end_requested"):
        date = pd.Timestamp(config[key])
        if date.tz is not None or str(date.date()) != config[key]:
            raise ValueError(f"{key} must be YYYY-MM-DD")
    if config["release"] != "2026-11-26":
        raise ValueError("This Part 4 study uses the frozen 2026-11-26 release")
    return config


def _versions():
    return {
        name: importlib.metadata.version(name)
        for name in ("torch", "pyqlib", "numpy", "pandas", "scipy")
    }


def register_part4(provider, output, config):
    metadata = json.loads((provider / "metadata.json").read_text())
    if (
        metadata.get("source") != "chenditc/investment_data"
        or metadata.get("synthetic")
        or metadata.get("release_tag") != config["release"]
    ):
        raise ValueError("The declared verified real chenditc release is required")
    calendar = _read_calendar(provider)
    if str(calendar[-1].date()) != metadata.get("target_trade_date"):
        raise ValueError("Observed calendar and source metadata disagree")
    identity = {
        "schema_version": 1,
        "config": config,
        "arms": experiment_arms(),
        "folds": make_part4_folds(calendar, config),
        "provider": _provider_fingerprint(provider),
        "source": immutable_source_identity(metadata),
        "code": _code_identity(),
        "packages": _versions(),
        "selection": "Maximum equally weighted mean validation 1-day daily RankIC over "
        "all declared folds and seeds; ties: fewer parameters, then arm name. "
        "Checkpoint choice uses the same validation metric.",
        "ensemble": "Arithmetic mean of raw-return seed predictions on the final fold",
        "test_policy": "All nine predeclared variants evaluated after one global selection "
        "lock; no test-driven reranking, tuning or promotion",
        "comparisons": {
            "optimizer": ["mixer_muon", "mixer_adamw_matched"],
            "hybrid": ["mixer_moe", "mixer_muon"],
            "looping": ["looped_mixer", "mixer_muon"],
            "ranking_01": ["mixer_rank_01", "mixer_muon"],
            "ranking_03": ["mixer_rank_03", "mixer_muon"],
            "multi_horizon": ["mixer_multihorizon", "mixer_muon"],
            "combined": ["combined", "mixer_muon"],
        },
        "normalization": "Features and each target head fit on training observations only",
        "batching": "Every arm uses the same shuffled complete dates and 1-day label mask",
        "historical_status": "Exploratory reused historical period; not prospective evidence",
        "live_promotion_allowed": False,
    }
    digest = _digest(identity)
    path = output / "protocol.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if existing.get("identity_sha256") != digest:
            raise ValueError("Part 4 data/code/config/packages changed; choose a new study output")
        return existing
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    protocol = {
        **identity,
        "identity_sha256": digest,
        "registered_at_utc": _now(),
        "source_acquisition": metadata,
        "source_commit": commit.stdout.strip(),
        "hardware": {"platform": platform.platform(), "logical_cpus": os.cpu_count()},
    }
    _save_json(path, protocol)
    return protocol


def _fit_path(output, name, fold, seed):
    return output / "fits" / name / fold["id"] / f"seed-{seed}"


def _label_frame(dataset, segment):
    from qlib.data.dataset.handler import DataHandlerLP

    frame = dataset.handler.fetch(
        dataset.segments[segment], col_set="label", data_key=DataHandlerLP.DK_I
    )
    frame.columns = [f"return_{h}d" for h in HORIZONS]
    if not frame.index.is_unique:
        raise ValueError("Labels have duplicate endpoints")
    return frame


def _score_frame(prediction, labels):
    """Score masks consistently and retain undefined correlation-day counts."""
    if not prediction.index.is_unique or not len(prediction):
        raise ValueError("Predictions need unique nonempty endpoints")
    if not np.isfinite(prediction.to_numpy()).all():
        raise ValueError("Predictions must all be finite")
    labels = labels.reindex(prediction.index)
    daily_rows, per_horizon = [], {}
    for column in prediction:
        y, p = labels[column], prediction[column]
        valid = np.isfinite(y.to_numpy())
        frame = pd.DataFrame({"score": p, "label": y})
        scores, ics = [], []
        missing_days = constant_target_days = constant_prediction_days = 0
        for date, day in frame.groupby(level="datetime", sort=True):
            available = day[np.isfinite(day.label)]
            rank_ic = ic = None
            if len(available) < 2:
                missing_days += 1
            elif available.label.nunique() < 2:
                constant_target_days += 1
            elif available.score.nunique() < 2:
                rank_ic = ic = 0.0
                constant_prediction_days += 1
            else:
                rank_ic = float(available.score.corr(available.label, method="spearman"))
                ic = float(available.score.corr(available.label))
            if rank_ic is not None:
                scores.append(rank_ic)
                ics.append(ic)
            daily_rows.append(
                {
                    "datetime": str(pd.Timestamp(date).date()),
                    "horizon": column,
                    "rank_ic": rank_ic,
                    "ic": ic,
                    "available": len(available),
                    "missing": len(day) - len(available),
                }
            )
        per_horizon[column] = {
            "rank_ic": float(np.mean(scores)) if scores else None,
            "ic": float(np.mean(ics)) if ics else None,
            "rank_ic_days": len(scores),
            "rmse": float(np.sqrt(np.mean((p.to_numpy()[valid] - y.to_numpy()[valid]) ** 2)))
            if valid.any()
            else None,
            "mae": float(np.mean(np.abs(p.to_numpy()[valid] - y.to_numpy()[valid])))
            if valid.any()
            else None,
            "zero_return_rmse": float(np.sqrt(np.mean(y.to_numpy()[valid] ** 2)))
            if valid.any()
            else None,
            "evaluated_count": int(valid.sum()),
            "missing_labels": int((~valid).sum()),
            "undefined_small_days": missing_days,
            "constant_target_days": constant_target_days,
            "constant_prediction_days": constant_prediction_days,
        }
    primary = per_horizon["return_1d"]
    return {**primary, "per_horizon": per_horizon}, pd.DataFrame(daily_rows)


def _write_predictions(folder, prefix, prediction, labels):
    metrics, daily = _score_frame(prediction, labels)
    joined = prediction.add_prefix("score_").join(labels.add_prefix("label_"))
    joined.to_csv(
        folder / f"{prefix}_predictions.csv.gz",
        compression={"method": "gzip", "mtime": 0},
        float_format="%.12g",
    )
    daily.to_csv(folder / f"{prefix}_daily.csv", index=False, float_format="%.12g")
    return metrics, daily


def train_part4(protocol, provider, output, names=None):
    from financial_ts.part4_training import train_part4_candidate

    cfg, arms = protocol["config"], protocol["arms"]
    names = list(arms) if names is None else list(names)
    if not names or len(set(names)) != len(names) or set(names) - set(arms):
        raise ValueError("Training arm names must be a distinct subset of the protocol")
    for fold in protocol["folds"]:
        pending = [
            (name, seed)
            for name in names
            for seed in cfg["seeds"]
            if not (_fit_path(output, name, fold, seed) / "fit.json").exists()
        ]
        if not pending:
            continue
        dataset, task = prepare_part4_dataset(
            provider,
            fold,
            cfg | {"output_dir": str(output)},
            evaluation=False,
        )
        _save_json(output / "tasks" / f"{fold['id']}-train.json", task)
        valid_labels = _label_frame(dataset, "valid")
        for name, seed in pending:
            arm = arms[name]
            folder = _fit_path(output, name, fold, seed)
            if folder.exists():
                archived = output / "interrupted" / name / fold["id"]
                archived.mkdir(parents=True, exist_ok=True)
                folder.rename(archived / f"seed-{seed}-{time.time_ns()}")
            folder.mkdir(parents=True)
            print(f"Part4 fit {name} {fold['id']} seed={seed}", flush=True)

            def progress(epoch, metrics):
                _save_json(folder / "progress.json", {"epoch": epoch, "metrics": metrics})
                print(
                    f"  epoch {epoch}/{cfg['epochs']} valid RankIC="
                    f"{metrics.get('rank_ic', metrics.get('best_rank_ic'))}",
                    flush=True,
                )

            try:
                fitted = train_part4_candidate(
                    dataset,
                    arm["config"],
                    horizons=tuple(arm["horizons"]),
                    seed=seed,
                    max_epochs=cfg["epochs"],
                    threads=cfg["num_threads"],
                    device=cfg["device"],
                    epoch_callback=progress,
                )
                prediction = fitted.predict(dataset, "valid")
                metrics, _ = _write_predictions(folder, "validation", prediction, valid_labels)
                if metrics["rank_ic"] is None or not math.isfinite(metrics["rank_ic"]):
                    raise ValueError("No finite validation 1-day RankIC")
                checkpoint = fitted.save(folder / "checkpoint")
                record = {
                    "protocol_sha256": protocol["identity_sha256"],
                    "arm": name,
                    "fold": fold["id"],
                    "seed": seed,
                    "config": fitted.config,
                    "horizons": arm["horizons"],
                    "validation": metrics,
                    "parameter_count": fitted.parameter_count,
                    "best_epoch": fitted.best_epoch,
                    "optimizer_steps": fitted.optimizer_steps,
                    "fit_seconds": fitted.fit_seconds,
                    "initial_state_sha256": fitted.initial_state_sha256,
                    "batch_order_sha256": fitted.batch_order_sha256,
                    "training_endpoints_labels_sha256": fitted.training_endpoints_labels_sha256,
                    "optimizer_groups": fitted.optimizer_groups,
                    "history": fitted.history,
                    "target_mean": fitted.target_mean.tolist(),
                    "target_std": fitted.target_std.tolist(),
                    "training_target_counts": fitted.training_target_counts,
                    "checkpoint_weights_sha256": checkpoint["weights_sha256"],
                    "completed_at_utc": _now(),
                }
                _save_json(folder / "fit.json", record)
            except Exception as exc:
                _save_json(
                    folder / "failure.json",
                    {"type": type(exc).__name__, "error": str(exc), "at_utc": _now()},
                )
                raise
    return {"status": "training_completed", "arms": names}


def collect_fits(protocol, output):
    rows, records = [], {}
    for name, arm in protocol["arms"].items():
        for fold in protocol["folds"]:
            for seed in protocol["config"]["seeds"]:
                folder = _fit_path(output, name, fold, seed)
                if not (folder / "fit.json").exists():
                    raise ValueError(f"Missing declared fit: {name}/{fold['id']}/seed-{seed}")
                record = json.loads((folder / "fit.json").read_text())
                if (
                    record["protocol_sha256"] != protocol["identity_sha256"]
                    or record["config"] != arm["config"]
                    or record["horizons"] != arm["horizons"]
                    or record["arm"] != name
                    or record["fold"] != fold["id"]
                    or record["seed"] != seed
                ):
                    raise ValueError(f"Fit identity mismatch: {folder}")
                weights = folder / "checkpoint" / "weights.npz"
                if (
                    hashlib.sha256(weights.read_bytes()).hexdigest()
                    != record["checkpoint_weights_sha256"]
                ):
                    raise ValueError(f"Checkpoint checksum mismatch: {folder}")
                metadata = json.loads((folder / "checkpoint" / "metadata.json").read_text())
                metadata_keys = (
                    "config",
                    "horizons",
                    "seed",
                    "best_epoch",
                    "parameter_count",
                    "optimizer_steps",
                    "initial_state_sha256",
                    "batch_order_sha256",
                    "training_endpoints_labels_sha256",
                    "optimizer_groups",
                    "history",
                    "target_mean",
                    "target_std",
                    "training_target_counts",
                )
                if (
                    metadata.get("format") != "financial_ts.part4_training.npz"
                    or metadata.get("weights_sha256") != record["checkpoint_weights_sha256"]
                    or any(metadata.get(key) != record.get(key) for key in metadata_keys)
                ):
                    raise ValueError(f"Checkpoint metadata differs from fit receipt: {folder}")
                means, scales = np.asarray(record["target_mean"]), np.asarray(record["target_std"])
                if (
                    means.shape != (len(arm["horizons"]),)
                    or scales.shape != means.shape
                    or not np.isfinite(means).all()
                    or not np.isfinite(scales).all()
                    or (scales <= 0).any()
                ):
                    raise ValueError(f"Invalid per-head normalization: {folder}")
                records[name, fold["id"], seed] = record
                rows.append(
                    {
                        "arm": name,
                        "fold": fold["id"],
                        "seed": seed,
                        "rank_ic": record["validation"]["rank_ic"],
                        "rmse": record["validation"]["rmse"],
                        "parameters": record["parameter_count"],
                        "optimizer_steps": record["optimizer_steps"],
                        "fit_seconds": record["fit_seconds"],
                    }
                )
    return pd.DataFrame(rows), records


def _read_saved_predictions(path):
    frame = pd.read_csv(path)
    frame["datetime"] = pd.to_datetime(frame.datetime)
    frame = frame.set_index(["datetime", "instrument"])
    scores = frame.filter(like="score_").rename(columns=lambda col: col[6:])
    labels = frame.filter(like="label_").rename(columns=lambda col: col[6:])
    return scores, labels


def _verify_metrics(expected, actual, context):
    if set(expected["per_horizon"]) != set(actual["per_horizon"]):
        raise ValueError(f"Recomputed horizon coverage disagrees: {context}")
    for horizon in expected["per_horizon"]:
        for metric in ("rank_ic", "rmse", "mae", "evaluated_count", "missing_labels"):
            left, right = (
                expected["per_horizon"][horizon][metric],
                actual["per_horizon"][horizon][metric],
            )
            if left is None or right is None:
                matches = left is right
            else:
                matches = np.isclose(left, right, atol=1e-9, rtol=1e-7)
            if not matches:
                raise ValueError(f"Recomputed {horizon}/{metric} disagrees: {context}")


def paired_optimizer_audit(protocol, records):
    checks = []
    for fold in protocol["folds"]:
        for seed in protocol["config"]["seeds"]:
            left, right = [
                records[name, fold["id"], seed] for name in ("mixer_muon", "mixer_adamw_matched")
            ]
            keys = (
                "initial_state_sha256",
                "batch_order_sha256",
                "training_endpoints_labels_sha256",
                "optimizer_steps",
                "parameter_count",
            )
            comparisons = {key: left[key] == right[key] for key in keys}

            def partition(record):
                return sorted(
                    (tuple(sorted(g["parameter_names"])), g["learning_rate"], g["weight_decay"])
                    for g in record["optimizer_groups"]
                )

            comparisons["parameter_groups_and_rates"] = partition(left) == partition(right)
            if not all(comparisons.values()):
                raise ValueError(
                    f"Unmatched optimizer comparison: {fold['id']}/{seed}: {comparisons}"
                )
            checks.append({"fold": fold["id"], "seed": seed, **comparisons})
    return {
        "status": "passed",
        "pairs": checks,
        "interpretation": "Same initialization/data/order/steps/groups/rates; hidden update "
        "is Muon versus AdamW. Other parameters use identical AdamW.",
    }


def _selection_payload(protocol, output):
    frame, records = collect_fits(protocol, output)
    audit = paired_optimizer_audit(protocol, records)
    ranking = []
    for name, group in frame.groupby("arm"):
        if not np.isfinite(group.rank_ic).all():
            raise ValueError("Validation contains undefined selection metrics")
        ranking.append(
            {
                "arm": name,
                "mean_validation_rank_ic": float(group.rank_ic.mean()),
                "std_fold_seed_rank_ic": float(group.rank_ic.std(ddof=0)),
                "mean_validation_rmse": float(group.rmse.mean()),
                "parameter_count": int(group.parameters.iloc[0]),
                "fits": len(group),
            }
        )
    ranking.sort(
        key=lambda row: (-row["mean_validation_rank_ic"], row["parameter_count"], row["arm"])
    )
    fit_hashes = {
        _fit_path(output, name, fold, seed).relative_to(output).as_posix(): hashlib.sha256(
            (_fit_path(output, name, fold, seed) / "fit.json").read_bytes()
        ).hexdigest()
        for name in protocol["arms"]
        for fold in protocol["folds"]
        for seed in protocol["config"]["seeds"]
    }
    return {
        "protocol_sha256": protocol["identity_sha256"],
        "selected": ranking[0]["arm"],
        "ranking": ranking,
        "test_used_for_selection": False,
        "optimizer_pair_audit": audit,
        "evaluated_arms": list(protocol["arms"]),
        "ensemble_seeds": protocol["config"]["seeds"],
        "fit_record_sha256": fit_hashes,
    }


def lock_selection(protocol, output):
    if (output / "selection_lock.json").exists():
        raise FileExistsError("Selection already locked; validate and reuse it")
    lock = {**_selection_payload(protocol, output), "locked_at_utc": _now()}
    frame, _ = collect_fits(protocol, output)
    frame.to_csv(output / "validation_fits.csv", index=False)
    _save_json(output / "selection_lock.json", lock)
    return lock


def validate_selection_lock(protocol, output, lock):
    """Require persisted, complete validation evidence before opening test data."""
    path = output / "selection_lock.json"
    if not path.is_file():
        raise ValueError("A persisted selection lock is required before evaluation")
    stored = json.loads(path.read_text())
    if stored != lock:
        raise ValueError("Supplied selection lock differs from persisted selection lock")
    expected = _selection_payload(protocol, output)
    if set(lock) != set(expected) | {"locked_at_utc"} or any(
        lock.get(key) != value for key, value in expected.items()
    ):
        raise ValueError("Selection lock disagrees with the complete declared validation fits")
    timestamp = pd.Timestamp(lock["locked_at_utc"])
    if timestamp.tz is None or timestamp > pd.Timestamp.now(tz="UTC"):
        raise ValueError("Selection lock timestamp must be an existing UTC instant")


def evaluate_part4(protocol, provider, output, lock):
    from financial_ts.part4_training import Part4TrainedCandidate

    cfg, fold = protocol["config"], protocol["folds"][-1]
    validate_selection_lock(protocol, output, lock)
    started = _now()
    dataset, task = prepare_part4_dataset(
        provider, fold, cfg | {"output_dir": str(output)}, evaluation=True
    )
    _save_json(output / "tasks" / "evaluation.json", task)
    labels = _label_frame(dataset, "test")
    summaries, daily_scores = {}, {}
    predictions_root = output / "evaluation"
    predictions_root.mkdir(exist_ok=True)
    for name in lock["evaluated_arms"]:
        members = []
        for seed in cfg["seeds"]:
            model = Part4TrainedCandidate.load(
                _fit_path(output, name, fold, seed) / "checkpoint",
                device=cfg["device"],
                threads=cfg["num_threads"],
            )
            predicted = model.predict(dataset, "test")
            if members and (
                not predicted.index.equals(members[0].index)
                or not predicted.columns.equals(members[0].columns)
            ):
                raise ValueError("Seed prediction endpoints or horizons differ")
            members.append(predicted)
        prediction = sum(members) / len(members)
        metrics, daily = _write_predictions(predictions_root, name, prediction, labels)
        summaries[name] = metrics
        one_day = daily[daily.horizon == "return_1d"].set_index("datetime").rank_ic
        daily_scores[name] = one_day
    comparisons = {}
    for name, (left, right) in protocol["comparisons"].items():
        comparisons[name] = {
            "left": left,
            "right": right,
            **_paired_interval(daily_scores[left], daily_scores[right], block=11),
        }
    result = {
        "status": "completed",
        "selected": lock["selected"],
        "best_config": protocol["arms"][lock["selected"]],
        "validation_ranking": lock["ranking"],
        "test": summaries,
        "paired_test_rank_ic_intervals": comparisons,
        "optimizer_pair_audit": lock["optimizer_pair_audit"],
        "evaluation_started_at_utc": started,
        "completed_at_utc": _now(),
        "test_period": fold["segments"]["test"],
        "test_end_requested": cfg["test_end_requested"],
        "protocol_sha256": protocol["identity_sha256"],
        "selection_lock_sha256": hashlib.sha256(
            (output / "selection_lock.json").read_bytes()
        ).hexdigest(),
        "total_fits": len(protocol["arms"]) * len(protocol["folds"]) * len(cfg["seeds"]),
        "interpretation": "Fixed exploratory ablations on previously inspected historical data. "
        "Intervals are not multiplicity-adjusted; validation chose the model. "
        "No profitability, pristine holdout or prospective improvement claim.",
        "live_promotion_allowed": False,
    }
    _save_json(output / "result.json", result)
    return result


def run_part4(provider, output, config, *, phase="all", arms=None):
    """Resume whole completed fits only; source/data drift requires a new directory."""
    config = validate_part4_config(config)
    provider, output = Path(provider).expanduser().resolve(), Path(output).expanduser().resolve()
    if provider == output or provider in output.parents or output in provider.parents:
        raise ValueError("Provider and study output must be separate")
    if phase not in {"register", "train", "evaluate", "all"}:
        raise ValueError("phase must be register, train, evaluate or all")
    if arms is not None and phase != "train":
        raise ValueError("Arm subsets are allowed only for training shards")
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".part4.lock"), timeout=0):
        protocol = register_part4(provider, output, config)
        if phase == "register":
            return {"status": "registered", "protocol_sha256": protocol["identity_sha256"]}
        if (output / "result.json").exists():
            return json.loads((output / "result.json").read_text())
        if phase in {"all", "train"}:
            status = train_part4(protocol, provider, output, arms)
            if phase == "train":
                return status
        # Re-audit every expected fit even when resuming after selection.
        collect_fits(protocol, output)
        if (output / "selection_lock.json").exists():
            lock = json.loads((output / "selection_lock.json").read_text())
        else:
            lock = lock_selection(protocol, output)
        return evaluate_part4(protocol, provider, output, lock)


def package_part4(study, destination):
    """Publish portable complete evidence without copying provider/cache data."""
    study, destination = Path(study).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("Choose a new evidence destination")
    if study == destination or study in destination.parents or destination in study.parents:
        raise ValueError("Evidence destination must be separate from the study")
    protocol = json.loads((study / "protocol.json").read_text())
    result = json.loads((study / "result.json").read_text())
    if (
        result.get("status") != "completed"
        or result["protocol_sha256"] != protocol["identity_sha256"]
    ):
        raise ValueError("Only completed matching evidence can be packaged")
    collect_fits(protocol, study)
    if _code_identity() != protocol["code"]:
        raise ValueError(
            "Current source differs from the registered experiment; retain original source"
        )
    destination.mkdir(parents=True)
    names = [
        "protocol.json",
        "selection_lock.json",
        "result.json",
        "validation_fits.csv",
        "fits",
        "evaluation",
        "tasks",
    ]
    for name in names:
        source = study / name
        if source.is_dir():
            shutil.copytree(source, destination / name)
        else:
            shutil.copy2(source, destination / name)
    source_root = Path(__file__).parent
    for path in source_root.rglob("*.py"):
        target = destination / "source" / path.relative_to(source_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    files = {
        path.relative_to(destination).as_posix(): {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in sorted(destination.rglob("*"))
        if path.is_file()
    }
    _save_json(
        destination / "manifest.json",
        {"schema_version": 1, "files": files, "protocol_sha256": protocol["identity_sha256"]},
    )
    return verify_part4_evidence(destination)


def verify_part4_evidence(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    actual = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p != root / "manifest.json"
    }
    if actual != set(manifest["files"]):
        raise ValueError("Evidence file inventory mismatch")
    for name, expected in manifest["files"].items():
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError("Unsafe evidence path")
        if (
            path.stat().st_size != expected["bytes"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected["sha256"]
        ):
            raise ValueError(f"Evidence checksum mismatch: {name}")
    protocol = json.loads((root / "protocol.json").read_text())
    if protocol["identity_sha256"] != manifest["protocol_sha256"]:
        raise ValueError("Manifest protocol mismatch")
    identity = protocol_identity_fields(protocol)
    if _digest(identity) != protocol["identity_sha256"]:
        raise ValueError("Registered protocol identity checksum mismatch")
    sources = {
        path.relative_to(root / "source").as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (root / "source").rglob("*.py")
    }
    if sources != protocol["code"]:
        raise ValueError("Retained source differs from the registered code identity")
    frame, records = collect_fits(protocol, root)
    for (name, fold_id, seed), record in records.items():
        path = root / "fits" / name / fold_id / f"seed-{seed}" / "validation_predictions.csv.gz"
        scores, labels = _read_saved_predictions(path)
        recomputed, _ = _score_frame(scores, labels)
        _verify_metrics(record["validation"], recomputed, str(path))
    paired_optimizer_audit(protocol, records)
    lock = json.loads((root / "selection_lock.json").read_text())
    result = json.loads((root / "result.json").read_text())
    validate_selection_lock(protocol, root, lock)
    if (
        result["selection_lock_sha256"]
        != hashlib.sha256((root / "selection_lock.json").read_bytes()).hexdigest()
        or result["selected"] != lock["selected"]
        or lock["test_used_for_selection"]
        or result["protocol_sha256"] != protocol["identity_sha256"]
    ):
        raise ValueError("Evaluation and selection lock disagree")
    for name in protocol["arms"]:
        scores, labels = _read_saved_predictions(root / "evaluation" / f"{name}_predictions.csv.gz")
        metrics, _ = _score_frame(scores, labels)
        _verify_metrics(result["test"][name], metrics, name)
    return {
        "status": "verified",
        "files": len(actual),
        "fits": len(frame),
        "selected": result["selected"],
        "protocol_sha256": protocol["identity_sha256"],
    }
