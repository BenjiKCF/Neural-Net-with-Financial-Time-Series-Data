"""Conditional Bayesian search with a sealed historical evaluation interval.

This is an independent research workflow. It does not modify registered rolling
studies, model aliases, the prospective pilot, or the historical training code.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
import platform
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock

from financial_ts.catalog import NEURAL_MODELS, RESEARCH_NEURAL_MODELS
from financial_ts.workflow import (
    LABEL,
    LABEL_HORIZON,
    _json_ready,
    _prediction_statistics,
    _provider_fingerprint,
    _read_calendar,
    build_task,
    resolve_segments,
)


def _save_json(path, value):
    """Atomic receipts: a crash may leave a temporary file, never half a decision."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(_json_ready(value), stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _now():
    return pd.Timestamp.now(tz="UTC").isoformat()


def _code_identity():
    root = Path(__file__).parent
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*.py"))
    }


def incumbent_config():
    """Published Transformer recipe, evaluated under this study's common selection rule."""
    return {
        "architecture": "transformer",
        "d_model": 32,
        "nhead": 4,
        "num_layers": 2,
        "dropout": 0.1,
        "sequence_length": 32,
        "architecture_kwargs": {},
        "optimizer": "adamw",
        "lr": 0.001,
        "weight_decay": 0.0001,
        "decay_mode": "all",
        "batch_size": 512,
        "loss": "mse",
        "grad_clip": 1.0,
        "schedule": "constant",
        "warmup_fraction": 0.0,
        "min_lr_ratio": 0.1,
        "beta1": 0.9,
        "beta2": 0.999,
        "aux_loss_weight": 0.01,
    }


def validate_config(config):
    config = copy.deepcopy(config)
    required = {
        "name",
        "release",
        "test_end",
        "train_sessions",
        "valid_sessions",
        "test_sessions",
        "validation_folds",
        "warmup_sessions",
        "n_trials",
        "max_epochs",
        "min_resource",
        "confirmation_epochs",
        "top_k",
        "search_seed",
        "confirmation_seeds",
        "num_threads",
        "device",
        "pruner",
        "timeout_seconds",
        "space",
    }
    optional = {"reference_candidates", "confirmation_workers"}
    if not required <= set(config) or set(config) - required - optional:
        raise ValueError(f"HPO configuration fields differ: {sorted(set(config) ^ required)}")
    for key in (
        "train_sessions",
        "valid_sessions",
        "test_sessions",
        "validation_folds",
        "warmup_sessions",
        "n_trials",
        "max_epochs",
        "min_resource",
        "confirmation_epochs",
        "top_k",
        "num_threads",
        "timeout_seconds",
    ):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    if not isinstance(config["name"], str) or not config["name"].strip():
        raise ValueError("name must be a nonempty study name.")
    if config["pruner"] not in {"asha", "hyperband"}:
        raise ValueError("pruner must be asha or hyperband.")
    if config["device"] not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda.")
    workers = config.get("confirmation_workers", 1)
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("confirmation_workers must be an integer in [1,8].")
    if workers > 1 and config["device"] != "cpu":
        raise ValueError("Parallel confirmation currently requires CPU workers.")
    references = config.get("reference_candidates", {})
    if not isinstance(references, dict):
        raise ValueError("reference_candidates must map stable names to recipes.")
    if references:
        from financial_ts.hpo_training import resolve_config

        for name, candidate in references.items():
            if (
                not isinstance(name, str)
                or not re.fullmatch(r"reference_[a-z0-9_]+", name)
                or not isinstance(candidate, dict)
            ):
                raise ValueError("Reference IDs must match reference_[a-z0-9_]+.")
            config["reference_candidates"][name] = resolve_config(candidate)
    if config["min_resource"] > config["max_epochs"]:
        raise ValueError("min_resource cannot exceed max_epochs.")
    if config["confirmation_epochs"] < config["max_epochs"]:
        raise ValueError("Confirmation must reach at least the search epoch budget.")
    seeds = config["confirmation_seeds"]
    if not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("confirmation_seeds must be a nonempty distinct list.")
    if any(
        type(seed) is not int or not 0 <= seed < 2**32 for seed in [config["search_seed"], *seeds]
    ):
        raise ValueError("Seeds must be integers in [0,2**32).")
    space = config["space"]
    expected = {
        "architectures",
        "widths",
        "depths",
        "lookbacks",
        "heads",
        "optimizers",
        "losses",
        "batch_sizes",
        "dropouts",
        "schedules",
        "beta1",
        "beta2",
        "grad_clips",
    }
    if not isinstance(space, dict) or set(space) != expected:
        raise ValueError("space has missing or unknown dimensions.")
    for key, values in space.items():
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError(f"space.{key} must be a nonempty distinct list.")
    if set(space["architectures"]) - set((*NEURAL_MODELS, *RESEARCH_NEURAL_MODELS)):
        raise ValueError("Only implemented scratch sequence architectures are searchable.")
    if set(space["optimizers"]) - {"adamw", "radam", "sgd", "muon"}:
        raise ValueError("Unsupported optimizer.")
    if set(space["losses"]) - {"mse", "huber", "ic"}:
        raise ValueError("Unsupported loss.")
    if set(space["schedules"]) - {"constant", "cosine"}:
        raise ValueError("Unsupported learning-rate schedule.")
    for key in ("widths", "depths", "lookbacks", "heads", "batch_sizes"):
        if any(type(value) is not int or value < 1 for value in space[key]):
            raise ValueError(f"space.{key} must contain positive integers.")
    if any(width % (2 * heads) for width in space["widths"] for heads in space["heads"]):
        raise ValueError("All width/head combinations must have an even per-head dimension.")
    if config["warmup_sessions"] < max(60, *space["lookbacks"], 32):
        raise ValueError("Warmup must cover 60 factor sessions and every lookback.")
    if set(space["architectures"]) & set(RESEARCH_NEURAL_MODELS):
        if any(length < 32 or length % 32 for length in space["lookbacks"]):
            raise ValueError("2026 research lookbacks must be multiples of 32 sessions.")
    for key in ("dropouts", "beta1", "beta2"):
        if any(
            not isinstance(v, (float, int)) or not np.isfinite(v) or not 0 <= v < 1
            for v in space[key]
        ):
            raise ValueError(f"space.{key} must lie in [0,1).")
    if any(
        not isinstance(v, (float, int)) or not np.isfinite(v) or v <= 0 for v in space["grad_clips"]
    ):
        raise ValueError("Gradient clipping thresholds must be positive.")
    for key in ("release", "test_end"):
        value = pd.Timestamp(config[key])
        if value.tz is not None or str(value.date()) != config[key]:
            raise ValueError(f"{key} must be a canonical YYYY-MM-DD date.")
    return config


def make_validation_folds(calendar, config):
    """Two-session purges derive from the actual target's endpoint, not weekdays."""
    cal = pd.DatetimeIndex(calendar)
    if cal.empty or not cal.is_unique or not cal.is_monotonic_increasing or cal.hasnans:
        raise ValueError("The observed calendar must be sorted and unique.")
    end = cal.get_indexer([pd.Timestamp(config["test_end"])])[0]
    if end < 0 or end + LABEL_HORIZON >= len(cal):
        raise ValueError("test_end needs two subsequent observed sessions for labels.")
    test_start = end - config["test_sessions"] + 1
    valid_end = test_start - LABEL_HORIZON - 1
    folds = []
    for _ in range(config["validation_folds"]):
        valid_start = valid_end - config["valid_sessions"] + 1
        train_end = valid_start - LABEL_HORIZON - 1
        train_start = train_end - config["train_sessions"] + 1
        data_start = train_start - config["warmup_sessions"]
        if data_start < 0:
            raise ValueError("Not enough observed history for training and feature warmup.")
        segments = resolve_segments(
            cal,
            {
                "train": [str(cal[train_start].date()), str(cal[train_end].date())],
                "valid": [str(cal[valid_start].date()), str(cal[valid_end].date())],
                "test": [str(cal[test_start].date()), str(cal[end].date())],
            },
        )
        folds.append(
            {
                "segments": segments,
                "data_start": str(cal[data_start].date()),
                "tuning_data_end": str(cal[valid_end + LABEL_HORIZON].date()),
                "evaluation_data_end": str(cal[end + LABEL_HORIZON].date()),
            }
        )
        valid_end = valid_start - LABEL_HORIZON - 1
    return [{"id": f"fold-{i}", **fold} for i, fold in enumerate(reversed(folds))]


def sample_candidate(trial, space):
    """Conditional parameters only exist when the corresponding component uses them."""
    if trial.user_attrs.get("incumbent"):
        return incumbent_config()
    choose = trial.suggest_categorical
    architecture = choose("architecture", space["architectures"])
    optimizer = choose("optimizer", space["optimizers"])
    loss = choose("loss", space["losses"])
    schedule = choose("schedule", space["schedules"])
    config = {
        "architecture": architecture,
        "d_model": choose("d_model", space["widths"]),
        "num_layers": choose("num_layers", space["depths"]),
        "sequence_length": choose("sequence_length", space["lookbacks"]),
        "nhead": (
            min(space["heads"])
            if architecture
            in {"multiscale_residual_mixer", "regime_linear_moe", "spectral_regime_moe"}
            else choose("nhead", space["heads"])
        ),
        "dropout": choose("dropout", space["dropouts"]),
        "optimizer": optimizer,
        "loss": loss,
        "schedule": schedule,
        "batch_size": choose("batch_size", space["batch_sizes"]),
        "grad_clip": choose("grad_clip", space["grad_clips"]),
        "decay_mode": "selective",
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 0.1, log=True)
        if choose("use_weight_decay", [False, True])
        else 0.0,
        "aux_loss_weight": 0.01,
    }
    config["lr"] = trial.suggest_float(
        f"{optimizer}_lr",
        1e-3 if optimizer == "sgd" else 3e-5,
        0.1 if optimizer == "sgd" else 3e-3,
        log=True,
    )
    if optimizer != "sgd":
        config.update(beta1=choose("beta1", space["beta1"]), beta2=choose("beta2", space["beta2"]))
    if optimizer in {"sgd", "muon"}:
        config["momentum"] = choose(f"{optimizer}_momentum", [0.9, 0.95])
    if optimizer == "muon":
        config["muon_lr"] = trial.suggest_float("muon_hidden_lr", 1e-3, 0.1, log=True)
    if schedule == "cosine":
        config["warmup_fraction"] = choose("warmup_fraction", [0.0, 0.05, 0.1])
        config["min_lr_ratio"] = trial.suggest_float("min_lr_ratio", 0.01, 0.2, log=True)
    if loss == "huber":
        config["huber_delta"] = trial.suggest_float("huber_delta", 0.25, 2.0, log=True)
    if loss == "ic":
        config["ic_weight"] = trial.suggest_float("ic_weight", 0.01, 1.0, log=True)
    kwargs = {}
    if architecture in {"deepseek_v41_mini", "glm54_mini", "qwen4_mini"}:
        kwargs["num_experts"] = choose(f"{architecture}_experts", [2, 4, 8])
    if architecture in {"deepseek_v41_mini", "glm54_mini", "qwen4_mini"}:
        config["aux_loss_weight"] = trial.suggest_float("aux_loss_weight", 1e-4, 0.05, log=True)
    if architecture == "deepseek_v41_mini":
        kwargs.update(
            top_k=choose("deepseek_top_k", [1, 2]),
            compression=choose("deepseek_compression", [2, 4]),
            hc_streams=choose("deepseek_streams", [2, 4]),
        )
    if architecture == "glm54_mini":
        kwargs["loop_steps"] = choose("glm_loop_steps", [1, 2, 3])
    if architecture == "inkling2_mini":
        kwargs.update(
            num_experts=choose("inkling_experts", [2, 4, 8]),
            top_k=choose("inkling_top_k", [1, 2]),
            loop_steps=choose("inkling_loop_steps", [1, 2, 3]),
            gate_rank=choose("inkling_gate_rank", [8, 16]),
        )
        config["aux_loss_weight"] = trial.suggest_float("aux_loss_weight", 1e-4, 0.05, log=True)
    if architecture == "qwen4_mini":
        kwargs["local_kernel"] = choose("qwen_local_kernel", [3, 5])
    if architecture == "timesfm3_mini":
        kwargs.update(
            patch_len=choose("timesfm_patch_len", [2, 4, 8]),
            num_variates=choose("timesfm_variates", [4, 8]),
        )
    if architecture in RESEARCH_NEURAL_MODELS:
        kwargs.update(
            window_size=config["sequence_length"],
            residual_gain_init=choose("research_residual_gain", [0.12, 0.5, 0.88]),
        )
    if architecture in {"progressive_patch_mixer", "spectral_patch_moe"}:
        kwargs.update(
            patch_len=choose("research_patch_len", [4, 8]),
            interaction_dropout=choose("research_interaction_dropout", [0.0, 0.25, 0.5]),
        )
    if architecture in {"spectral_regime_moe", "spectral_patch_moe"}:
        kwargs.update(
            num_experts=3,
            routing_temperature=choose("research_routing_temperature", [0.5, 1.0, 2.0]),
            expert_loss_weight=choose("research_expert_loss_weight", [0.0, 0.05, 0.1]),
        )
    config["architecture_kwargs"] = kwargs
    return config


def prepare_dataset(provider, fold, output, *, sequence_length=32, evaluation=False):
    """Tuning handlers cannot load test labels/features: their end date is before test."""
    import qlib
    from qlib.utils import init_instance_by_config

    provider, output = Path(provider).resolve(), Path(output).resolve()
    qlib.init(
        provider_uri=str(provider),
        region="cn",
        kernels=1,
        expression_cache=None,
        dataset_cache=None,
        exp_manager={
            "class": "MLflowExpManager",
            "module_path": "qlib.workflow.expm",
            "kwargs": {"uri": (output / "mlruns").as_uri(), "default_exp_name": "hpo"},
        },
    )
    config = {
        "model": {"name": "transformer"},
        "region": "cn",
        "instruments": "csi300",
        "data_start_time": fold["data_start"],
        "data_end_time": fold["evaluation_data_end"],
        "segments": fold["segments"],
        "sequence_length": sequence_length,
        "shared_windows": True,
    }
    task, _ = build_task(config, _read_calendar(provider))
    if not evaluation:
        kwargs = task["dataset"]["kwargs"]
        kwargs["handler"]["kwargs"]["end_time"] = fold["tuning_data_end"]
        kwargs["segments"] = {k: v for k, v in fold["segments"].items() if k != "test"}
    return init_instance_by_config(task["dataset"])


def _labels(dataset, segment):
    from qlib.data.dataset.handler import DataHandlerLP

    labels = dataset.handler.fetch(
        dataset.segments[segment], col_set="label", data_key=DataHandlerLP.DK_L
    )
    return labels.iloc[:, 0].rename("label")


def _score(prediction, labels):
    joined = pd.concat([prediction.rename("score"), labels], axis=1).reindex(prediction.index)
    metrics, daily = _prediction_statistics(joined)
    return metrics, daily, joined


def _record_fit(model, folder, dataset, *, save_weights):
    folder.mkdir(parents=True, exist_ok=True)
    prediction = model.predict(dataset, "valid")
    metrics, daily, joined = _score(prediction, _labels(dataset, "valid"))
    joined.to_csv(folder / "validation_predictions.csv", float_format="%.12g")
    daily.to_csv(folder / "validation_daily.csv", float_format="%.12g")
    result = {
        "config": model.config,
        "seed": model.seed,
        "best_epoch": model.best_epoch,
        "validation": metrics,
        "parameter_count": model.parameter_count,
        "optimizer_steps": model.optimizer_steps,
        "fit_seconds": model.fit_seconds,
        "history": model.history,
        "optimizer_groups": model.optimizer_groups,
    }
    if save_weights:
        model.save(folder / "checkpoint")
    _save_json(folder / "fit.json", result)
    return result


def _export_trials(study, output):
    rows = []
    for trial in study.trials:
        rows.append(
            {
                "number": trial.number,
                "state": trial.state.name,
                "value": trial.value,
                "params": trial.params,
                "attributes": trial.user_attrs,
                "intermediate_values": trial.intermediate_values,
                "started_at": trial.datetime_start.isoformat() if trial.datetime_start else None,
                "completed_at": trial.datetime_complete.isoformat()
                if trial.datetime_complete
                else None,
            }
        )
    _save_json(output / "trials.json", {"trials": rows})
    pd.DataFrame(
        [
            {
                "trial": row["number"],
                "state": row["state"],
                "validation_rank_ic": row["value"],
                **row["attributes"].get("config", {}),
            }
            for row in rows
        ]
    ).to_csv(output / "trials.csv", index=False)


def _versions():
    return {
        name: importlib.metadata.version(name)
        for name in ("torch", "optuna", "pyqlib", "numpy", "pandas", "scipy")
    }


def _paired_interval(selected, control, *, seed=913, draws=2000, block=5):
    """Paired circular date-block bootstrap, never independent asset resampling."""
    frame = pd.concat([selected.rename("selected"), control.rename("control")], axis=1).dropna()
    delta = (frame["selected"] - frame["control"]).to_numpy()
    if len(delta) < block:
        return {"days": len(delta), "reason": "too few common dates"}
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(delta), size=(draws, int(np.ceil(len(delta) / block))))
    indices = ((starts[:, :, None] + np.arange(block)) % len(delta)).reshape(draws, -1)
    samples = delta[indices[:, : len(delta)]].mean(axis=1)
    return {
        "days": len(delta),
        "mean_difference": float(delta.mean()),
        "lower_95": float(np.quantile(samples, 0.025)),
        "upper_95": float(np.quantile(samples, 0.975)),
        "block_sessions": block,
        "draws": draws,
        "seed": seed,
        "interpretation": "Exploratory paired interval, not adjusted for prior historical reuse.",
    }


def _register(provider, output, config):
    metadata_path = provider / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    if (
        metadata.get("source") != "chenditc/investment_data"
        or metadata.get("synthetic")
        or metadata.get("release_tag") != config["release"]
    ):
        raise ValueError("Use the declared verified real chenditc provider release.")
    calendar = _read_calendar(provider)
    if str(calendar[-1].date()) != metadata.get("target_trade_date"):
        raise ValueError("Observed calendar disagrees with provider metadata.")
    identity = {
        "schema_version": 1,
        "config": config,
        "folds": make_validation_folds(calendar, config),
        "provider": _provider_fingerprint(provider),
        "source": metadata,
        "code": _code_identity(),
        "packages": _versions(),
        "label": LABEL,
        "selection": "Screen on latest validation fold; confirm top candidates plus incumbent "
        "over all declared validation folds/seeds; maximize mean daily RankIC; "
        "ties use fewer parameters then candidate ID. Equal-weight seed ensemble "
        "on final fold is fixed before any test preparation.",
        "pruning": "ASHA/Hyperband use the latest fold's running-best validation RankIC at "
        "matched epoch counts. Incumbent is never pruned.",
        "holdout": "Reserved from this search only. Previously inspected historical market "
        "period: exploratory, not pristine or prospective confirmation.",
        "sampling": "Seeded group/multivariate TPE; deterministic fresh sampler seed per "
        "trial number. Sequential suggestions; SQLite preserves all outcomes.",
        "precision": "float32",
        "incumbent": incumbent_config(),
    }
    if config.get("reference_candidates"):
        identity["selection"] += (
            " Registered reference recipes are retrained on the same confirmation "
            "folds/seeds/epoch ceiling, remain eligible for selection, and receive "
            "test evaluation only after the validation selection lock."
        )
    digest = _digest(identity)
    path = output / "protocol.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if existing.get("identity_sha256") != digest:
            raise ValueError(
                "Study identity changed (data/code/config/packages); use a new output."
            )
        return existing
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    protocol = {
        **identity,
        "identity_sha256": digest,
        "registered_at_utc": _now(),
        "source_commit": commit.stdout.strip(),
        "hardware": {"platform": platform.platform(), "logical_cpus": os.cpu_count()},
        "provider_path": str(provider),
    }
    _save_json(path, protocol)
    return protocol


def _run_search(protocol, provider, output):
    import optuna
    import torch

    from financial_ts.hpo_training import resolve_config, train_candidate

    cfg = protocol["config"]
    if "muon" in cfg["space"]["optimizers"] and not hasattr(torch.optim, "Muon"):
        raise ValueError(
            "Muon requested but unavailable in installed torch; declare another preset."
        )
    pruner = (
        optuna.pruners.SuccessiveHalvingPruner(min_resource=cfg["min_resource"], reduction_factor=3)
        if cfg["pruner"] == "asha"
        else optuna.pruners.HyperbandPruner(
            min_resource=cfg["min_resource"], max_resource=cfg["max_epochs"], reduction_factor=3
        )
    )
    study = optuna.create_study(
        study_name=cfg["name"],
        direction="maximize",
        pruner=pruner,
        storage=f"sqlite:///{output / 'study.sqlite3'}",
        load_if_exists=True,
    )
    # The directory lock guarantees no live worker owns an interrupted RUNNING trial.
    for trial in study.get_trials(states=(optuna.trial.TrialState.RUNNING,)):
        optuna.trial.Trial(study, trial._trial_id).set_user_attr(
            "error", "Interrupted worker: recovered RUNNING trial as FAIL; evidence retained."
        )
        study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
    if not study.trials:
        study.enqueue_trial({}, user_attrs={"incumbent": True})
        # Balanced architectural anchors improve coverage without claiming exhaustive search.
        for architecture in cfg["space"]["architectures"]:
            study.enqueue_trial({"architecture": architecture, "optimizer": "adamw", "loss": "mse"})
    dataset = prepare_dataset(provider, protocol["folds"][-1], output)
    started = time.perf_counter()

    def objective(trial):
        candidate = resolve_config(sample_candidate(trial, cfg["space"]))
        trial.set_user_attr("config", candidate)
        trial.set_user_attr("sampling_seed", (cfg["search_seed"] + 104729 * trial.number) % 2**32)
        dataset.step_len = candidate["sequence_length"]
        folder = output / "screening" / f"trial-{trial.number:04d}"
        folder.mkdir(parents=True, exist_ok=True)
        curve = []

        def report(epoch, metrics):
            curve.append({"epoch": epoch, **metrics})
            _save_json(folder / "progress.json", {"history": curve, "config": candidate})
            trial.report(float(metrics["best_rank_ic"]), step=epoch)
            if (
                epoch < cfg["max_epochs"]
                and not trial.user_attrs.get("incumbent")
                and time.perf_counter() - started >= cfg["timeout_seconds"]
            ):
                trial.set_user_attr("stop_reason", "screening wall-time budget reached")
                raise optuna.TrialPruned("Screening wall-time budget reached at epoch boundary.")
            if (
                not trial.user_attrs.get("incumbent")
                and epoch < cfg["max_epochs"]
                and trial.should_prune()
            ):
                raise optuna.TrialPruned(f"ASHA/Hyperband stopped after epoch {epoch}.")

        try:
            model = train_candidate(
                dataset,
                candidate,
                seed=cfg["search_seed"],
                max_epochs=cfg["max_epochs"],
                threads=cfg["num_threads"],
                device=cfg["device"],
                epoch_callback=report,
            )
            result = _record_fit(model, folder, dataset, save_weights=False)
            trial.set_user_attr("parameter_count", result["parameter_count"])
            trial.set_user_attr("fit_seconds", result["fit_seconds"])
            return float(result["validation"]["rank_ic"])
        except optuna.TrialPruned:
            raise
        except Exception as exc:
            trial.set_user_attr("error", f"{type(exc).__name__}: {exc}")
            raise

    finished_states = {
        optuna.trial.TrialState.COMPLETE,
        optuna.trial.TrialState.PRUNED,
        optuna.trial.TrialState.FAIL,
    }
    while sum(t.state in finished_states for t in study.trials) < cfg["n_trials"]:
        if time.perf_counter() - started >= cfg["timeout_seconds"]:
            break
        waiting = [t.number for t in study.trials if t.state == optuna.trial.TrialState.WAITING]
        number = min(waiting) if waiting else len(study.trials)
        study.sampler = optuna.samplers.TPESampler(
            seed=(cfg["search_seed"] + 104729 * number) % 2**32,
            multivariate=True,
            group=True,
            n_startup_trials=8,
        )
        study.optimize(objective, n_trials=1, catch=(RuntimeError, ValueError, FloatingPointError))
        _export_trials(study, output)
    _export_trials(study, output)
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not complete:
        raise RuntimeError("No completed search trial; inspect trials.json and repair the cause.")
    ranking = sorted(complete, key=lambda t: (-t.value, t.number))
    candidates = {"incumbent": resolve_config(incumbent_config())}
    candidates.update(cfg.get("reference_candidates", {}))
    contenders = [trial for trial in ranking if not trial.user_attrs.get("incumbent")]
    for trial in contenders[: cfg["top_k"]]:
        candidates[f"trial-{trial.number:04d}"] = trial.user_attrs["config"]
    _save_json(
        output / "shortlist.json",
        {
            "candidates": candidates,
            "search_seconds": time.perf_counter() - started,
            "trial_states": {
                state.name: sum(t.state == state for t in study.trials)
                for state in optuna.trial.TrialState
            },
        },
    )
    return candidates


_CONFIRMATION_WORKER = None


def _confirmation_fit(name, candidate, seed, fold, cfg, output, dataset):
    from financial_ts.hpo_training import train_candidate

    dataset.step_len = candidate["sequence_length"]
    folder = Path(output) / "confirmation" / name / fold["id"] / f"seed-{seed}"
    if (folder / "fit.json").exists():
        result = json.loads((folder / "fit.json").read_text())
        if result["config"] != candidate or result["seed"] != seed:
            raise ValueError("Existing confirmation differs from the declared candidate.")
    else:
        if folder.exists():
            archive = Path(output) / "interrupted" / name / fold["id"]
            archive.mkdir(parents=True, exist_ok=True)
            folder.rename(archive / f"seed-{seed}-{time.time_ns()}")
        print(f"Confirm {name}, {fold['id']}, seed={seed}", flush=True)
        model = train_candidate(
            dataset,
            candidate,
            seed=seed,
            max_epochs=cfg["confirmation_epochs"],
            threads=cfg["num_threads"],
            device=cfg["device"],
        )
        result = _record_fit(
            model, folder, dataset, save_weights=fold["id"] == cfg["final_fold_id"]
        )
    return {
        "candidate": name,
        "fold": fold["id"],
        "seed": seed,
        "rank_ic": result["validation"]["rank_ic"],
        "rmse": result["validation"]["rmse"],
        "parameter_count": result["parameter_count"],
        "fit_seconds": result["fit_seconds"],
    }


def _confirmation_worker_init(provider, fold, output, cfg):
    global _CONFIRMATION_WORKER
    runtime = Path(output) / "worker-runtime" / fold["id"] / str(os.getpid())
    dataset = prepare_dataset(provider, fold, runtime)
    _CONFIRMATION_WORKER = (fold, cfg, Path(output), dataset)


def _confirmation_worker_fit(task):
    if _CONFIRMATION_WORKER is None:
        raise RuntimeError("Confirmation worker was not initialized")
    return _confirmation_fit(*task, *_CONFIRMATION_WORKER)


def _confirm(protocol, provider, output, candidates):
    cfg, rows = protocol["config"], []
    fit_cfg = cfg | {"final_fold_id": protocol["folds"][-1]["id"]}
    tasks = [
        (name, candidate, seed)
        for name, candidate in candidates.items()
        for seed in cfg["confirmation_seeds"]
    ]
    for fold in protocol["folds"]:
        workers = cfg.get("confirmation_workers", 1)
        if workers == 1:
            dataset = prepare_dataset(provider, fold, output)
            for task in tasks:
                rows.append(_confirmation_fit(*task, fold, fit_cfg, output, dataset))
                pd.DataFrame(rows).to_csv(output / "confirmation.csv", index=False)
        else:
            completed = {}
            with ProcessPoolExecutor(
                max_workers=min(workers, len(tasks)),
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_confirmation_worker_init,
                initargs=(str(provider), fold, str(output), fit_cfg),
            ) as executor:
                futures = {
                    executor.submit(_confirmation_worker_fit, task): i
                    for i, task in enumerate(tasks)
                }
                for future in as_completed(futures):
                    completed[futures[future]] = future.result()
                    partial = rows + [completed[i] for i in sorted(completed)]
                    pd.DataFrame(partial).to_csv(output / "confirmation.csv", index=False)
            rows.extend(completed[i] for i in range(len(tasks)))
    summary = []
    frame = pd.DataFrame(rows)
    for name, group in frame.groupby("candidate"):
        summary.append(
            {
                "candidate": name,
                "mean_validation_rank_ic": float(group.rank_ic.mean()),
                "std_across_fold_seeds": float(group.rank_ic.std(ddof=0)),
                "mean_validation_rmse": float(group.rmse.mean()),
                "parameter_count": int(group.parameter_count.iloc[0]),
                "fits": len(group),
            }
        )
    summary.sort(
        key=lambda row: (-row["mean_validation_rank_ic"], row["parameter_count"], row["candidate"])
    )
    # This file is written before constructing any dataset containing test observations.
    lock = {
        "protocol_sha256": protocol["identity_sha256"],
        "locked_at_utc": _now(),
        "selected": summary[0]["candidate"],
        "ranking": summary,
        "candidates": candidates,
        "ensemble_seeds": cfg["confirmation_seeds"],
        "ensemble_rule": "Arithmetic mean of raw-return predictions; final validation fold.",
        "test_used_for_selection": False,
    }
    _save_json(output / "selection_lock.json", lock)
    return lock


def _evaluate(protocol, provider, output, lock):
    from financial_ts.hpo_training import TrainedCandidate

    evaluation_started = _now()
    cfg, fold = protocol["config"], protocol["folds"][-1]
    dataset = prepare_dataset(provider, fold, output, evaluation=True)
    labels = _labels(dataset, "test")
    summaries, daily_scores = {}, {}
    # Every evaluated recipe is declared before selection. Never rerank on test.
    evaluated = list(
        dict.fromkeys([lock["selected"], "incumbent", *cfg.get("reference_candidates", {})])
    )
    expected_index = None
    for name in evaluated:
        candidate = lock["candidates"][name]
        dataset.step_len = candidate["sequence_length"]
        predictions = []
        for seed in cfg["confirmation_seeds"]:
            folder = output / "confirmation" / name / fold["id"] / f"seed-{seed}"
            model = TrainedCandidate.load(
                folder / "checkpoint", device=cfg["device"], threads=cfg["num_threads"]
            )
            predictions.append(model.predict(dataset, "test").rename(str(seed)))
        aligned = pd.concat(predictions, axis=1)
        if aligned.isna().any().any():
            raise ValueError("Ensemble predictions are not aligned or contain missing values.")
        metrics, daily, joined = _score(aligned.mean(axis=1), labels)
        if expected_index is None:
            expected_index = joined.index
        elif not joined.index.equals(expected_index):
            raise ValueError("Evaluated candidates must share identical forecast endpoints.")
        joined.to_csv(output / f"test-{name}.csv", float_format="%.12g")
        daily.to_csv(output / f"test-daily-{name}.csv", float_format="%.12g")
        summaries[name], daily_scores[name] = metrics, daily
    test_index = joined.index
    zero, _, _ = _score(pd.Series(0.0, index=test_index), labels)
    summaries["zero_return"] = zero
    interval = _paired_interval(
        daily_scores[lock["selected"]].rank_ic, daily_scores["incumbent"].rank_ic
    )
    result = {
        "status": "completed",
        "evaluation_started_at_utc": evaluation_started,
        "completed_at_utc": _now(),
        "selected": lock["selected"],
        "best_config": lock["candidates"][lock["selected"]],
        "validation_ranking": lock["ranking"],
        "test": summaries,
        "rank_ic_difference_block_bootstrap": interval,
        "selection_lock_sha256": hashlib.sha256(
            (output / "selection_lock.json").read_bytes()
        ).hexdigest(),
        "test_period": fold["segments"]["test"],
        "interpretation": "Bounded exploratory historical search. Selection used validation "
        "only; test interval previously inspected in other research. "
        "No portfolio profitability or prospective improvement claim.",
    }
    if cfg.get("reference_candidates"):
        result["reference_comparisons"] = {
            name: _paired_interval(
                daily_scores[lock["selected"]].rank_ic, daily_scores[name].rank_ic
            )
            for name in cfg["reference_candidates"]
            if name != lock["selected"]
        }
    _save_json(output / "result.json", result)
    return result


def run_hpo(provider, output, config, *, register_only=False):
    """Register, search, confirm and evaluate; resume only the identical study."""
    config = validate_config(config)
    provider, output = Path(provider).expanduser().resolve(), Path(output).expanduser().resolve()
    if provider == output or provider in output.parents or output in provider.parents:
        raise ValueError("Provider and study output must be separate directories.")
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".study.lock"), timeout=0):
        protocol = _register(provider, output, config)
        if register_only:
            return {"status": "registered", "protocol": str(output / "protocol.json")}
        if (output / "result.json").exists():
            return json.loads((output / "result.json").read_text())
        if (output / "selection_lock.json").exists():
            lock = json.loads((output / "selection_lock.json").read_text())
        else:
            if (output / "shortlist.json").exists():
                candidates = json.loads((output / "shortlist.json").read_text())["candidates"]
            else:
                candidates = _run_search(protocol, provider, output)
            lock = _confirm(protocol, provider, output, candidates)
        if lock["protocol_sha256"] != protocol["identity_sha256"]:
            raise ValueError("Selection lock belongs to a different study.")
        return _evaluate(protocol, provider, output, lock)
