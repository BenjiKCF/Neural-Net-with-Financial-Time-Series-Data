"""Date-batched, masked multi-horizon training for the independent Part 4 study.

The frozen scalar trainers remain unchanged. Every arm uses complete daily
cross sections, train-only normalization, and validation 1-day Rank IC checkpoint
selection. Prediction never reads labels. Checkpoints contain numerical NPZ
arrays and JSON, with an explicit label schema and optimizer audit receipts.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from qlib.data.dataset.handler import DataHandlerLP
from torch import nn
from torch.utils.data import DataLoader

from financial_ts.architectures.part4 import build_part4_network
from financial_ts.hpo_training import (
    DEFAULT_CONFIG,
    DateBatches,
    _muon_eligible,
    _no_decay,
    build_optimizers,
    learning_rate_factor,
)
from financial_ts.model import SequenceForecastModel, _SelectedAnchors, _Windows
from financial_ts.objectives import daily_objective

PART4_DEFAULT_CONFIG = DEFAULT_CONFIG | {
    "architecture": "multiscale_residual_mixer",
    "loss": "huber",
    "ranking_weight": 0.1,
    "ranking_temperature": 1.0,
    "batching": "date",
    "horizon_weights": None,
}
SUPPORTED_HORIZONS = (1, 5, 10)


def _positive_integer(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _validate_horizons(horizons):
    horizons = tuple(horizons)
    if (
        not horizons
        or any(type(h) is not int or h not in SUPPORTED_HORIZONS for h in horizons)
        or horizons != tuple(sorted(set(horizons)))
        or horizons[0] != 1
    ):
        raise ValueError("horizons must be a sorted distinct subset of (1,5,10) containing 1")
    return horizons


def horizon_columns(horizons):
    return [f"return_{h}d" for h in horizons]


def resolve_part4_config(config: dict) -> dict:
    """Validate a recipe without constructing a model or changing any RNG state."""
    if not isinstance(config, dict):
        raise ValueError("Candidate config must be a mapping")
    unknown = set(config) - set(PART4_DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown Part 4 candidate parameters: {sorted(unknown)}")
    result = copy.deepcopy(PART4_DEFAULT_CONFIG | config)
    for key in ("d_feat", "d_model", "nhead", "num_layers", "batch_size", "sequence_length"):
        _positive_integer(key, result[key])
    if result["d_model"] % result["nhead"]:
        raise ValueError("d_model must be divisible by nhead")
    positive = ("lr", "muon_lr", "huber_delta", "grad_clip", "ranking_temperature")
    nonnegative = ("weight_decay", "ic_weight", "aux_loss_weight", "ranking_weight")
    probabilities = ("dropout", "beta1", "beta2", "momentum", "warmup_fraction", "min_lr_ratio")
    for key in (*positive, *nonnegative, *probabilities):
        value = result[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{key} must be a finite number")
        if key in positive and value <= 0:
            raise ValueError(f"{key} must be positive")
        if key in nonnegative and value < 0:
            raise ValueError(f"{key} must be nonnegative")
        if key in probabilities and not 0 <= value < 1:
            raise ValueError(f"{key} must be in [0,1)")
    for key, choices in {
        "optimizer": {"adamw", "adamw_matched", "radam", "sgd", "muon"},
        "loss": {"mse", "huber", "huber_rank"},
        "schedule": {"constant", "cosine"},
        "decay_mode": {"selective", "all"},
        "batching": {"date"},
    }.items():
        if result[key] not in choices:
            raise ValueError(f"{key} must be one of {sorted(choices)}")
    if result["muon_adjust_lr_fn"] not in {None, "match_rms_adamw"}:
        raise ValueError("muon_adjust_lr_fn must be null or 'match_rms_adamw'")
    architecture_options = {
        "multiscale_residual_mixer": set(),
        "transformer": set(),
        "mixer_moe": {"num_experts"},
        "looped_mixer": {"loop_steps"},
        "looped_mixer_moe": {"loop_steps", "num_experts"},
    }
    if result["architecture"] not in architecture_options:
        raise ValueError("Unsupported Part 4 architecture")
    kwargs = result["architecture_kwargs"]
    if not isinstance(kwargs, dict) or set(kwargs) - architecture_options[result["architecture"]]:
        raise ValueError("Unsupported architecture_kwargs for this Part 4 architecture")
    for key, value in kwargs.items():
        _positive_integer(key, value)
    weights = result["horizon_weights"]
    if weights is not None and (
        not isinstance(weights, (list, tuple))
        or not weights
        or any(
            isinstance(w, bool) or not isinstance(w, (float, int)) or not math.isfinite(w) or w <= 0
            for w in weights
        )
    ):
        raise ValueError("horizon_weights must be null or a sequence of finite positive numbers")
    if weights is not None:
        result["horizon_weights"] = list(weights)
    return result


def build_part4_optimizers(model, config):
    """Change only hidden-matrix updates in the Muon versus matched-AdamW pair.

    The matched arm uses the same parameter partition, group ordering, decay and
    nominal learning rates as Muon+AdamW. It uses AdamW for both partitions.
    """
    if config["optimizer"] != "adamw_matched":
        optimizers, receipt = build_optimizers(model, config)
        for row in receipt:
            row["group_role"] = (
                "hidden_matched"
                if row["optimizer"] == "muon"
                else ("other_matched" if config["optimizer"] == "muon" else "all")
            )
        return optimizers, receipt
    buckets = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        role = "hidden_matched" if _muon_eligible(name, parameter) else "other_matched"
        decay = config["weight_decay"]
        if config["decay_mode"] == "selective" and _no_decay(name, parameter):
            decay = 0.0
        buckets.setdefault((role, decay), []).append((name, parameter))
    if not any(role == "hidden_matched" for role, _ in buckets):
        raise ValueError("Architecture has no eligible hidden 2D weights for the matched ablation")
    optimizers, receipt = [], []
    for role in dict.fromkeys(role for role, _ in buckets):
        rate = config["muon_lr"] if role == "hidden_matched" else config["lr"]
        groups = []
        for (group_role, decay), entries in buckets.items():
            if group_role != role:
                continue
            groups.append({"params": [p for _, p in entries], "weight_decay": decay})
            receipt.append(
                {
                    "optimizer": "adamw",
                    "group_role": role,
                    "weight_decay": decay,
                    "learning_rate": rate,
                    "parameter_names": [name for name, _ in entries],
                    "parameter_count": sum(p.numel() for _, p in entries),
                }
            )
        optimizers.append(
            torch.optim.AdamW(groups, lr=rate, betas=(config["beta1"], config["beta2"]))
        )
    return optimizers, receipt


def _features(dataset, segment, config):
    sampler = dataset.prepare(
        segment, col_set="feature", data_key=DataHandlerLP.DK_I, dtype=np.float32
    )
    if not hasattr(sampler, "get_index") or not hasattr(sampler, "config"):
        raise TypeError("Part 4 requires a Qlib time-series feature sampler")
    sampler.config(fillna_type="none")
    index = sampler.get_index()
    if not isinstance(index, pd.MultiIndex) or "datetime" not in index.names:
        raise ValueError("Features require a datetime/instrument MultiIndex")
    if len(index) != len(sampler) or index.has_duplicates:
        raise ValueError("Feature endpoints must have unique aligned indexes")
    if len(sampler):
        _Windows(sampler, config["d_feat"])[0]
        if np.asarray(sampler[0]).shape[0] != config["sequence_length"]:
            raise ValueError("Dataset window length differs from sequence_length")
    return sampler


def _label_schema(dataset):
    declared = getattr(dataset, "part4_label_horizons", None)
    frame = getattr(getattr(dataset, "handler", None), "_infer", None)
    if isinstance(frame, pd.DataFrame) and isinstance(frame.columns, pd.MultiIndex):
        names = frame.loc[:, frame.columns.get_level_values(0) == "label"].columns
        names = names.get_level_values(-1).tolist()
        expected = horizon_columns(SUPPORTED_HORIZONS)
        if names == expected:
            observed = SUPPORTED_HORIZONS
        elif declared is not None and names == horizon_columns(tuple(declared)):
            observed = tuple(declared)
        else:
            raise ValueError("Part 4 label columns must explicitly identify return horizons")
        if declared is not None and tuple(declared) != observed:
            raise ValueError("Declared label horizons differ from the handler columns")
        return observed
    if declared is None:
        raise ValueError("Dataset must declare part4_label_horizons or named handler label columns")
    return _validate_horizons(declared)


def supervised_part4_data(dataset, segment, config, horizons):
    """Align raw labels to features, retaining missing auxiliary-horizon masks."""
    horizons = _validate_horizons(horizons)
    schema = _label_schema(dataset)
    if set(horizons) - set(schema):
        raise ValueError("Requested horizon absent from dataset label schema")
    features = _features(dataset, segment, config)
    labels = dataset.prepare(
        segment, col_set="label", data_key=DataHandlerLP.DK_I, dtype=np.float64
    )
    if not hasattr(labels, "get_index") or not hasattr(labels, "config"):
        raise ValueError("Part 4 requires a Qlib time-series label sampler")
    labels.config(fillna_type="none")
    label_index = labels.get_index()
    if len(label_index) != len(labels) or label_index.has_duplicates:
        raise ValueError("Label endpoints must have unique aligned indexes")
    positions = features.get_index().get_indexer(label_index)
    if (positions < 0).any():
        raise ValueError("Features are missing for some label endpoints")
    targets = np.full((len(features), len(horizons)), np.nan, dtype=np.float64)
    columns = [schema.index(h) for h in horizons]
    for number in range(len(labels)):
        window = np.asarray(labels[number])
        if window.ndim != 2 or window.shape[0] < 1 or window.shape[1] != len(schema):
            raise ValueError("Label sampler shape differs from declared horizon schema")
        targets[positions[number]] = window[-1, columns]
    if np.isinf(targets).any():
        raise ValueError("Infinite labels are invalid; missing labels must be NaN")
    usable = np.flatnonzero(np.isfinite(targets[:, 0]))
    if not len(usable):
        raise ValueError(f"No finite 1-day targets in {segment}")
    return _SelectedAnchors(features, usable), targets[usable]


def part4_prediction_metrics(prediction: pd.DataFrame, targets: np.ndarray) -> dict:
    """Equal-date correlations, counting undefined days instead of hiding them."""
    values = prediction.to_numpy(dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if values.shape != targets.shape or values.ndim != 2 or not len(values):
        raise ValueError("Predictions and targets must have matching nonempty [row,horizon] shape")
    if not np.isfinite(values).all() or np.isinf(targets).any():
        raise ValueError("Scoring needs finite predictions and finite-or-missing targets")
    dates = prediction.index.get_level_values("datetime")
    per_horizon = {}
    for column, name in enumerate(prediction.columns):
        valid = np.isfinite(targets[:, column])
        p, y = values[valid, column], targets[valid, column]
        ic, rank = [], []
        counts = {
            "total_days": len(dates.unique()),
            "empty_days": 0,
            "singleton_days": 0,
            "constant_target_days": 0,
            "constant_prediction_days": 0,
        }
        for date in dates.unique():
            mask = (dates == date) & valid
            pred, target = values[mask, column], targets[mask, column]
            if not len(pred):
                counts["empty_days"] += 1
            elif len(pred) < 2:
                counts["singleton_days"] += 1
            elif np.ptp(target) == 0:
                counts["constant_target_days"] += 1
            elif np.ptp(pred) == 0:
                counts["constant_prediction_days"] += 1
                ic.append(0.0)
                rank.append(0.0)
            else:
                ic.append(float(np.corrcoef(pred, target)[0, 1]))
                pr = pd.Series(pred).rank().to_numpy()
                yr = pd.Series(target).rank().to_numpy()
                rank.append(float(np.corrcoef(pr, yr)[0, 1]))
        if not np.isfinite(ic).all() or not np.isfinite(rank).all():
            raise ValueError("Non-finite correlation from nonconstant scoring inputs")
        per_horizon[name] = {
            "rank_ic": float(np.mean(rank)) if rank else None,
            "ic": float(np.mean(ic)) if ic else None,
            "rank_ic_days": len(rank),
            "rmse": float(np.sqrt(np.mean((p - y) ** 2))) if len(y) else None,
            "mae": float(np.mean(np.abs(p - y))) if len(y) else None,
            "zero_return_rmse": float(np.sqrt(np.mean(y**2))) if len(y) else None,
            "evaluated_count": int(valid.sum()),
            "missing_target_count": int((~valid).sum()),
            **counts,
        }
    primary = per_horizon.get("return_1d")
    if primary is None:
        raise ValueError("Metrics require an explicitly named return_1d primary head")
    return {**primary, "per_horizon": per_horizon}


def part4_training_loss(prediction, target, config, *, dates=None):
    """Masked weighted head loss for ONE complete daily cross section.

    Ranking is a pairwise logistic surrogate on normalized return targets; it
    is not differentiable Spearman. Missing heads receive no contribution for
    this date. Available positive head weights are renormalized for the date.
    """
    if prediction.ndim != 2 or prediction.shape != target.shape:
        raise ValueError("Loss inputs must share [stock,horizon] shape")
    if dates is not None and len(pd.Index(dates).unique()) != 1:
        raise ValueError("Ranking loss must receive one complete date, never mixed-date pairs")
    weights = config["horizon_weights"] or [1.0] * prediction.shape[1]
    if len(weights) != prediction.shape[1]:
        raise ValueError("horizon_weights length differs from the number of output heads")
    losses, active_weights, counts = [], [], []
    for head, weight in enumerate(weights):
        mask = torch.isfinite(target[:, head])
        counts.append(int(mask.sum().detach()))
        if not bool(mask.any()):
            continue
        p, y = prediction[mask, head], target[mask, head]
        if not torch.isfinite(p).all():
            raise ValueError("Non-finite supervised prediction")
        if config["loss"] == "huber_rank":
            value = daily_objective(
                p,
                y,
                objective="combined",
                huber_delta=config["huber_delta"],
                regression_weight=1.0,
                ic_weight=0.0,
                ranking_weight=config["ranking_weight"],
                ranking_temperature=config["ranking_temperature"],
            ).loss
        elif config["loss"] == "huber":
            value = nn.functional.huber_loss(p, y, delta=config["huber_delta"])
        else:
            value = nn.functional.mse_loss(p, y)
        losses.append(value * weight)
        active_weights.append(weight)
    if not losses:
        raise ValueError("No finite supervised targets in the date batch")
    return torch.stack(losses).sum() / sum(active_weights), counts


def _state_sha256(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(json.dumps([name, array.dtype.str, list(array.shape)]).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _endpoint_label_sha256(index, targets):
    digest = hashlib.sha256()
    digest.update(pd.util.hash_pandas_object(index).to_numpy(dtype="<u8").tobytes())
    digest.update(np.asarray(np.isfinite(targets), dtype=np.uint8).tobytes())
    digest.update(np.asarray(np.nan_to_num(targets, nan=0.0), dtype="<f8").tobytes())
    return digest.hexdigest()


class _AuditedDateBatches(DateBatches):
    def __init__(self, index, seed):
        super().__init__(index, seed)
        self.digest = hashlib.sha256()

    def __iter__(self):
        for batch in super().__iter__():
            self.digest.update(np.asarray([len(batch), *batch], dtype="<i8").tobytes())
            yield batch


def _predict(model, windows, config, device, mean, scale):
    loader = DataLoader(windows, batch_size=config["batch_size"], shuffle=False, num_workers=0)
    outputs = []
    model.eval()
    with torch.inference_mode():
        for features, padding in loader:
            prediction = model(features.to(device), padding.to(device))
            if prediction.ndim != 2 or prediction.shape[1] != len(mean):
                raise ValueError("Network output differs from declared horizon shape")
            outputs.append(prediction.detach().cpu().numpy())
    values = (
        np.concatenate(outputs).astype(np.float64)
        if outputs
        else np.empty((0, len(mean)), dtype=np.float64)
    )
    values = values * scale + mean
    if not np.isfinite(values).all():
        raise ValueError("Inference produced non-finite predictions")
    return values


@dataclass
class Part4TrainedCandidate:
    config: dict
    horizons: tuple[int, ...]
    seed: int
    model: nn.Module
    target_mean: np.ndarray
    target_std: np.ndarray
    history: list[dict]
    best_epoch: int
    best_valid_metrics: dict
    parameter_count: int
    optimizer_steps: int
    fit_seconds: float
    initial_state_sha256: str
    batch_order_sha256: str
    training_endpoints_labels_sha256: str
    optimizer_groups: list[dict] = field(default_factory=list)
    training_target_counts: list[int] = field(default_factory=list)
    device: str = "cpu"
    threads: int = 2

    def predict(self, dataset, segment="test"):
        sampler = _features(dataset, segment, self.config)
        torch.set_num_threads(self.threads)
        values = _predict(
            self.model,
            _Windows(sampler, self.config["d_feat"]),
            self.config,
            self.device,
            self.target_mean,
            self.target_std,
        )
        return pd.DataFrame(
            values, index=sampler.get_index(), columns=horizon_columns(self.horizons)
        )

    def save(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        if (path / "weights.npz").exists() or (path / "metadata.json").exists():
            raise FileExistsError("Choose a new Part 4 checkpoint directory")
        np.savez_compressed(
            path / "weights.npz",
            **{
                name: value.detach().cpu().numpy()
                for name, value in self.model.state_dict().items()
            },
        )
        metadata = {
            "schema_version": 1,
            "format": "financial_ts.part4_training.npz",
            "weights_sha256": hashlib.sha256((path / "weights.npz").read_bytes()).hexdigest(),
            "selection_metric": "mean_daily_validation_1d_rank_ic",
            "constant_prediction_policy": "zero_correlation_when_target_varies",
            "precision": "float32",
            "config": self.config,
            "horizons": list(self.horizons),
            "target_mean": self.target_mean.tolist(),
            "target_std": self.target_std.tolist(),
            "original_device": self.device,
            **{
                name: getattr(self, name)
                for name in (
                    "seed",
                    "history",
                    "best_epoch",
                    "best_valid_metrics",
                    "parameter_count",
                    "optimizer_steps",
                    "fit_seconds",
                    "initial_state_sha256",
                    "batch_order_sha256",
                    "training_endpoints_labels_sha256",
                    "optimizer_groups",
                    "training_target_counts",
                )
            },
        }
        (path / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        return metadata

    @classmethod
    def load(cls, directory, *, device="cpu", threads=2):
        path = Path(directory)
        metadata = json.loads((path / "metadata.json").read_text())
        if metadata.get("schema_version") != 1 or (
            metadata.get("format") != "financial_ts.part4_training.npz"
        ):
            raise ValueError("Unsupported Part 4 checkpoint format")
        if (
            hashlib.sha256((path / "weights.npz").read_bytes()).hexdigest()
            != metadata["weights_sha256"]
        ):
            raise ValueError("Checkpoint weights SHA256 mismatch")
        config = resolve_part4_config(metadata["config"])
        horizons = _validate_horizons(metadata["horizons"])
        mean, scale = np.asarray(metadata["target_mean"]), np.asarray(metadata["target_std"])
        if (
            mean.shape != (len(horizons),)
            or scale.shape != mean.shape
            or not np.isfinite(mean).all()
            or not np.isfinite(scale).all()
            or (scale <= 0).any()
        ):
            raise ValueError("Invalid per-horizon checkpoint target normalization")
        _positive_integer("threads", threads)
        resolved_device = SequenceForecastModel._resolve_device(device)
        model = build_part4_network(config, horizons)
        expected = model.state_dict()
        with np.load(path / "weights.npz", allow_pickle=False) as arrays:
            if set(arrays.files) != set(expected):
                raise ValueError("Checkpoint state names do not match its architecture")
            state = {}
            for name, template in expected.items():
                value = arrays[name]
                if value.dtype.kind not in "biuf" or value.shape != tuple(template.shape):
                    raise ValueError(f"Invalid checkpoint array: {name}")
                if not np.isfinite(value).all():
                    raise ValueError(f"Non-finite checkpoint array: {name}")
                state[name] = torch.from_numpy(value.copy()).to(dtype=template.dtype)
        model.load_state_dict(state, strict=True)
        model.to(resolved_device).eval()
        return cls(
            config=config,
            horizons=horizons,
            target_mean=mean,
            target_std=scale,
            model=model,
            device=str(resolved_device),
            threads=threads,
            **{
                name: metadata[name]
                for name in (
                    "seed",
                    "history",
                    "best_epoch",
                    "best_valid_metrics",
                    "parameter_count",
                    "optimizer_steps",
                    "fit_seconds",
                    "initial_state_sha256",
                    "batch_order_sha256",
                    "training_endpoints_labels_sha256",
                    "optimizer_groups",
                    "training_target_counts",
                )
            },
        )


def train_part4_candidate(
    dataset,
    config,
    *,
    horizons,
    seed,
    max_epochs,
    threads=2,
    device="cpu",
    epoch_callback: Callable | None = None,
):
    """Train a fixed-budget arm; inspect only train/validation labels during fit."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    started = time.perf_counter()
    config = resolve_part4_config(config)
    horizons = _validate_horizons(horizons)
    _positive_integer("max_epochs", max_epochs)
    _positive_integer("threads", threads)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0,2**32)")
    if config["horizon_weights"] is not None and len(config["horizon_weights"]) != len(horizons):
        raise ValueError("horizon_weights length differs from horizons")
    resolved_device = SequenceForecastModel._resolve_device(device)
    train_features, train_targets = supervised_part4_data(dataset, "train", config, horizons)
    valid_features, valid_targets = supervised_part4_data(dataset, "valid", config, horizons)
    target_counts = np.isfinite(train_targets).sum(axis=0)
    if (target_counts == 0).any():
        raise ValueError("Each horizon requires finite training labels")
    mean = np.nanmean(train_targets, axis=0)
    scale = np.nanstd(train_targets, axis=0, ddof=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    if not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError("Non-finite training target normalization")
    normalized = (train_targets - mean) / scale
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    if resolved_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    model = build_part4_network(config, horizons).to(resolved_device)
    initial_digest = _state_sha256(model)
    optimizers, groups = build_part4_optimizers(model, config)
    batch_sampler = _AuditedDateBatches(train_features.get_index(), seed)
    loader = DataLoader(
        _Windows(train_features, config["d_feat"], normalized),
        batch_sampler=batch_sampler,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    valid_windows = _Windows(valid_features, config["d_feat"])
    total_steps = len(loader) * max_epochs
    base_lrs = [[group["lr"] for group in opt.param_groups] for opt in optimizers]
    best_score, best_state, best_epoch, best_metrics = -math.inf, None, None, None
    history, steps = [], 0
    scale_tensor = torch.tensor(scale, dtype=torch.float32, device=resolved_device)
    for epoch in range(1, max_epochs + 1):
        model.train()
        sum_squared, counts = np.zeros(len(horizons)), np.zeros(len(horizons), dtype=np.int64)
        for features, padding, targets in loader:
            steps += 1
            factor = learning_rate_factor(steps, total_steps, config)
            for opt, rates in zip(optimizers, base_lrs, strict=True):
                for group, rate in zip(opt.param_groups, rates, strict=True):
                    group["lr"] = rate * factor
                opt.zero_grad(set_to_none=True)
            predicted = model(features.to(resolved_device), padding.to(resolved_device))
            targets = targets.to(resolved_device)
            loss, _ = part4_training_loss(predicted, targets, config)
            auxiliary = getattr(model, "aux_loss", None)
            if auxiliary is not None:
                loss = loss + config["aux_loss_weight"] * auxiliary
            if not torch.isfinite(loss):
                raise ValueError("Training loss became non-finite")
            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(), config["grad_clip"], error_if_nonfinite=True
            )
            for optimizer in optimizers:
                optimizer.step()
            finite = torch.isfinite(targets)
            errors = torch.where(finite, predicted.detach() - targets, 0) * scale_tensor
            sum_squared += errors.square().sum(dim=0).double().cpu().numpy()
            counts += finite.sum(dim=0).cpu().numpy()
        values = _predict(model, valid_windows, config, resolved_device, mean, scale)
        predicted_valid = pd.DataFrame(
            values, index=valid_features.get_index(), columns=horizon_columns(horizons)
        )
        metrics = part4_prediction_metrics(predicted_valid, valid_targets)
        score = metrics["rank_ic"]
        if score is None or not math.isfinite(score):
            raise ValueError("Validation has no defined 1-day daily RankIC cross sections")
        if score > best_score:
            best_score, best_epoch, best_metrics = score, epoch, copy.deepcopy(metrics)
            best_state = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }
        row = {
            "epoch": epoch,
            **metrics,
            "best_rank_ic": best_score,
            "train_rmse": float(np.sqrt(sum_squared[0] / counts[0])),
            "train_rmse_per_horizon": dict(
                zip(horizon_columns(horizons), np.sqrt(sum_squared / counts).tolist(), strict=True)
            ),
            "optimizer_steps": steps,
            "learning_rates": [group["lr"] for opt in optimizers for group in opt.param_groups],
            "elapsed_seconds": time.perf_counter() - started,
        }
        history.append(row)
        if epoch_callback is not None:
            epoch_callback(epoch, copy.deepcopy(row))
    if best_state is None:
        raise RuntimeError("No validation-selected checkpoint produced")
    model.load_state_dict(best_state)
    model.eval()
    return Part4TrainedCandidate(
        config=config,
        horizons=horizons,
        seed=seed,
        model=model,
        target_mean=mean,
        target_std=scale,
        history=history,
        best_epoch=best_epoch,
        best_valid_metrics=best_metrics,
        parameter_count=sum(p.numel() for p in model.parameters()),
        optimizer_steps=steps,
        fit_seconds=time.perf_counter() - started,
        initial_state_sha256=initial_digest,
        batch_order_sha256=batch_sampler.digest.hexdigest(),
        training_endpoints_labels_sha256=_endpoint_label_sha256(
            train_features.get_index(), train_targets
        ),
        optimizer_groups=groups,
        training_target_counts=target_counts.tolist(),
        device=str(resolved_device),
        threads=threads,
    )
