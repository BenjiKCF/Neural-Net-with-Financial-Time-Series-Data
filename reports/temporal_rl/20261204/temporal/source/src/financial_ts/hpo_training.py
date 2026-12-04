"""Training adapter for new hyperparameter studies, isolated from frozen trainers.

Only the train and validation segments are opened during fitting. Checkpoints
are selected by mean daily validation RankIC; inference reads features only.
Numerical checkpoints use NPZ arrays and JSON, never executable pickle objects.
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
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from qlib.data.dataset.handler import DataHandlerLP
from torch import nn
from torch.utils.data import DataLoader, Sampler

from financial_ts.catalog import RESEARCH_NEURAL_MODELS, build_mini_encoder
from financial_ts.model import SequenceForecastModel, _TemporalEncoder, _Windows

DEFAULT_CONFIG = {
    "architecture": "transformer",
    "d_feat": 157,
    "d_model": 64,
    "nhead": 4,
    "num_layers": 2,
    "dropout": 0.1,
    "architecture_kwargs": {},
    "sequence_length": 32,
    "optimizer": "adamw",
    "lr": 0.001,
    "weight_decay": 0.0001,
    "decay_mode": "selective",
    "batch_size": 128,
    "loss": "mse",
    "huber_delta": 1.0,
    "ic_weight": 0.1,
    "grad_clip": 1.0,
    "schedule": "constant",
    "warmup_fraction": 0.0,
    "min_lr_ratio": 0.05,
    "beta1": 0.9,
    "beta2": 0.999,
    "momentum": 0.9,
    "aux_loss_weight": 0.01,
    "muon_lr": 0.02,
    "muon_adjust_lr_fn": None,
}


def _positive_int(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def resolve_config(config: dict) -> dict:
    """Resolve and validate the training recipe without importing any test data."""
    if not isinstance(config, dict):
        raise ValueError("Candidate config must be a mapping")
    unknown = set(config) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown candidate parameters: {sorted(unknown)}")
    result = copy.deepcopy(DEFAULT_CONFIG | config)
    for name in ("batch_size", "sequence_length"):
        _positive_int(name, result[name])
    for name in ("lr", "muon_lr", "huber_delta", "grad_clip"):
        if not math.isfinite(result[name]) or result[name] <= 0:
            raise ValueError(f"{name} must be positive and finite")
    for name in ("weight_decay", "ic_weight", "aux_loss_weight"):
        if not math.isfinite(result[name]) or result[name] < 0:
            raise ValueError(f"{name} must be nonnegative and finite")
    for name in ("beta1", "beta2", "momentum"):
        if not math.isfinite(result[name]) or not 0 <= result[name] < 1:
            raise ValueError(f"{name} must be in [0,1)")
    for name in ("warmup_fraction", "min_lr_ratio"):
        if not math.isfinite(result[name]) or not 0 <= result[name] < 1:
            raise ValueError(f"{name} must be in [0,1)")
    for name, allowed in {
        "optimizer": {"adamw", "radam", "sgd", "muon"},
        "loss": {"mse", "huber", "ic"},
        "schedule": {"constant", "cosine"},
        "decay_mode": {"selective", "all"},
    }.items():
        if result[name] not in allowed:
            raise ValueError(f"{name} must be one of {sorted(allowed)}")
    if result["muon_adjust_lr_fn"] not in {None, "match_rms_adamw"}:
        raise ValueError("muon_adjust_lr_fn must be null or 'match_rms_adamw'")
    # Reuse the established shape and architecture validation without changing it.
    _adapter(result, device="cpu", threads=1, seed=0)
    if result["architecture"] in RESEARCH_NEURAL_MODELS:
        kwargs = result["architecture_kwargs"]
        if not isinstance(kwargs, dict) or kwargs.get("window_size") != result["sequence_length"]:
            raise ValueError("Research window_size must equal sequence_length")
        # Validate the new constructor without changing caller random state.
        with torch.random.fork_rng(devices=[]):
            _network(result)
    return result


def _adapter(config: dict, *, device: str, threads: int, seed: int):
    # This object supplies only feature/target window extraction in HPO. The
    # research network is constructed separately by _network, so the native
    # trainer and its archived default model catalog remain unchanged.
    identity = (
        {"architecture": "transformer", "architecture_kwargs": {}}
        if config["architecture"] in RESEARCH_NEURAL_MODELS
        else {}
    )
    return SequenceForecastModel(
        **{
            name: config[name]
            for name in (
                "architecture",
                "d_feat",
                "d_model",
                "nhead",
                "num_layers",
                "dropout",
                "architecture_kwargs",
                "batch_size",
                "lr",
                "weight_decay",
                "aux_loss_weight",
            )
        }
        | identity,
        device=device,
        num_threads=threads,
        seed=seed,
    )


def _network(config: dict) -> nn.Module:
    dimensions = {
        name: config[name]
        for name in (
            "d_feat",
            "d_model",
            "nhead",
            "num_layers",
            "dropout",
        )
    }
    if config["architecture"] == "transformer":
        return _TemporalEncoder(**dimensions)
    if config["architecture"] in RESEARCH_NEURAL_MODELS:
        from financial_ts.architectures.research2026 import build_research_encoder

        return build_research_encoder(
            config["architecture"], **dimensions, **config["architecture_kwargs"]
        )
    return build_mini_encoder(config["architecture"], **dimensions, **config["architecture_kwargs"])


def _no_decay(name: str, parameter: nn.Parameter) -> bool:
    return parameter.ndim < 2 or "norm" in name.lower() or name.endswith("bias")


def _muon_eligible(name: str, parameter: nn.Parameter) -> bool:
    """Conservatively assign only hidden 2D matrices to Muon."""
    excluded = ("projection", "embedding", "head", "readout", "output", "norm")
    # The financial regime model names its direct forecast heads ``experts``.
    # Nested MoE expert matrices in other architectures remain hidden layers.
    return (
        parameter.ndim == 2
        and name != "experts.weight"
        and not any(token in name.lower() for token in excluded)
    )


def build_optimizers(model: nn.Module, config: dict) -> tuple[list, list[dict]]:
    """Create disjoint optimizer groups and an inspectable parameter-name receipt."""
    kind = config["optimizer"]
    if kind == "muon" and not hasattr(torch.optim, "Muon"):
        raise ValueError("This PyTorch has no torch.optim.Muon; remove Muon from this study")
    buckets: dict[tuple[str, float], list] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        owner = (
            "muon"
            if kind == "muon" and _muon_eligible(name, parameter)
            else ("adamw" if kind == "muon" else kind)
        )
        decay = config["weight_decay"]
        if config["decay_mode"] == "selective" and _no_decay(name, parameter):
            decay = 0.0
        buckets.setdefault((owner, decay), []).append((name, parameter))
    if kind == "muon" and not any(owner == "muon" for owner, _ in buckets):
        raise ValueError("Architecture has no eligible hidden 2D weights for Muon")
    optimizers, receipt = [], []
    for owner in dict.fromkeys(owner for owner, _ in buckets):
        groups = []
        for (group_owner, decay), entries in buckets.items():
            if group_owner != owner:
                continue
            groups.append(
                {"params": [parameter for _, parameter in entries], "weight_decay": decay}
            )
            receipt.append(
                {
                    "optimizer": owner,
                    "weight_decay": decay,
                    "learning_rate": config["muon_lr"] if owner == "muon" else config["lr"],
                    "parameter_names": [name for name, _ in entries],
                    "parameter_count": sum(parameter.numel() for _, parameter in entries),
                }
            )
        if owner == "adamw":
            optimizer = torch.optim.AdamW(
                groups, lr=config["lr"], betas=(config["beta1"], config["beta2"])
            )
        elif owner == "radam":
            optimizer = torch.optim.RAdam(
                groups, lr=config["lr"], betas=(config["beta1"], config["beta2"])
            )
        elif owner == "sgd":
            optimizer = torch.optim.SGD(
                groups,
                lr=config["lr"],
                momentum=config["momentum"],
                nesterov=config["momentum"] > 0,
            )
        else:
            optimizer = torch.optim.Muon(
                groups,
                lr=config["muon_lr"],
                momentum=config["momentum"],
                adjust_lr_fn=config["muon_adjust_lr_fn"],
            )
        optimizers.append(optimizer)
    return optimizers, receipt


def learning_rate_factor(step: int, total_steps: int, config: dict) -> float:
    """One-based optimizer-step schedule, bounded by the declared total budget."""
    if not 1 <= step <= total_steps:
        raise ValueError("Optimizer step must be within the declared training budget")
    warmup = int(total_steps * config["warmup_fraction"])
    if warmup and step <= warmup:
        return step / warmup
    if config["schedule"] == "constant":
        return 1.0
    progress = (step - warmup - 1) / max(1, total_steps - warmup - 1)
    cosine = (1 + math.cos(math.pi * progress)) / 2
    return config["min_lr_ratio"] + (1 - config["min_lr_ratio"]) * cosine


class DateBatches(Sampler[list[int]]):
    """One complete supervised cross section per batch; shuffle dates only."""

    def __init__(self, index: pd.MultiIndex, seed: int):
        if "datetime" not in index.names:
            raise ValueError("Date-aware loss requires a datetime index level")
        dates = index.get_level_values("datetime")
        self.groups = [np.flatnonzero(dates == date).tolist() for date in dates.unique()]
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return len(self.groups)

    def __iter__(self):
        for position in torch.randperm(len(self.groups), generator=self.generator).tolist():
            yield self.groups[position]


def training_loss(predicted: torch.Tensor, targets: torch.Tensor, config: dict):
    mse = nn.functional.mse_loss(predicted, targets)
    if config["loss"] == "huber":
        loss = nn.functional.huber_loss(predicted, targets, delta=config["huber_delta"])
    elif config["loss"] == "ic" and len(targets) > 1:
        centered_pred = predicted - predicted.mean()
        centered_target = targets - targets.mean()
        # A constant target carries no ranking information. Its MSE still trains.
        if centered_target.square().sum().detach().item() <= 1e-12:
            loss = mse
        else:
            denominator = torch.sqrt(
                centered_pred.square().sum() * centered_target.square().sum() + 1e-8
            )
            correlation = (centered_pred * centered_target).sum() / denominator
            loss = mse + config["ic_weight"] * (1 - correlation)
    else:
        loss = mse
    return loss, mse


def prediction_metrics(prediction: pd.Series, targets: np.ndarray) -> dict:
    """Metrics on every supplied validation endpoint, with equal weight per day."""
    values = prediction.to_numpy(dtype=np.float64)
    target = np.asarray(targets, dtype=np.float64)
    if len(values) != len(target) or not len(values):
        raise ValueError("Predictions and labels must be nonempty and aligned")
    if not np.isfinite(values).all() or not np.isfinite(target).all():
        raise ValueError("Prediction scoring requires finite predictions and labels")
    frame = pd.DataFrame({"score": values, "label": target}, index=prediction.index)
    daily_ic, daily_rank = [], []
    for _, day in frame.groupby(level="datetime", sort=True):
        if len(day) > 1 and day["score"].nunique() > 1 and day["label"].nunique() > 1:
            daily_ic.append(float(day["score"].corr(day["label"])))
            daily_rank.append(float(day["score"].corr(day["label"], method="spearman")))
    return {
        "rank_ic": float(np.mean(daily_rank)) if daily_rank else None,
        "ic": float(np.mean(daily_ic)) if daily_ic else None,
        "rank_ic_days": len(daily_rank),
        "rmse": float(np.sqrt(np.mean((values - target) ** 2))),
        "mae": float(np.mean(np.abs(values - target))),
        "zero_return_rmse": float(np.sqrt(np.mean(target**2))),
        "evaluated_count": len(target),
    }


def _check_window_length(sampler, config):
    if len(sampler) and np.asarray(sampler[0]).shape[0] != config["sequence_length"]:
        raise ValueError("Dataset window length differs from candidate sequence_length")


def _predict_windows(model, windows, config, device, mean, scale):
    loader = DataLoader(windows, batch_size=config["batch_size"], shuffle=False, num_workers=0)
    outputs = []
    model.eval()
    with torch.inference_mode():
        for features, padding in loader:
            predicted = model(features.to(device), padding.to(device))
            outputs.append(predicted.detach().cpu().numpy().reshape(-1))
    if not outputs:
        return np.empty(0, dtype=np.float64)
    values = np.concatenate(outputs).astype(np.float64) * scale + mean
    if not np.isfinite(values).all():
        raise ValueError("Inference produced non-finite predictions")
    return values


@dataclass
class TrainedCandidate:
    config: dict
    seed: int
    model: nn.Module
    target_mean: float
    target_std: float
    history: list[dict]
    best_epoch: int
    best_valid_metrics: dict
    parameter_count: int
    optimizer_steps: int
    fit_seconds: float
    optimizer_groups: list[dict] = field(default_factory=list)
    device: str = "cpu"
    threads: int = 2

    def predict(self, dataset, segment="test") -> pd.Series:
        """Predict without reading labels, preserving every feature endpoint."""
        adapter = _adapter(self.config, device=self.device, threads=self.threads, seed=self.seed)
        sampler = adapter._features(dataset, segment, DataHandlerLP.DK_I)
        _check_window_length(sampler, self.config)
        torch.set_num_threads(self.threads)
        values = _predict_windows(
            self.model,
            _Windows(sampler, self.config["d_feat"]),
            self.config,
            adapter.device,
            self.target_mean,
            self.target_std,
        )
        return pd.Series(values, index=sampler.get_index(), name="score")

    def save(self, directory: str | Path) -> dict:
        """Save portable numerical state; refuse to overwrite an existing bundle."""
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        if (path / "weights.npz").exists() or (path / "metadata.json").exists():
            raise FileExistsError("Choose a new checkpoint directory")
        arrays = {
            name: value.detach().cpu().numpy() for name, value in self.model.state_dict().items()
        }
        np.savez_compressed(path / "weights.npz", **arrays)
        checksum = hashlib.sha256((path / "weights.npz").read_bytes()).hexdigest()
        metadata = {
            "schema_version": 1,
            "format": "financial_ts.hpo_training.npz",
            "weights_sha256": checksum,
            "selection_metric": "mean_daily_validation_rank_ic",
            "config": self.config,
            "seed": self.seed,
            "target_mean": self.target_mean,
            "target_std": self.target_std,
            "history": self.history,
            "best_epoch": self.best_epoch,
            "best_valid_metrics": self.best_valid_metrics,
            "parameter_count": self.parameter_count,
            "optimizer_steps": self.optimizer_steps,
            "fit_seconds": self.fit_seconds,
            "optimizer_groups": self.optimizer_groups,
            "precision": "float32",
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "original_device": self.device,
        }
        (path / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        return metadata

    @classmethod
    def load(cls, directory: str | Path, *, device: str = "cpu", threads: int = 2):
        path = Path(directory)
        metadata = json.loads((path / "metadata.json").read_text())
        if metadata.get("schema_version") != 1 or (
            metadata.get("format") != "financial_ts.hpo_training.npz"
        ):
            raise ValueError("Unsupported HPO checkpoint format")
        if (
            hashlib.sha256((path / "weights.npz").read_bytes()).hexdigest()
            != (metadata["weights_sha256"])
        ):
            raise ValueError("Checkpoint weights SHA256 mismatch")
        config = resolve_config(metadata["config"])
        resolved_device = SequenceForecastModel._resolve_device(device)
        model = _network(config)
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
        for key in ("target_mean", "target_std"):
            if not math.isfinite(metadata[key]):
                raise ValueError("Invalid checkpoint target normalization")
        if metadata["target_std"] <= 0:
            raise ValueError("Checkpoint target scale must be positive")
        _positive_int("threads", threads)
        return cls(
            config=config,
            model=model,
            device=str(resolved_device),
            threads=threads,
            **{
                key: metadata[key]
                for key in (
                    "seed",
                    "target_mean",
                    "target_std",
                    "history",
                    "best_epoch",
                    "best_valid_metrics",
                    "parameter_count",
                    "optimizer_steps",
                    "fit_seconds",
                    "optimizer_groups",
                )
            },
        )


def train_candidate(
    dataset,
    config: dict,
    *,
    seed: int,
    max_epochs: int,
    threads: int = 2,
    device: str = "cpu",
    epoch_callback: Callable[[int, dict], None] | None = None,
) -> TrainedCandidate:
    """Fit a full-budget candidate or propagate the caller's pruning exception."""
    # Must precede CUDA context creation when deterministic matrix kernels are used.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    started = time.perf_counter()
    config = resolve_config(config)
    _positive_int("max_epochs", max_epochs)
    _positive_int("threads", threads)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    adapter = _adapter(config, device=device, threads=threads, seed=seed)
    train_features, train_targets = adapter._supervised(dataset, "train")
    valid_features, valid_targets = adapter._supervised(dataset, "valid")
    _check_window_length(train_features, config)
    _check_window_length(valid_features, config)
    mean, scale = float(train_targets.mean()), float(train_targets.std(ddof=0))
    if not math.isfinite(mean) or not math.isfinite(scale):
        raise ValueError("Non-finite training target normalization")
    scale = scale if scale > 1e-12 else 1.0
    normalized = (train_targets - mean) / scale
    if not np.isfinite(normalized).all():
        raise ValueError("Non-finite normalized training labels")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    if adapter.device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    model = _network(config).to(adapter.device)
    optimizers, groups = build_optimizers(model, config)
    train_windows = _Windows(train_features, config["d_feat"], normalized)
    if config["loss"] == "ic":
        loader = DataLoader(
            train_windows,
            batch_sampler=DateBatches(train_features.get_index(), seed),
            num_workers=0,
        )
    else:
        loader = DataLoader(
            train_windows,
            batch_size=config["batch_size"],
            shuffle=True,
            num_workers=0,
            generator=torch.Generator().manual_seed(seed),
            drop_last=False,
        )
    valid_windows = _Windows(valid_features, config["d_feat"])
    total_steps = len(loader) * max_epochs
    base_lrs = [[group["lr"] for group in optimizer.param_groups] for optimizer in optimizers]
    best_score, best_state, best_epoch, best_metrics = -math.inf, None, None, None
    history, steps = [], 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_mse, total_expert_loss, count = 0.0, 0.0, 0
        for features, padding, targets in loader:
            steps += 1
            factor = learning_rate_factor(steps, total_steps, config)
            for optimizer, rates in zip(optimizers, base_lrs, strict=True):
                for group, rate in zip(optimizer.param_groups, rates, strict=True):
                    group["lr"] = rate * factor
                optimizer.zero_grad(set_to_none=True)
            predicted = model(features.to(adapter.device), padding.to(adapter.device))
            loss, mse = training_loss(predicted, targets.to(adapter.device), config)
            auxiliary = getattr(model, "aux_loss", 0.0)
            if auxiliary is not None:
                loss = loss + config["aux_loss_weight"] * auxiliary
            supervised_auxiliary = getattr(model, "supervised_auxiliary_loss", None)
            if supervised_auxiliary is not None:
                # New research models expose a separately configured direct
                # expert learning signal. It consumes training labels only.
                direct_expert_loss = supervised_auxiliary(
                    targets.to(adapter.device), config["huber_delta"]
                )
                loss = loss + direct_expert_loss
                total_expert_loss += direct_expert_loss.detach().item() * len(targets)
            if not torch.isfinite(loss):
                raise ValueError("Training loss became non-finite")
            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(), config["grad_clip"], error_if_nonfinite=True
            )
            for optimizer in optimizers:
                optimizer.step()
            total_mse += mse.detach().item() * len(targets)
            count += len(targets)
        values = _predict_windows(model, valid_windows, config, adapter.device, mean, scale)
        predicted_valid = pd.Series(values, index=valid_features.get_index(), name="score")
        metrics = prediction_metrics(predicted_valid, valid_targets)
        score = metrics["rank_ic"]
        if score is None or not math.isfinite(score):
            raise ValueError("Validation has no finite daily RankIC; inspect cross sections")
        if score > best_score:
            best_score, best_epoch, best_metrics = score, epoch, metrics.copy()
            best_state = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }
        row = {
            "epoch": epoch,
            **metrics,
            "best_rank_ic": best_score,
            "train_rmse": math.sqrt(total_mse / count) * scale,
            "optimizer_steps": steps,
            "learning_rates": [group["lr"] for opt in optimizers for group in opt.param_groups],
            "elapsed_seconds": time.perf_counter() - started,
        }
        if hasattr(model, "supervised_auxiliary_loss"):
            row["train_direct_expert_loss"] = total_expert_loss / count
        history.append(row)
        if epoch_callback is not None:
            epoch_callback(epoch, row.copy())
    if best_state is None:
        raise RuntimeError("No validation-selected checkpoint was produced")
    model.load_state_dict(best_state)
    model.eval()
    return TrainedCandidate(
        config=config,
        seed=seed,
        model=model,
        target_mean=mean,
        target_std=scale,
        history=history,
        best_epoch=best_epoch,
        best_valid_metrics=best_metrics,
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
        optimizer_steps=steps,
        fit_seconds=time.perf_counter() - started,
        optimizer_groups=groups,
        device=str(adapter.device),
        threads=threads,
    )
