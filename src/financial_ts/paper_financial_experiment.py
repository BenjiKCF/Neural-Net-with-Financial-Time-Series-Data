"""Equal-budget, five-seed architecture experiment on the audited paper periods.

Training, validation checkpoint selection, and historical-test release are
separate commands. Every registered fit must finish before any test forecasts
are released. Numerical weights and forecasts remain independently inspectable.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

from financial_ts.paper_financial_data import file_sha256


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def array_sha256(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def source_identity():
    root = Path(__file__).resolve().parents[2]
    files = [
        "src/financial_ts/paper_financial_experiment.py",
        "src/financial_ts/paper_financial_data.py",
        "src/financial_ts/paper_protocols.py",
        "src/financial_ts/architectures/innovation.py",
        "src/financial_ts/architectures/paper_financial.py",
        "src/financial_ts/architectures/financial.py",
        "src/financial_ts/architectures/panel_regime.py",
    ]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    return {"base_git_commit": commit, "files": {
        name: file_sha256(root / name) for name in files
    }}


def validate_config(config):
    from financial_ts.architectures.paper_financial import build_paper_financial_model

    if config.get("schema_version") != 1 or config.get("study_id") != "F1-paper-periods":
        raise ValueError("Unknown financial paper study")
    if config.get("seeds") != [0, 1, 2, 3, 4]:
        raise ValueError("F1 requires the five declared seeds, 0 through 4")
    models = config.get("models", [])
    if not models or len(set(models)) != len(models):
        raise ValueError("A unique registered model roster is required")
    for name in models:
        build_paper_financial_model(name, **config["model_parameters"])
    training = config["training"]
    if (type(training["epochs"]) is not int or training["epochs"] < 1
            or training["optimizer"] != "AdamW" or training["loss"] != "MSE"
            or training["checkpoint_metric"] != "validation_rank_ic"
            or training["batch_unit"] != "complete_trading_date"
            or not math.isfinite(training["learning_rate"]) or training["learning_rate"] <= 0
            or not math.isfinite(training["weight_decay"]) or training["weight_decay"] < 0
            or not math.isfinite(training["gradient_clip_value"])
            or training["gradient_clip_value"] <= 0):
        raise ValueError("Unsupported common training contract")
    if config.get("label_definition") != "master_public_t1_t5":
        raise ValueError("F1 pins the public MASTER label")
    if config.get("purge_policy") != "contained":
        raise ValueError("F1 requires target-contained date partitions")
    if config.get("test_release") != "after_all_registered_validation_fits":
        raise ValueError("The complete-roster test release rule is mandatory")
    return config


class PaperPanel:
    """Shared-row memory maps; materialize only one complete trading date."""

    def __init__(self, directory, *, verify=False):
        self.root = Path(directory).resolve()
        self.manifest = read_json(self.root / "manifest.json")
        if self.manifest.get("status") != "complete":
            raise ValueError("The feature cache is incomplete")
        if verify:
            for name, expected in self.manifest["files"].items():
                path = self.root / name
                if (path.stat().st_size != expected["bytes"]
                        or file_sha256(path) != expected["sha256"]):
                    raise ValueError(f"Feature cache corruption: {name}")
        self.contract = read_json(self.root / "split-contract.json")
        self.features = self.array("features")
        self.history = self.array("history")
        self.labels = self.array("labels")
        self.dates = self.array("dates")
        self.instrument_ids = self.array("instrument_ids")
        if (self.features.shape != (len(self.labels) + 1, 221)
                or self.history.shape != (len(self.labels), 8)):
            raise ValueError("F1 requires 221 factors and exactly eight calendar positions")
        if (self.contract["label_definition_id"] != "master_public_t1_t5"
                or self.contract["purge_policy"] != "contained"):
            raise ValueError("Wrong target or split purge in cache")
        self._splits = {}

    def array(self, name):
        return np.load(self.root / f"{name}.npy", mmap_mode="r", allow_pickle=False)

    def split(self, name):
        if name not in {"train", "valid", "test"}:
            raise ValueError("Unknown split")
        if name not in self._splits:
            self._splits[name] = tuple(self.array(f"{name}_{part}") for part in (
                "indices", "group_offsets", "group_dates"
            ))
        return self._splits[name]

    def batch(self, rows):
        history = self.history[rows]
        return torch.from_numpy(self.features[history]), torch.from_numpy(history == 0)


def training_labels(values):
    """MASTER learning view: finite labels, 2.5% tails, then sample-SD z score.

    Returns indices relative to the complete inference-date panel. The panel
    remains complete during the forward pass; only the objective is filtered.
    """
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError("Expected one cross-sectional label vector")
    finite = np.flatnonzero(np.isfinite(values))
    order = np.argsort(values[finite], kind="stable")
    trim = int(0.025 * len(finite))
    selected = finite[order[trim:len(finite) - trim if trim else len(finite)]]
    if len(selected) < 2:
        raise ValueError("Fewer than two training labels remain")
    targets = torch.from_numpy(values[selected].copy())
    scale = targets.std(correction=1)
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate training-date label variance")
    return selected, (targets - targets.mean()) / scale


def _correlation(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    left, right = left - left.mean(), right - right.mean()
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(left @ right / denominator) if denominator > 0 else None


def daily_metrics(predictions, labels, offsets):
    predictions, labels = np.asarray(predictions), np.asarray(labels)
    offsets = np.asarray(offsets)
    if (predictions.shape != labels.shape or predictions.ndim != 1
            or offsets.ndim != 1 or len(offsets) < 2 or offsets[0] != 0
            or offsets[-1] != len(labels) or np.any(np.diff(offsets) < 2)
            or not np.isfinite(predictions).all()):
        raise ValueError("Invalid full-universe forecast arrays")
    daily_ic, daily_rank_ic, counts = [], [], []
    for first, last in zip(offsets[:-1], offsets[1:], strict=True):
        x, y = predictions[first:last], labels[first:last]
        finite = np.isfinite(y)
        x, y = x[finite], y[finite]
        counts.append(len(y))
        ic = _correlation(x, y) if len(y) > 1 else None
        ric = _correlation(rankdata(x), rankdata(y)) if len(y) > 1 else None
        daily_ic.append(np.nan if ic is None else ic)
        daily_rank_ic.append(np.nan if ric is None else ric)
    result = {"inference_rows": len(predictions), "scored_rows": int(sum(counts)),
              "total_dates": len(counts), "daily_standard_deviation_ddof": 0}
    for key, values in (("ic", daily_ic), ("rank_ic", daily_rank_ic)):
        values = np.asarray(values, dtype=np.float64)
        finite = values[np.isfinite(values)]
        if not len(finite):
            raise ValueError(f"No defined daily {key}")
        mean, std = float(finite.mean()), float(finite.std(ddof=0))
        result[key] = mean
        result[f"{key}_ir"] = mean / std if std > 0 else None
        result[f"{key}_dates"] = len(finite)
    return result, np.asarray(daily_ic), np.asarray(daily_rank_ic), np.asarray(counts)


def predict_split(model, panel, split):
    rows, offsets, dates = panel.split(split)
    predictions = np.empty(len(rows), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for first, last in zip(offsets[:-1], offsets[1:], strict=True):
            features, padding = panel.batch(rows[first:last])
            output = model(features, padding).reshape(-1)
            if output.shape != (last - first,) or not torch.isfinite(output).all():
                raise ValueError("Invalid prediction shape or value")
            predictions[first:last] = output.numpy()
    metrics, ic, rank_ic, counts = daily_metrics(predictions, panel.labels[rows], offsets)
    arrays = {"predictions": predictions, "labels": panel.labels[rows], "rows": rows,
              "group_offsets": offsets, "group_dates": dates, "daily_ic": ic,
              "daily_rank_ic": rank_ic, "daily_scored_counts": counts,
              "instrument_ids": panel.instrument_ids[rows]}
    return metrics, arrays


def innovation_diagnostics(model, panel):
    """Inspect the selected branch without fitting or selecting another model."""
    from financial_ts.architectures.innovation import InnovationRouterEncoder

    if not isinstance(model.model, InnovationRouterEncoder):
        return None, None
    rows, offsets, _ = panel.split("valid")
    parts = {name: [] for name in ("anchor", "correction", "routing_weights",
                                  "innovation_energy")}
    model.eval()
    with torch.no_grad():
        for first, last in zip(offsets[:-1], offsets[1:], strict=True):
            features, padding = panel.batch(rows[first:last])
            components = model.model.components(features, padding)
            for name in parts:
                parts[name].append(components[name].numpy())
    arrays = {name: np.concatenate(values) for name, values in parts.items()}
    anchor, correction = arrays["anchor"].ravel(), arrays["correction"].ravel()
    full = anchor + correction
    anchor_metrics, *_ = daily_metrics(anchor, panel.labels[rows], offsets)
    full_metrics, *_ = daily_metrics(full, panel.labels[rows], offsets)
    anchor_rms = float(np.sqrt(np.mean(anchor.astype(np.float64) ** 2)))
    correction_rms = float(np.sqrt(np.mean(correction.astype(np.float64) ** 2)))
    weights = arrays["routing_weights"]
    active = weights.sum(axis=1) > 0
    entropy = -(weights * np.log(np.maximum(weights, 1e-30))).sum(axis=1)
    metrics = {
        "scope": "Validation diagnostics of the jointly trained selected checkpoint; anchor-only output is not a separately refitted ablation",
        "anchor_rms": anchor_rms, "correction_rms": correction_rms,
        "correction_to_anchor_rms": correction_rms / anchor_rms if anchor_rms else None,
        "residual_gain": float(model.model.innovation.residual_gain.sigmoid().detach()),
        "mean_routing_weights": weights[active].mean(axis=0).astype(float).tolist(),
        "mean_routing_entropy": float(entropy[active].mean()),
        "active_rows": int(active.sum()), "total_rows": len(rows),
        "anchor_only_rank_ic": anchor_metrics["rank_ic"],
        "full_rank_ic": full_metrics["rank_ic"],
        "incremental_rank_ic_of_correction": full_metrics["rank_ic"] - anchor_metrics["rank_ic"],
    }
    arrays["rows"] = rows
    return metrics, arrays


def save_state(model, path):
    np.savez_compressed(path, **{
        key: value.detach().cpu().numpy() for key, value in model.state_dict().items()
    })


def load_state(model, path):
    expected = model.state_dict()
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != set(expected):
            raise ValueError("Checkpoint names do not match the architecture")
        state = {}
        for name, template in expected.items():
            value = arrays[name]
            if value.shape != tuple(template.shape) or not np.isfinite(value).all():
                raise ValueError(f"Invalid numerical checkpoint entry: {name}")
            converted = torch.from_numpy(value.copy()).to(dtype=template.dtype)
            if not torch.isfinite(converted).all():
                raise ValueError(f"Checkpoint entry overflows the model dtype: {name}")
            state[name] = converted
    model.load_state_dict(state, strict=True)


def file_manifest(directory):
    directory = Path(directory)
    return {str(path.relative_to(directory)): {
        "bytes": path.stat().st_size, "sha256": file_sha256(path)
    } for path in sorted(directory.rglob("*")) if path.is_file()
            and path.name not in {"manifest.json", "manifest.json.tmp"}}


def register_study(cache, output, config_path):
    """Freeze exact source/config/cache before observing any validation score."""
    config = validate_config(read_json(config_path))
    panel = PaperPanel(cache, verify=True)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    registration_path = output / "registration.json"
    identity = {"config": config, "source": source_identity(),
                "cache_manifest_sha256": file_sha256(panel.root / "manifest.json")}
    if registration_path.exists():
        existing = read_json(registration_path)
        if any(existing[key] != value for key, value in identity.items()):
            raise ValueError("Study registration cannot be changed after it is written")
        return existing
    if any((output / "fits").glob("*")):
        raise ValueError("Cannot register over preexisting fitted results")
    registration = {
        **identity, "registered_utc": utc_now(), "status": "registered_before_training",
        "cache_path_at_execution": str(panel.root),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "numpy": np.__version__, "device": "cpu", "threads_per_fit": 1},
        "split_counts": panel.manifest["splits"],
        "nominal_segments": panel.contract["nominal_segments"],
        "claim_scope": "Matched independent CSI300 comparison; no exact StockMamba reproduction",
    }
    write_json(registration_path, registration)
    return registration


def _assert_registration(output, cache):
    path = Path(output) / "registration.json"
    registration = read_json(path)
    if source_identity() != registration["source"]:
        raise ValueError("Source changed after experiment registration")
    if file_sha256(Path(cache) / "manifest.json") != registration["cache_manifest_sha256"]:
        raise ValueError("Different data cache from the registration")
    return registration


def train_fit(cache, output, model_name, seed):
    from financial_ts.architectures.paper_financial import build_paper_financial_model

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    registration = _assert_registration(output, cache)
    config = registration["config"]
    if model_name not in config["models"] or seed not in config["seeds"]:
        raise ValueError("Unregistered model or seed")
    directory = Path(output) / "fits" / f"{model_name}_seed{seed}"
    if (directory / "manifest.json").exists():
        return verify_fit(directory)
    directory.mkdir(parents=True, exist_ok=False)
    started, started_utc = time.perf_counter(), utc_now()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    panel = PaperPanel(cache)
    model = build_paper_financial_model(model_name, **config["model_parameters"])
    recipe = config["training"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["learning_rate"],
                                 weight_decay=recipe["weight_decay"])
    rows, offsets, dates = panel.split("train")
    objective = [training_labels(panel.labels[rows[first:last]])
                 for first, last in zip(offsets[:-1], offsets[1:], strict=True)]
    best_score, best_epoch, history = -math.inf, None, []
    order_hashes = []
    for epoch in range(recipe["epochs"]):
        epoch_started = time.perf_counter()
        order = np.random.default_rng(np.random.SeedSequence([seed, epoch, 20261204])).permutation(
            len(dates)
        )
        order_hashes.append(array_sha256(order.astype("<i8")))
        total_loss, total_labels = 0.0, 0
        model.train()
        for group in order:
            first, last = offsets[group:group + 2]
            features, padding = panel.batch(rows[first:last])
            selected, target = objective[group]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(features, padding).reshape(-1)
            loss = (prediction[selected] - target).square().mean()
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training objective at {model_name}/{seed}/{epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), recipe["gradient_clip_value"])
            optimizer.step()
            total_loss += float(loss.detach()) * len(target)
            total_labels += len(target)
        metrics, forecasts = predict_split(model, panel, "valid")
        improved = metrics["rank_ic"] > best_score
        if improved:
            best_score, best_epoch = metrics["rank_ic"], epoch + 1
            save_state(model, directory / "weights.npz")
            np.savez_compressed(directory / "validation_forecasts.npz", **forecasts)
        history.append({"epoch": epoch + 1, "training_mse": total_loss / total_labels,
                        "objective_rows": total_labels, "optimizer_steps": len(dates),
                        "validation": metrics, "selected": improved,
                        "runtime_seconds": time.perf_counter() - epoch_started})
        write_json(directory / "history.json", history)
        print(json.dumps({"model": model_name, "seed": seed, **history[-1]}), flush=True)
    load_state(model, directory / "weights.npz")
    replay_metrics, replay = predict_split(model, panel, "valid")
    with np.load(directory / "validation_forecasts.npz", allow_pickle=False) as stored:
        if not np.array_equal(replay["predictions"], stored["predictions"]):
            raise ValueError("Numerical checkpoint failed exact validation prediction replay")
    diagnostics, components = innovation_diagnostics(model, panel)
    if components is not None:
        np.savez_compressed(directory / "validation_components.npz", **components)
    receipt = {
        "schema_version": 1, "status": "complete", "study_id": config["study_id"],
        "model": model_name, "seed": seed, "best_epoch": best_epoch,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "epochs": recipe["epochs"], "optimizer_steps": len(dates) * recipe["epochs"],
        "training_order_sha256_by_epoch": order_hashes,
        "training_endpoint_sha256": array_sha256(rows),
        "validation_endpoint_sha256": array_sha256(replay["rows"]),
        "validation": replay_metrics, "checkpoint_replay": "exact float32 equality",
        "innovation_diagnostics": diagnostics,
        "registration_sha256": file_sha256(Path(output) / "registration.json"),
        "started_utc": started_utc, "completed_utc": utc_now(),
        "runtime_seconds": time.perf_counter() - started,
        "test_access": "No test split, targets or forecasts loaded by training/evaluation methods",
    }
    write_json(directory / "receipt.json", receipt)
    write_json(directory / "manifest.json", {"status": "complete", "files": file_manifest(directory)})
    return receipt


def verify_fit(directory):
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    if manifest.get("status") != "complete" or file_manifest(directory) != manifest["files"]:
        raise ValueError(f"Incomplete or corrupt fit: {directory}")
    receipt = read_json(directory / "receipt.json")
    with np.load(directory / "validation_forecasts.npz", allow_pickle=False) as values:
        metrics, ic, ric, counts = daily_metrics(
            values["predictions"], values["labels"], values["group_offsets"]
        )
        if metrics != receipt["validation"]:
            raise ValueError("Recomputed validation metrics differ")
        for name, computed in (("daily_ic", ic), ("daily_rank_ic", ric),
                               ("daily_scored_counts", counts)):
            if not np.array_equal(computed, values[name], equal_nan=True):
                raise ValueError(f"Recomputed {name} differs")
        if array_sha256(values["rows"]) != receipt["validation_endpoint_sha256"]:
            raise ValueError("Validation endpoint identity changed")
    history = read_json(directory / "history.json")
    scores = [entry["validation"]["rank_ic"] for entry in history]
    if (len(history) != receipt["epochs"] or receipt["best_epoch"] != int(np.argmax(scores)) + 1
            or max(scores) != receipt["validation"]["rank_ic"]):
        raise ValueError("Checkpoint selection does not follow the registered rule")
    return receipt


def complete_roster(output):
    output = Path(output)
    registration = read_json(output / "registration.json")
    receipts = []
    for model in registration["config"]["models"]:
        for seed in registration["config"]["seeds"]:
            directory = output / "fits" / f"{model}_seed{seed}"
            if not (directory / "manifest.json").exists():
                raise ValueError(f"Registered fit is unfinished: {model}/seed{seed}")
            receipt = verify_fit(directory)
            if (receipt["registration_sha256"] != file_sha256(output / "registration.json")
                    or receipt["model"] != model or receipt["seed"] != seed):
                raise ValueError("Fit registration or identity mismatch")
            receipts.append(receipt)
    for seed in registration["config"]["seeds"]:
        paired = [receipt for receipt in receipts if receipt["seed"] == seed]
        for field in ("training_order_sha256_by_epoch", "optimizer_steps",
                      "training_endpoint_sha256", "validation_endpoint_sha256"):
            if any(receipt[field] != paired[0][field] for receipt in paired):
                raise ValueError(f"Model budgets or data are not paired: {field}")
    return registration, receipts


def train_roster(cache, output, *, workers=1, models=None, seeds=None):
    registration = _assert_registration(output, cache)
    config = registration["config"]
    models = config["models"] if models is None else models
    seeds = config["seeds"] if seeds is None else seeds
    tasks = [(model, seed) for seed in seeds for model in models]
    if workers == 1:
        return [train_fit(cache, output, model, seed) for model, seed in tasks]
    import multiprocessing

    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {pool.submit(train_fit, cache, output, model, seed): (model, seed)
                   for model, seed in tasks}
        return [future.result() for future in as_completed(pending)]


def release_test(cache, output):
    """Freeze completed validation roster, then evaluate every registered arm."""
    from financial_ts.architectures.paper_financial import build_paper_financial_model

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    registration = _assert_registration(output, cache)
    _, receipts = complete_roster(output)
    output = Path(output)
    selection = []
    for model in registration["config"]["models"]:
        model_receipts = [receipt for receipt in receipts if receipt["model"] == model]
        selection.append({"model": model, "mean_validation_rank_ic": float(np.mean([
            receipt["validation"]["rank_ic"] for receipt in model_receipts
        ]))})
    selection.sort(key=lambda record: (-record["mean_validation_rank_ic"], record["model"]))
    roster = {f"{receipt['model']}_seed{receipt['seed']}": file_sha256(
        output / "fits" / f"{receipt['model']}_seed{receipt['seed']}" / "manifest.json"
    ) for receipt in receipts}
    freeze_path = output / "test_release.json"
    if freeze_path.exists():
        freeze = read_json(freeze_path)
        if freeze["fit_manifest_sha256"] != roster or freeze["validation_ranking"] != selection:
            raise ValueError("Cannot change the frozen roster after test release")
    else:
        write_json(freeze_path, {
            "released_utc": utc_now(), "fit_manifest_sha256": roster,
            "validation_ranking": selection,
            "selection_rule": "Descending five-seed mean validation RankIC; lexical tie break",
            "test_rule": "Evaluate all registered arms; no post-test architecture reselection",
            "registration_sha256": file_sha256(output / "registration.json"),
        })
    panel = PaperPanel(cache)
    for receipt in receipts:
        key = f"{receipt['model']}_seed{receipt['seed']}"
        directory = output / "test" / key
        if (directory / "manifest.json").exists():
            continue
        directory.mkdir(parents=True, exist_ok=False)
        model = build_paper_financial_model(receipt["model"],
                                           **registration["config"]["model_parameters"])
        load_state(model, output / "fits" / key / "weights.npz")
        started = time.perf_counter()
        metrics, arrays = predict_split(model, panel, "test")
        np.savez_compressed(directory / "forecasts.npz", **arrays)
        write_json(directory / "receipt.json", {
            "model": receipt["model"], "seed": receipt["seed"], "test": metrics,
            "test_endpoint_sha256": array_sha256(arrays["rows"]),
            "test_release_sha256": file_sha256(freeze_path),
            "fit_manifest_sha256": roster[key], "runtime_seconds": time.perf_counter() - started,
            "completed_utc": utc_now(),
        })
        write_json(directory / "manifest.json", {"status": "complete", "files": file_manifest(directory)})
        print(json.dumps({"stage": "test", "model": receipt["model"],
                          "seed": receipt["seed"], **metrics}), flush=True)
    return summarize_study(output)


def summarize_study(output):
    output = Path(output)
    registration, receipts = complete_roster(output)
    results = []
    complete_test = (output / "test_release.json").exists()
    test_identity = None
    for model in registration["config"]["models"]:
        paired = [receipt for receipt in receipts if receipt["model"] == model]
        record = {"model": model, "parameters": paired[0]["parameters"], "seeds": len(paired),
                  "best_epochs": [receipt["best_epoch"] for receipt in paired],
                  "total_fit_seconds": sum(receipt["runtime_seconds"] for receipt in paired)}
        for split in ("validation", "test"):
            values = []
            for receipt in paired:
                if split == "validation":
                    values.append(receipt[split])
                    continue
                directory = output / "test" / f"{model}_seed{receipt['seed']}"
                if not (directory / "manifest.json").exists():
                    complete_test = False
                    break
                if read_json(directory / "manifest.json")["files"] != file_manifest(directory):
                    raise ValueError("Historical-test artifact corruption")
                test_receipt = read_json(directory / "receipt.json")
                key = f"{model}_seed{receipt['seed']}"
                freeze = read_json(output / "test_release.json")
                if (test_receipt["model"] != model or test_receipt["seed"] != receipt["seed"]
                        or test_receipt["test_release_sha256"] != file_sha256(
                            output / "test_release.json")
                        or freeze["registration_sha256"] != file_sha256(
                            output / "registration.json")
                        or test_receipt["fit_manifest_sha256"] != freeze[
                            "fit_manifest_sha256"][key]
                        or test_receipt["fit_manifest_sha256"] != file_sha256(
                            output / "fits" / key / "manifest.json")):
                    raise ValueError("Historical-test identity or release chain differs")
                with np.load(directory / "forecasts.npz", allow_pickle=False) as arrays:
                    recomputed, *_ = daily_metrics(arrays["predictions"], arrays["labels"],
                                                   arrays["group_offsets"])
                    if array_sha256(arrays["rows"]) != test_receipt["test_endpoint_sha256"]:
                        raise ValueError("Historical-test endpoint identity changed")
                    identity = {name: array_sha256(arrays[name]) for name in (
                        "rows", "labels", "group_offsets", "group_dates", "instrument_ids"
                    )}
                    if test_identity is not None and identity != test_identity:
                        raise ValueError("Historical-test observations differ across arms/seeds")
                    test_identity = identity
                if recomputed != test_receipt["test"]:
                    raise ValueError("Historical-test metric replay differs")
                values.append(recomputed)
            if len(values) != len(paired):
                continue
            record[split] = {}
            for metric in ("ic", "rank_ic", "ic_ir", "rank_ic_ir"):
                seed_values = [value[metric] for value in values]
                defined = sum(value is not None for value in seed_values)
                all_defined = defined == len(seed_values)
                record[split][metric] = {
                    "mean": float(np.mean(seed_values)) if all_defined else None,
                    "sd_ddof1": (float(np.std(seed_values, ddof=1))
                                 if all_defined and defined > 1 else None),
                    "defined_seeds": defined, "seed_values": seed_values,
                }
        results.append(record)
    results.sort(key=lambda record: (-record["validation"]["rank_ic"]["mean"], record["model"]))
    summary = {"schema_version": 1, "study_id": registration["config"]["study_id"],
               "status": "historical_test_complete" if complete_test else "validation_complete",
               "registration_sha256": file_sha256(output / "registration.json"),
               "fit_count": len(receipts), "selection_split": "validation",
               "validation_winner": results[0]["model"], "models": results,
               "scope": registration["claim_scope"],
               "uncertainty": "Sample SD across seeds; common dates mean seeds are not independent temporal replications"}
    write_json(output / "summary.json", summary)
    return summary


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="runs/paper-financial-cache")
    parser.add_argument("--output", default="runs/paper-financial-F1")
    parser.add_argument("--config", default="configs/paper_financial_F1.json")
    parser.add_argument("--action", choices=("register", "train", "test", "verify"), required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if args.action == "register":
        result = register_study(args.cache, args.output, args.config)
    elif args.action == "train":
        result = train_roster(args.cache, args.output, workers=args.workers,
                              models=args.models, seeds=args.seeds)
    elif args.action == "test":
        result = release_test(args.cache, args.output)
    else:
        result = summarize_study(args.output)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
