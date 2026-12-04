"""Validation-only M²FMoE versus MIRA mechanism screen on audited reservoir data.

The authentic baseline is imported from a separately pinned source snapshot.
Model execution reads a development-only artifact with no test observations.
Original split/normalization quirks remain explicit in the preparation manifest.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import random
import shutil
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pywt
import torch
from torch import nn
from torch.nn import functional as F

from financial_ts.architectures.innovation import InnovationRouterEncoder, LinearWindowAnchor
from financial_ts.hydrology_protocol import (
    HORIZON,
    INPUT_LEN,
    M2FMOE_COMMIT,
    PROTOCOL_VERSION,
    TRAIN_END_EXCLUSIVE,
    rolling_metrics,
    sha256_file,
)

MODEL_NAMES = ("official_m2fmoe", "innovation", "anchor", "innovation_mean",
               "innovation_static", "innovation_normalized")
CWT_SPEC = {"kernels": [1, 12, 24], "wavelet": "cgau7", "scales": 16,
            "sampling_frequency": 1.0, "input_len": 360, "retained_tail": 36,
            "dtype": "float32", "transform_full_history_before_tail": True}


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


@dataclass
class DevelopmentData:
    values: np.ndarray
    timestamps: np.ndarray
    train_origins: np.ndarray
    valid_origins: np.ndarray
    scaler_mean: float
    scaler_std: float
    metadata: dict[str, Any]
    artifact_sha256: str

    def origins(self, split: str) -> np.ndarray:
        if split == "train":
            return self.train_origins
        if split == "valid":
            return self.valid_origins
        raise ValueError("This development-only artifact exposes only train and valid splits")

    def batch(self, split: str, indices: slice | np.ndarray | list) -> tuple[np.ndarray, np.ndarray]:
        origins = np.atleast_1d(self.origins(split)[indices])
        x = self.values[origins[:, None] + np.arange(-INPUT_LEN, 0)]
        y = self.values[origins[:, None] + np.arange(HORIZON)]
        return (((x - self.scaler_mean) / self.scaler_std).astype(np.float32)[..., None],
                ((y - self.scaler_mean) / self.scaler_std).astype(np.float32)[..., None])

    def raw_targets(self, split: str) -> np.ndarray:
        origins = self.origins(split)
        return self.values[origins[:, None] + np.arange(HORIZON)][..., None]


def prepare_development_artifact(source: str | Path, output: str | Path,
                                 expected_sha256: str) -> dict:
    """Intake-only operation; create a file that physically excludes test values.

    Run this as a separate command before model execution. The original input
    file is verified against the preregistration and is not passed to training.
    """
    source, output = Path(source), Path(output)
    if sha256_file(source) != expected_sha256:
        raise ValueError("Prepared reservoir artifact differs from the registered source")
    with np.load(source, allow_pickle=False) as arrays:
        metadata = json.loads(str(arrays["metadata_json"]))
        if metadata.get("protocol_version") != PROTOCOL_VERSION:
            raise ValueError("Unsupported source hydrology protocol")
        pool_length = int(metadata["train_pool_rows"])
        values = arrays["values"][:pool_length]
        timestamps = arrays["timestamps"][:pool_length]
        train, valid = arrays["train_origins"], arrays["valid_origins"]
        scaler_mean, scaler_std = arrays["scaler_mean"], arrays["scaler_std"]
    if np.any(timestamps >= TRAIN_END_EXCLUSIVE):
        raise ValueError("Development view contains observations outside the original pool")
    metadata.update({"development_only": True, "test_values_present": False,
                     "source_prepared_sha256": expected_sha256,
                     "development_value_rows": len(values)})
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        existing = load_development(output)
        if existing.metadata["source_prepared_sha256"] != expected_sha256:
            raise FileExistsError("Development output already represents a different source")
        return {"path": str(output), "sha256": existing.artifact_sha256, "rows": len(values)}
    np.savez_compressed(output, values=values, timestamps=timestamps,
                        train_origins=train, valid_origins=valid,
                        scaler_mean=scaler_mean, scaler_std=scaler_std,
                        metadata_json=np.array(json.dumps(metadata, sort_keys=True)))
    return {"path": str(output), "sha256": sha256_file(output), "rows": len(values)}


def load_development(path: str | Path) -> DevelopmentData:
    path = Path(path)
    with np.load(path, allow_pickle=False) as arrays:
        if "test_origins" in arrays.files:
            raise ValueError("Model runner requires the separate development-only artifact")
        metadata = json.loads(str(arrays["metadata_json"]))
        data = DevelopmentData(arrays["values"], arrays["timestamps"],
                               arrays["train_origins"], arrays["valid_origins"],
                               float(arrays["scaler_mean"]), float(arrays["scaler_std"]),
                               metadata, sha256_file(path))
    if (metadata.get("development_only") is not True or metadata.get("test_values_present") is not False
            or metadata.get("protocol_version") != PROTOCOL_VERSION):
        raise ValueError("Unrecognized development-only artifact")
    if (data.values.ndim != 1 or data.values.shape != data.timestamps.shape
            or len(data.values) != metadata["train_pool_rows"]
            or not np.isfinite(data.values).all()
            or not np.isfinite([data.scaler_mean, data.scaler_std]).all()
            or data.scaler_std <= 0 or np.any(data.timestamps >= TRAIN_END_EXCLUSIVE)):
        raise ValueError("Invalid development observations or normalization")
    if not np.all(np.diff(data.timestamps) == np.timedelta64(1, "h")):
        raise ValueError("Development observations must be strictly hourly")
    for split in ("train", "valid"):
        origins = data.origins(split)
        if (origins.ndim != 1 or not len(origins) or not np.issubdtype(origins.dtype, np.integer)
                or np.any(origins < INPUT_LEN) or np.any(origins + HORIZON > len(data.values))):
            raise ValueError(f"Invalid {split} origin bounds")
        observed = hashlib.sha256(origins.astype("<i8").tobytes()).hexdigest()
        if observed != metadata["origin_audit"][split]["origin_array_sha256"]:
            raise ValueError(f"Development {split} origin hash mismatch")
    return data


def cwt_features(x: torch.Tensor, *, retain_tail: int = 36) -> tuple[np.ndarray, np.ndarray]:
    """Compute the declared public transform from a full observed 360-hour window.

    Only the returned power is truncated. PyWavelets still sees all 360 points.
    Symmetric smoothing is inside the already-observed input history, never the
    future target. Array conventions match the pinned official CWT helper.
    """
    if x.ndim != 3 or x.shape[1:] != (INPUT_LEN, 1) or x.dtype != torch.float32:
        raise ValueError("CWT expects float32 (B,360,1) complete history")
    if not 1 <= retain_tail <= INPUT_LEN:
        raise ValueError("Invalid retained CWT tail")
    x = x.detach().cpu()
    scales = np.logspace(1, np.log10(INPUT_LEN // 2), num=16, base=10)
    power, frequencies = [], []
    for kernel_size in (1, 12, 24):
        smooth = x
        if kernel_size > 1:
            signal = x.permute(0, 2, 1)
            kernel = torch.ones(1, 1, kernel_size, dtype=x.dtype) / kernel_size
            signal = F.pad(signal, (kernel_size // 2, kernel_size - 1 - kernel_size // 2),
                           mode="replicate")
            smooth = F.conv1d(signal, kernel).permute(0, 2, 1)
        differences = torch.diff(smooth, dim=1, prepend=smooth[:, :1])
        array = differences.numpy().astype(np.float32).transpose(0, 2, 1).reshape(len(x), INPUT_LEN)
        coefficients, freqs = pywt.cwt(array, scales, "cgau7", sampling_period=1.0)
        spectral_power = (np.abs(coefficients) ** 2).transpose(1, 0, 2)
        power.append(spectral_power[:, None, :, -retain_tail:, None])
        frequencies.append(freqs[:, None])
    return (np.concatenate(power, axis=-1).astype(np.float32),
            np.concatenate(frequencies, axis=-1).astype(np.float32))


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load pinned source {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def official_source_info(source: str | Path) -> dict:
    root = Path(source)
    manifest = json.loads((root / "SOURCE_MANIFEST.json").read_text())
    if manifest.get("commit") != M2FMOE_COMMIT:
        raise ValueError("Official source commit does not match the audited release")
    for file in ("model/M2FMoE.py", "util/tools.py", "util/time_features.py"):
        if sha256_file(root / file) != manifest["files_sha256"][file]:
            raise ValueError(f"Official source changed: {file}")
    return {"commit": M2FMOE_COMMIT, "core_sha256": sha256_file(root / "model/M2FMoE.py"),
            "tools_sha256": sha256_file(root / "util/tools.py"),
            "time_features_sha256": sha256_file(root / "util/time_features.py")}


def load_official_model(source: str | Path):
    official_source_info(source)
    return _load_module("mira_pinned_official_m2fmoe", Path(source) / "model/M2FMoE.py").M2FMoE


def official_model_kwargs(config: dict) -> dict:
    return {"seq_len": 360, "enc_in": 1, "pre_len": 72, "dec_in": 1,
            "dropout_rate": 0.0, "num_scales": 16, "expert_num": 3,
            "resolution_size": [12, 24], "use_revin": False,
            "hidden_dim": config["official_model"]["hidden_dim"],
            "moe_hidden_dim": 1, "ts_ratio": 0.1}


def validate_cwt_parity(data: DevelopmentData, source: str | Path, config: dict,
                        output_dir: str | Path) -> dict:
    """Compare to official helper and full-power forward using training input only."""
    root, output = Path(source), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    package_name = "mira_m2f_official_reference"
    package = types.ModuleType(package_name)
    package.__path__ = [str(root / "util")]
    sys.modules[package_name] = package
    reference = _load_module(f"{package_name}.tools", root / "util/tools.py")
    x, _ = data.batch("train", slice(0, 4))
    x = torch.from_numpy(x)
    own_power, own_freq = cwt_features(x)
    with contextlib.redirect_stdout(io.StringIO()):
        full_power, full_freq = reference.generate_cwt_from_tensor(
            x, [1, 12, 24], 1.0, 16, str(output), "train_parity", "train")
    power_difference = float(np.max(np.abs(own_power - full_power[..., -36:, :].numpy())))
    frequency_difference = float(np.max(np.abs(own_freq - full_freq.numpy())))
    torch.manual_seed(0)
    model = load_official_model(root)(**official_model_kwargs(config)).eval()
    full_frequency_batch = full_freq.unsqueeze(0).repeat(len(x), 1, 1)
    with torch.no_grad():
        full_result = model(x, full_power, full_frequency_batch)
        tail_result = model(x, torch.from_numpy(own_power),
                            torch.from_numpy(own_freq).unsqueeze(0).repeat(len(x), 1, 1))
    result_differences = [float(torch.max(torch.abs(a - b))) for a, b in zip(
        full_result, tail_result, strict=True)]
    if (power_difference != 0.0 or frequency_difference != 0.0
            or max(result_differences) > 1e-6):
        raise ValueError("Independent CWT/tail cache did not match the pinned official implementation")
    evidence = {"split_used": "train", "samples": len(x), "power_max_abs_difference": power_difference,
                "frequencies_max_abs_difference": frequency_difference,
                "forward_tuple_max_abs_differences": result_differences,
                "full_power_shape": list(full_power.shape), "tail_power_shape": list(own_power.shape),
                "passed": True, "official_source": official_source_info(root),
                "pywavelets_version": pywt.__version__, "torch_version": torch.__version__}
    write_json(output / "cwt_parity.json", evidence)
    return evidence


def ensure_cwt_cache(data: DevelopmentData, split: str, cache_dir: str | Path,
                     batch_size: int = 48) -> tuple[np.memmap, np.ndarray, dict]:
    """Bounded-memory cache keyed by data, origin roster, transform and versions."""
    origins = data.origins(split)  # Reject test before touching the cache directory.
    identity = {"development_sha256": data.artifact_sha256, "split": split, "spec": CWT_SPEC,
                "origins_sha256": data.metadata["origin_audit"][split]["origin_array_sha256"],
                "numpy": np.__version__, "pywavelets": pywt.__version__, "torch": torch.__version__}
    root = Path(cache_dir) / canonical_hash(identity)
    manifest_path = root / "manifest.json"
    shape = (len(origins), 1, 16, 36, 3)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("identity") != identity or not manifest.get("complete"):
            raise ValueError("CWT cache identity/commit marker does not match")
        for filename, digest in manifest["sha256"].items():
            if sha256_file(root / filename) != digest:
                raise ValueError(f"CWT cache hash mismatch: {filename}")
        power = np.load(root / "power.npy", mmap_mode="r", allow_pickle=False)
        if power.shape != shape or power.dtype != np.float32:
            raise ValueError("CWT cache array shape or dtype mismatch")
        return power, np.load(root / "frequencies.npy", allow_pickle=False), manifest
    root.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    temporary = root / "power.partial.npy"
    power = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=shape)
    freqs = None
    for first in range(0, len(origins), batch_size):
        stop = min(first + batch_size, len(origins))
        x, _ = data.batch(split, slice(first, stop))
        features, frequencies = cwt_features(torch.from_numpy(x))
        power[first:stop] = features
        if freqs is None:
            freqs = frequencies
        if first % (batch_size * 100) == 0:
            print(json.dumps({"event": "cwt_cache_progress", "split": split,
                              "completed": stop, "total": len(origins),
                              "elapsed_seconds": time.monotonic() - start}), flush=True)
    power.flush()
    del power
    temporary.replace(root / "power.npy")
    np.save(root / "frequencies.npy", freqs)
    manifest = {"identity": identity, "complete": True, "shape": list(shape),
                "elapsed_seconds": time.monotonic() - start,
                "bytes": (root / "power.npy").stat().st_size,
                "sha256": {file: sha256_file(root / file)
                           for file in ("power.npy", "frequencies.npy")}}
    write_json(manifest_path, manifest)
    return np.load(root / "power.npy", mmap_mode="r", allow_pickle=False), freqs, manifest


def build_model(name: str, seed: int, config: dict, official_source: str | Path) -> nn.Module:
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown registered architecture {name!r}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if name == "official_m2fmoe":
        return load_official_model(official_source)(**official_model_kwargs(config))
    if name == "anchor":
        return LinearWindowAnchor(d_feat=1, window_size=360, output_dim=72)
    return InnovationRouterEncoder(
        d_feat=1, d_model=config["candidate"]["width"], output_dim=72,
        window_size=360, scales=tuple(config["candidate"]["scales"]),
        num_layers=1, dropout=0.0, detrend="mean" if name == "innovation_mean" else "affine",
        routing="static" if name == "innovation_static" else "dynamic",
        value_mode="normalized" if name == "innovation_normalized" else "raw",
    )


def _forward(model, name: str, x: torch.Tensor, power=None, frequencies=None):
    if name == "official_m2fmoe":
        prediction, alignment, diversity, _, _ = model(x, power, frequencies)
        return prediction, alignment, diversity
    padding = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
    prediction = model(x, padding).unsqueeze(-1)
    zero = prediction.new_zeros(())
    return prediction, zero, zero


def _evaluate(model, name: str, data: DevelopmentData, batch_size: int, cache=None):
    model.eval()
    predictions = []
    with torch.no_grad():
        for first in range(0, len(data.valid_origins), batch_size):
            stop = min(first + batch_size, len(data.valid_origins))
            x, _ = data.batch("valid", slice(first, stop))
            x = torch.from_numpy(x)
            power, frequencies = None, None
            if cache is not None:
                power = torch.from_numpy(np.array(cache[0][first:stop], copy=True))
                frequencies = torch.from_numpy(cache[1]).unsqueeze(0).expand(stop - first, -1, -1)
            prediction, _, _ = _forward(model, name, x, power, frequencies)
            if prediction.shape != (stop - first, HORIZON, 1):
                raise ValueError("Model returned an invalid forecast shape")
            predictions.append(prediction.numpy())
    raw_prediction = np.concatenate(predictions).astype(np.float64) * data.scaler_std + data.scaler_mean
    target = data.raw_targets("valid")
    clipped = np.maximum(raw_prediction, 0.0)
    metrics = {"first8": rolling_metrics(clipped, target, 8),
               "full72": rolling_metrics(clipped, target, 72),
               "selection_original_units_sse": float(np.square(clipped - target).sum()),
               "negative_raw_forecast_count": int((raw_prediction < 0).sum())}
    return raw_prediction, clipped, target, metrics


def _verify_registered_inputs(config: dict, data: DevelopmentData, source: str | Path) -> dict:
    if (config["study"] != "m2fmoe_almaden_mechanism_screen_v1"
            or config.get("test_evaluation_enabled") is not False):
        raise ValueError("This runner supports only the registered validation-only mechanism screen")
    if (config["source_prepared_sha256"] != data.metadata["source_prepared_sha256"]
            or data.metadata["reservoir"] != config["reservoir"]
            or data.metadata["profile"] != config["data_profile"]):
        raise ValueError("Development data do not match the registered reservoir protocol")
    for split in ("train", "valid", "test"):
        if config["origin_sha256"][split] != data.metadata["origin_audit"][split]["origin_array_sha256"]:
            raise ValueError(f"Registered {split} origin hash mismatch")
    source_info = official_source_info(source)
    if source_info != config["official_source"]:
        raise ValueError("Official implementation differs from registered source")
    innovation_source = Path(__file__).parent / "architectures" / "innovation.py"
    if sha256_file(innovation_source) != config["candidate"]["source_sha256"]:
        raise ValueError("Candidate implementation changed after registration")
    code_root = Path(__file__).parent
    for relative, digest in config["adapter_source_sha256"].items():
        if sha256_file(code_root / relative) != digest:
            raise ValueError(f"Adapter or candidate dependency changed after registration: {relative}")
    if config["cwt"] != CWT_SPEC:
        raise ValueError("Registered CWT transform differs from the runner")
    if config["training"]["batch_size"] != 48 or config["training"]["threads"] != 1:
        raise ValueError("Mechanism screen requires the declared batch and CPU thread budget")
    return source_info


def run_comparison(config_path: str | Path, development_path: str | Path,
                   official_source: str | Path, output_dir: str | Path, cache_dir: str | Path,
                   *, models: list[str] | None = None, seeds: list[int] | None = None) -> dict:
    config = json.loads(Path(config_path).read_text())
    data = load_development(development_path)
    source_info = _verify_registered_inputs(config, data, official_source)
    config_sha = canonical_hash(config)
    models, seeds = models or config["models"], seeds or config["seeds"]
    if not set(models).issubset(config["models"] + config["optional_ablations"]):
        raise ValueError("Requested architecture was not registered")
    if not set(seeds).issubset(config["seeds"]):
        raise ValueError("Requested seed was not registered")
    torch.set_num_threads(config["training"]["threads"])
    torch.use_deterministic_algorithms(True)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    registration_path = output / "registration.json"
    if registration_path.exists():
        registration = json.loads(registration_path.read_text())
        if (registration["config_sha256"] != config_sha
                or registration["development_sha256"] != data.artifact_sha256):
            raise ValueError("Output directory already contains a different registered study")
    else:
        registration = {"config": config, "config_sha256": config_sha,
                        "development_sha256": data.artifact_sha256,
                        "official_source": source_info,
                        "origin_sha256": config["origin_sha256"],
                        "created_unix_seconds": time.time(), "test_outcomes_accessible": False,
                        "runtime": {"python": sys.version.split()[0], "numpy": np.__version__,
                                    "torch": torch.__version__, "pywavelets": pywt.__version__}}
        write_json(registration_path, registration)
    # Registration is committed before feature computation or validation prediction.
    parity_path = output / "source_parity" / "cwt_parity.json"
    if "official_m2fmoe" in models:
        if not parity_path.exists():
            validate_cwt_parity(data, official_source, config, output / "source_parity")
        else:
            parity = json.loads(parity_path.read_text())
            if parity.get("passed") is not True or parity["official_source"] != source_info:
                raise ValueError("Saved CWT parity evidence is incompatible")
        train_cache = ensure_cwt_cache(data, "train", cache_dir, config["training"]["batch_size"])
        valid_cache = ensure_cwt_cache(data, "valid", cache_dir, config["training"]["batch_size"])
    else:
        train_cache = valid_cache = None
    results = {}
    for seed in seeds:
        for name in models:
            _verify_registered_inputs(config, data, official_source)
            run_dir = output / f"{name}_seed{seed}"
            completion = run_dir / "result.json"
            if completion.exists():
                result = json.loads(completion.read_text())
                if result.get("config_sha256") != config_sha or result.get("status") != "completed":
                    raise ValueError("Existing run is incompatible or incomplete")
                results[f"{name}_seed{seed}"] = result
                continue
            if run_dir.exists() and any(run_dir.iterdir()):
                raise FileExistsError(f"Refusing to overwrite a partial training run: {run_dir}")
            run_dir.mkdir(parents=True, exist_ok=True)
            model = build_model(name, seed, config, official_source)
            optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
            parameter_count = sum(p.numel() for p in model.parameters())
            write_json(run_dir / "run_manifest.json", {
                "model": name, "seed": seed, "config_sha256": config_sha,
                "parameters": parameter_count, "development_sha256": data.artifact_sha256,
                "origin_sha256": config["origin_sha256"], "status": "running",
                "started_unix_seconds": time.time(), "test_evaluation_enabled": False,
            })
            history, best, best_epoch = [], float("inf"), None
            start_run = time.monotonic()
            batch_size = config["training"]["batch_size"]
            for epoch in range(config["training"]["epochs"]):
                model.train()
                start_epoch = time.monotonic()
                loss_total, forecast_sum, auxiliary_sum, steps = 0.0, 0.0, 0.0, 0
                for first in range(0, len(data.train_origins), batch_size):
                    stop = min(first + batch_size, len(data.train_origins))
                    x_np, y_np = data.batch("train", slice(first, stop))
                    x, y = torch.from_numpy(x_np), torch.from_numpy(y_np)
                    power, frequencies = None, None
                    if name == "official_m2fmoe":
                        power = torch.from_numpy(np.array(train_cache[0][first:stop], copy=True))
                        frequencies = torch.from_numpy(train_cache[1]).unsqueeze(0).expand(stop - first, -1, -1)
                    optimizer.zero_grad(set_to_none=True)
                    prediction, alignment, diversity = _forward(model, name, x, power, frequencies)
                    if prediction.shape != y.shape:
                        raise ValueError("Training forecast and target shapes differ")
                    forecast_loss = F.mse_loss(prediction, y, reduction="sum")
                    auxiliary = prediction.new_zeros(())
                    if name == "official_m2fmoe":
                        auxiliary = (config["official_model"]["alignment_weight"] * alignment
                                     + config["official_model"]["diversity_weight"] * diversity)
                    loss = forecast_loss + auxiliary
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite loss in {name}, seed {seed}, epoch {epoch}")
                    loss.backward()
                    optimizer.step()
                    loss_total += float(loss.detach())
                    forecast_sum += float(forecast_loss.detach())
                    auxiliary_sum += float(auxiliary.detach())
                    steps += 1
                raw, clipped, target, metrics = _evaluate(
                    model, name, data, batch_size, valid_cache if name == "official_m2fmoe" else None)
                entry = {"epoch": epoch + 1, "updates": steps, "train_samples": len(data.train_origins),
                         "learning_rate": optimizer.param_groups[0]["lr"],
                         "training_loss_sum": loss_total, "training_forecast_sse": forecast_sum,
                         "training_auxiliary_sum": auxiliary_sum,
                         "training_standardized_mse": forecast_sum / (len(data.train_origins) * HORIZON),
                         "validation": metrics, "seconds": time.monotonic() - start_epoch}
                history.append(entry)
                epoch_forecasts = run_dir / f"validation_epoch_{epoch + 1:03d}.npz"
                np.savez_compressed(epoch_forecasts, raw_prediction=raw, prediction=clipped,
                                    target=target, origins=data.valid_origins,
                                    timestamps=data.timestamps[data.valid_origins],
                                    metadata_json=np.array(json.dumps({"model": name, "seed": seed,
                                        "epoch": epoch + 1, "split": "valid", "config_sha256": config_sha})))
                if metrics["selection_original_units_sse"] < best:
                    best, best_epoch = metrics["selection_original_units_sse"], epoch + 1
                    torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                                "model": name, "seed": seed, "epoch": best_epoch, "config": config,
                                "config_sha256": config_sha, "development_sha256": data.artifact_sha256,
                                "validation": metrics}, run_dir / "best_checkpoint.pt")
                    shutil.copyfile(epoch_forecasts, run_dir / "validation_forecasts.npz")
                write_json(run_dir / "history.json", history)
                print(json.dumps({"event": "epoch_completed", "model": name, "seed": seed, **entry}), flush=True)
                # Same post-epoch type4 scheduling convention as the source helper.
                for group in optimizer.param_groups:
                    group["lr"] = config["training"]["learning_rate"] * (0.98 ** epoch)
            torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                        "model": name, "seed": seed, "epoch": len(history), "config_sha256": config_sha},
                       run_dir / "last_checkpoint.pt")
            result = {"status": "completed", "model": name, "seed": seed,
                      "config_sha256": config_sha, "development_sha256": data.artifact_sha256,
                      "origin_sha256": config["origin_sha256"], "parameters": parameter_count,
                      "completed_epochs": len(history), "total_updates": sum(e["updates"] for e in history),
                      "selected_epoch": best_epoch, "validation": history[best_epoch - 1]["validation"],
                      "elapsed_seconds": time.monotonic() - start_run, "test_evaluated": False,
                      "artifacts": {file: {"sha256": sha256_file(run_dir / file),
                                           "bytes": (run_dir / file).stat().st_size}
                                    for file in ("best_checkpoint.pt", "last_checkpoint.pt", "history.json",
                                                 "validation_forecasts.npz")}}
            write_json(completion, result)
            write_json(run_dir / "run_manifest.json", result)
            results[f"{name}_seed{seed}"] = result
            write_json(output / "completed_runs.json", results)
            print(json.dumps({"event": "run_completed", **result}), flush=True)
    return {"config_sha256": config_sha, "runs": results, "test_evaluated": False}
