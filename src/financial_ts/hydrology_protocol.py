"""Audited reconstruction of the public M²FMoE reservoir protocol.

This is an independently implemented data adapter, not the authors' model code.
The released validation/test rules are preserved, including their endpoint quirks.
Training sampling needs a declared GMM seed because the release does not fix one.
See docs/m2fmoe-protocol.md for the paper/code discrepancies and permitted claims.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import sys
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATASET_URL = "https://clp.engr.scu.edu/static/datasets/MCANN-datasets.zip"
DATASET_SHA256 = "6a4a722e2084d93823f5e4a4eafb5036adb68c54b7bb332d821fef871d564048"
DATASET_BYTES = 7_821_090
M2FMOE_COMMIT = "f306df4f186594dfedd2f856b2d8a67ab8e678c8"
MCANN_COMMIT = "50968c348854d3a3c078dd47387cab91d77f5ebc"
INPUT_LEN = 360
HORIZON = 72
ROLL = 8
TRAIN_START = np.datetime64("1991-07-01T23:30:00", "s")
TRAIN_END_EXCLUSIVE = np.datetime64("2018-06-30T23:30:00", "s")
TEST_START = np.datetime64("2018-07-01T00:30:00", "s")
TEST_END_EXCLUSIVE = np.datetime64("2019-07-01T00:30:00", "s")
PROTOCOL_VERSION = "m2fmoe-reservoir-reconstruction-v1"


@dataclass(frozen=True)
class ReservoirSpec:
    name: str
    sensor: str
    member_sha256: str
    normal_samples: int
    paper_oversampling_percent: int

    @property
    def member(self) -> str:
        return f"MCANN-datasets/reservoir_stor_{self.sensor}_sof24.tsv"


RESERVOIRS = {
    spec.name: spec
    for spec in (
        ReservoirSpec("Almaden", "4001",
                      "e811c3e0c87dfa294964179e1415684aeec6520a1eb96cf45d60a4ad688db68d",
                      30_000, 40),
        ReservoirSpec("Coyote", "4005",
                      "828b7b50c16c173bab05991376c59ade95bce01e8d8ce1274daa394fb02a33b0",
                      40_000, 40),
        ReservoirSpec("Lexington", "4007",
                      "64c0744b6f3d007c02f11a38e9cabaf743294ce6fdb3ba0e934eb44fb4bdd5f8",
                      40_000, 40),
        ReservoirSpec("Stevens_Creek", "4009",
                      "f91b7cf740b5a79fedf54d027a0b6f726c0053609b6b7428563884b7ec6585e5",
                      40_000, 20),
        ReservoirSpec("Vasona", "4011",
                      "8461933b09fa9be61976a975de9d06fd3e1466b692991d84d9908ee550dd2a8f",
                      40_000, 40),
    )
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_archive(path: str | Path) -> dict[str, Any]:
    """Fail closed if the pinned public data change; never extract ZIP paths."""
    path = Path(path)
    digest = sha256_file(path)
    if digest != DATASET_SHA256 or path.stat().st_size != DATASET_BYTES:
        raise ValueError(f"Dataset ZIP does not match pinned release: {digest}")
    with zipfile.ZipFile(path) as archive:
        if set(archive.namelist()) != {spec.member for spec in RESERVOIRS.values()}:
            raise ValueError("Dataset ZIP has unexpected members")
        for spec in RESERVOIRS.values():
            actual = hashlib.sha256(archive.read(spec.member)).hexdigest()
            if actual != spec.member_sha256:
                raise ValueError(f"Dataset member hash mismatch: {spec.member}")
    return {"url": DATASET_URL, "sha256": digest, "bytes": path.stat().st_size}


def load_reservoir(path: str | Path, name: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load and validate the exact released timeline, without interpolation."""
    spec = RESERVOIRS[name]
    with zipfile.ZipFile(path) as archive:
        raw = archive.read(spec.member)
    if hashlib.sha256(raw).hexdigest() != spec.member_sha256:
        raise ValueError(f"Dataset member hash mismatch: {spec.member}")
    frame = pd.read_csv(io.BytesIO(raw), sep="\t")
    if list(frame.columns) != ["TSC_TSTAMP_UTC", "TSC_VALUE_F"]:
        raise ValueError("Unexpected reservoir TSV schema")
    timestamps = pd.to_datetime(frame.iloc[:, 0], errors="raise").to_numpy(dtype="datetime64[s]")
    values = pd.to_numeric(frame.iloc[:, 1], errors="raise").to_numpy(dtype=np.float64)
    if not np.all(np.diff(timestamps).astype("timedelta64[s]") == np.timedelta64(3600, "s")):
        raise ValueError("Reservoir data have a duplicate timestamp or an hourly gap")
    selected = (timestamps >= TRAIN_START) & (timestamps < TEST_END_EXCLUSIVE)
    selected_times, selected_values = timestamps[selected], values[selected]
    expected = int((TEST_END_EXCLUSIVE - TRAIN_START) / np.timedelta64(1, "h"))
    if len(selected_times) != expected or selected_times[0] != TRAIN_START:
        raise ValueError("Reservoir data do not cover the complete released periods")
    if not np.isfinite(selected_values).all():
        raise ValueError("Missing reservoir values require a separately reviewed protocol")
    return selected_times, selected_values, {
        "sensor": spec.sensor, "member": spec.member,
        "member_sha256": spec.member_sha256,
        "raw_rows": len(values), "raw_first": str(timestamps[0]),
        "raw_last": str(timestamps[-1]), "selected_rows": len(selected_values),
        "selected_missing": 0, "hourly_gaps": 0,
    }


def released_validation_origins(pool_length: int, seed: int = 2007) -> np.ndarray:
    """Exact release rule for its finite data: 60 random windows, in draw order.

    data_lens is 360 + 72 + 1 in the source. Previous validation/neighbour tags
    are allowed, so the source does not reject duplicate or overlapping windows.
    """
    minimum = HORIZON
    maximum = pool_length - (INPUT_LEN + HORIZON + 1) - 1
    if maximum < minimum:
        raise ValueError("Training pool is too short for released validation sampling")
    rng = random.Random(seed)
    return np.array([rng.randint(minimum, maximum) + INPUT_LEN for _ in range(60)],
                    dtype=np.int64)


def released_test_origins(begin: int, end: int) -> np.ndarray:
    """Preserve the released range(...), which omits one last eligible origin."""
    if begin < INPUT_LEN or end - begin <= HORIZON:
        raise ValueError("Test interval has insufficient history or forecast targets")
    return begin + np.arange((end - begin - HORIZON) // ROLL, dtype=np.int64) * ROLL


def _blocked_origins(length: int, origins: np.ndarray, radius: int) -> np.ndarray:
    changes = np.zeros(length + 1, dtype=np.int64)
    starts = np.maximum(origins - radius, 0)
    ends = np.minimum(origins + radius + 1, length)
    np.add.at(changes, starts, 1)
    np.add.at(changes, ends, -1)
    return np.cumsum(changes[:-1]) > 0


def reconstruct_training_origins(
    pool_values: np.ndarray,
    valid_origins: np.ndarray,
    *,
    normal_samples: int,
    oversampling_percent: int,
    gmm_seed: int,
    train_seed: int = 1010,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Reconstruct released sampling, explicitly resolving its unset GMM seed.

    The original normal draw uses the index after the oversampling loop mutates
    it. Quotas are checked before each 18-window batch and may overshoot by 17.
    The substantial right margin (31 * 72 * 4 hours) is retained verbatim.
    """
    from sklearn import __version__ as sklearn_version
    from sklearn.mixture import GaussianMixture

    if not np.isfinite(pool_values).all():
        raise ValueError("Sampling reconstruction requires a finite training pool")
    low, high = HORIZON * 4, len(pool_values) - 31 * HORIZON * 4 - 1
    if high <= low or normal_samples <= 0 or not 0 <= oversampling_percent <= 100:
        raise ValueError("Invalid released sampling bounds or sample quota")
    differences = np.empty(len(pool_values), dtype=np.float64)
    differences[0] = 1.0  # This is the released first-difference sentinel.
    differences[1:] = np.where(
        pool_values[:-1] > 0,
        pool_values[1:] - pool_values[:-1],
        (pool_values[1:] + 1e-8) - (pool_values[:-1] + 1e-8),
    )
    diff_mean, diff_std = float(differences.mean()), float(differences.std())
    if diff_std <= 0:
        raise ValueError("Constant first differences cannot support the released GMM")
    differences = (differences - diff_mean) / diff_std
    model = GaussianMixture(n_components=3, random_state=gmm_seed)
    model.fit(differences.astype(np.float32).reshape(-1, 1))
    means = np.sort(model.means_.reshape(-1))
    lower, upper = float((means[0] + means[1]) / 2), float((means[1] + means[2]) / 2)
    tags = np.zeros(len(pool_values), dtype=np.int8)
    tags[_blocked_origins(len(pool_values), valid_origins, HORIZON - 1)] = 3
    available = int(np.count_nonzero(tags[low + INPUT_LEN:high + INPUT_LEN + 1] == 0))
    quota = normal_samples * oversampling_percent / 100
    if normal_samples + quota + 17 > available:
        raise ValueError("Requested sample quota exceeds available released origins")
    rng = random.Random(train_seed)
    origins, kinds = [], []
    normal_count, oversampled_count, draws = 0, 0, 0
    while normal_count < normal_samples:
        draws += 1
        if draws > 100 * (normal_samples + int(quota) + 1):
            raise RuntimeError("Sampling did not finish within its declared draw limit")
        start = rng.randint(low, high)
        future_diff = differences[start + INPUT_LEN:start + INPUT_LEN + HORIZON]
        extreme_index = None
        if np.max(future_diff) > upper:
            extreme_index = int(np.argmax(future_diff))
        elif np.min(future_diff) < lower:
            extreme_index = int(np.argmin(future_diff))
        if (oversampled_count < quota and extreme_index is not None
                and tags[start + INPUT_LEN] <= 0):
            start += extreme_index - 1 - 18 * 4
            for _ in range(18):
                start += 4
                if start > high or start < low:
                    continue
                origin = start + INPUT_LEN
                if tags[origin] not in (2, 3, 4):
                    origins.append(origin)
                    kinds.append(1)
                    tags[origin] = 4
                    oversampled_count += 1
        origin = start + INPUT_LEN
        if tags[origin] <= 0:
            origins.append(origin)
            kinds.append(0)
            tags[origin] = 4
            normal_count += 1
    return np.array(origins, dtype=np.int64), np.array(kinds, dtype=np.int8), {
        "normal_samples": normal_count, "oversampled_samples": oversampled_count,
        "total_samples": len(origins), "oversampling_percent": oversampling_percent,
        "oversampling_quota": quota, "oversampling_steps": 18, "oversampling_stride": 4,
        "oversampling_quota_overshoot": oversampled_count - quota, "random_draws": draws,
        "train_seed": train_seed, "gmm_seed": gmm_seed,
        "gmm_seed_is_reconstruction_choice": True,
        "gmm_components": 3, "gmm_converged": bool(model.converged_),
        "gmm_iterations": int(model.n_iter_), "gmm_means_sorted": means.tolist(),
        "gmm_thresholds": [lower, upper], "difference_mean": diff_mean,
        "difference_std": diff_std, "sklearn_version": sklearn_version,
        "draw_history_start_min": low, "draw_history_start_max": high,
        "normal_draw_uses_mutated_oversampling_index": True,
    }


@dataclass
class PreparedHydrology:
    """Arrays refer to target-start origins in one compact hourly timeline.

    x = values[origin-360:origin], y = values[origin:origin+72]. A single sensor
    is both input and target; all methods return channels-last (B, T, 1) arrays.
    Materialize mini-batches, not the entire 40k-window training set at once.
    """

    values: np.ndarray
    timestamps: np.ndarray
    train_origins: np.ndarray
    valid_origins: np.ndarray
    test_origins: np.ndarray
    train_is_oversampled: np.ndarray
    scaler_mean: float
    scaler_std: float
    metadata: dict[str, Any]

    @property
    def input_len(self) -> int:
        return INPUT_LEN

    @property
    def horizon(self) -> int:
        return HORIZON

    @property
    def target_sensor(self) -> str:
        return str(self.metadata["sensor"])

    def origins(self, split: str) -> np.ndarray:
        aliases = {"train": "train", "valid": "valid", "val": "valid",
                   "validation": "valid", "test": "test"}
        if split not in aliases:
            raise ValueError(f"Unknown split {split!r}")
        return getattr(self, f"{aliases[split]}_origins")

    def windows(self, split: str, indices=None, *, scaled: bool = True):
        origins = self.origins(split)
        if indices is not None:
            origins = np.atleast_1d(origins[indices])
        x = self.values[origins[:, None] + np.arange(-INPUT_LEN, 0)]
        y = self.values[origins[:, None] + np.arange(HORIZON)]
        if scaled:
            x, y = (x - self.scaler_mean) / self.scaler_std, (y - self.scaler_mean) / self.scaler_std
        return x.astype(np.float32)[..., None], y.astype(np.float32)[..., None]

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return values * self.scaler_std + self.scaler_mean


def _origin_audit(prepared: PreparedHydrology) -> dict:
    result: dict[str, Any] = {}
    for split in ("train", "valid", "test"):
        origins = prepared.origins(split)
        result[split] = {
            "count": len(origins), "unique_origins": len(np.unique(origins)),
            "first_origin": str(prepared.timestamps[origins.min()]),
            "last_origin": str(prepared.timestamps[origins.max()]),
            "origin_array_sha256": hashlib.sha256(origins.astype("<i8").tobytes()).hexdigest(),
        }
    valid = prepared.valid_origins
    distances = np.abs(valid[:, None] - valid[None, :])
    result["validation_pairs_with_overlapping_targets"] = int(
        np.count_nonzero(np.triu(distances < HORIZON, k=1)))
    result["validation_pairs_with_overlapping_full_windows"] = int(
        np.count_nonzero(np.triu(distances < INPUT_LEN + HORIZON, k=1)))
    target_blocked = _blocked_origins(len(prepared.values), valid, HORIZON - 1)
    full_blocked = _blocked_origins(len(prepared.values), valid, INPUT_LEN + HORIZON - 1)
    result["train_windows_overlapping_validation_targets"] = int(
        target_blocked[prepared.train_origins].sum())
    result["train_windows_overlapping_validation_full_windows"] = int(
        full_blocked[prepared.train_origins].sum())
    result["last_test_target_timestamp"] = str(
        prepared.timestamps[prepared.test_origins.max() + HORIZON - 1])
    return result


def prepare_reservoir(
    archive_path: str | Path, name: str, *, gmm_seed: int = 2025,
    profile: str = "paper_reconstructed",
) -> PreparedHydrology:
    """Prepare paper settings plus released sampling, with every resolution named.

    paper_reconstructed uses the paper's 20% Stevens Creek oversampling.
    released_config_reconstructed uses the predecessor's 40% configuration.
    Neither profile asserts that unpublished original training indices are known.
    """
    if profile not in ("paper_reconstructed", "released_config_reconstructed"):
        raise ValueError(f"Unknown reconstruction profile {profile!r}")
    timestamps, values, intake = load_reservoir(archive_path, name)
    pool_length = int((TRAIN_END_EXCLUSIVE - TRAIN_START) / np.timedelta64(1, "h"))
    begin = int((TEST_START - TRAIN_START) / np.timedelta64(1, "h"))
    end = len(values)
    valid = released_validation_origins(pool_length)
    spec = RESERVOIRS[name]
    percent = spec.paper_oversampling_percent if profile == "paper_reconstructed" else 40
    train, kinds, sampling = reconstruct_training_origins(
        values[:pool_length], valid, normal_samples=spec.normal_samples,
        oversampling_percent=percent, gmm_seed=gmm_seed,
    )
    mean, std = float(values[:pool_length].mean()), float(values[:pool_length].std())
    metadata = {
        "protocol_version": PROTOCOL_VERSION, "profile": profile,
        "reservoir": name, "sensor": spec.sensor, "input_len": INPUT_LEN,
        "horizon": HORIZON, "rolling_stride": ROLL,
        "train_start": str(TRAIN_START), "train_end_exclusive": str(TRAIN_END_EXCLUSIVE),
        "test_start": str(TEST_START), "test_end_exclusive": str(TEST_END_EXCLUSIVE),
        "train_pool_rows": pool_length, "test_period_hours": end - begin,
        "validation_seed": 2007, "validation_method": "released_random_windows",
        "validation_sampling_with_replacement_allowed": True,
        "validation_data_lens_guard": INPUT_LEN + HORIZON + 1,
        "scaler_fit": "entire_pretest_pool_including_validation_values",
        "scaler_count": pool_length, "scaler_mean": mean, "scaler_std": std,
        "scaler_ddof": 0, "test_last_eligible_origin_omitted_as_released": True,
        "original_paper_training_roster_recovered": False,
        "m2fmoe_code_commit": M2FMOE_COMMIT, "mcann_code_commit": MCANN_COMMIT,
        "dataset_url": DATASET_URL, "dataset_zip_sha256": DATASET_SHA256,
        "intake": intake, "sampling": sampling,
        "runtime": {"python": sys.version.split()[0], "numpy": np.__version__,
                    "pandas": pd.__version__},
        "discrepancies": [
            "Main text January 1991 conflicts with Appendix B and released July boundary.",
            "The release omits mcann_configs; settings are mapped from MCANN configs.",
            "Paper Stevens Creek oversampling is 20%; predecessor configuration is 40%.",
            "Released GMM initialization has no fixed seed; this reconstruction declares one.",
            "Released validation has overlapping histories and uses a pool-fitted scaler.",
            "Released training draw bounds omit most of the last declared pool year.",
        ],
    }
    prepared = PreparedHydrology(values, timestamps, train, valid, released_test_origins(begin, end),
                                 kinds, mean, std, metadata)
    prepared.metadata["origin_audit"] = _origin_audit(prepared)
    return prepared


def window_disjoint_sensitivity(prepared: PreparedHydrology) -> PreparedHydrology:
    """Separate sensitivity: purge full-window overlap and validation from scaling.

    Random validation is still not chronological. GMM thresholds and candidate
    origins remain those of the reconstructed profile, so this is explicitly a
    window/scaler sensitivity, not a complete leakage-free selection protocol.
    """
    pool_length = int(prepared.metadata["train_pool_rows"])
    blocked = _blocked_origins(len(prepared.values), prepared.valid_origins,
                               INPUT_LEN + HORIZON - 1)
    keep = ~blocked[prepared.train_origins]
    fit = np.ones(pool_length, dtype=bool)
    for origin in prepared.valid_origins:
        fit[max(0, origin - INPUT_LEN):min(pool_length, origin + HORIZON)] = False
    mean, std = float(prepared.values[:pool_length][fit].mean()), float(
        prepared.values[:pool_length][fit].std())
    metadata = json.loads(json.dumps(prepared.metadata))
    metadata.update({
        "profile": "window_disjoint_sensitivity", "source_profile": prepared.metadata["profile"],
        "sensitivity_purged_training_windows": int((~keep).sum()),
        "scaler_fit": "pretest_pool_excluding_all_validation_input_and_target_timestamps",
        "scaler_count": int(fit.sum()), "scaler_mean": mean, "scaler_std": std,
        "sensitivity_remaining_limitation":
            "GMM thresholds and candidate training roster inherited from source reconstruction; "
            "validation remains random in time. This is not a chronological generalization test.",
    })
    output = replace(prepared, train_origins=prepared.train_origins[keep],
                     train_is_oversampled=prepared.train_is_oversampled[keep],
                     scaler_mean=mean, scaler_std=std, metadata=metadata)
    output.metadata["origin_audit"] = _origin_audit(output)
    return output


def save_prepared(prepared: PreparedHydrology, path: str | Path) -> dict:
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Prepared array paths must end in .npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Prepared data already exist: {path}")
    np.savez_compressed(
        path, values=prepared.values, timestamps=prepared.timestamps,
        train_origins=prepared.train_origins, valid_origins=prepared.valid_origins,
        test_origins=prepared.test_origins, train_is_oversampled=prepared.train_is_oversampled,
        scaler_mean=np.float64(prepared.scaler_mean), scaler_std=np.float64(prepared.scaler_std),
        metadata_json=np.array(json.dumps(prepared.metadata, sort_keys=True)),
    )
    return {"path": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size}


def load_prepared(path: str | Path, *, expected_sha256: str | None = None) -> PreparedHydrology:
    if expected_sha256 is not None and sha256_file(path) != expected_sha256:
        raise ValueError("Prepared artifact hash mismatch")
    with np.load(path, allow_pickle=False) as arrays:
        prepared = PreparedHydrology(
            values=arrays["values"], timestamps=arrays["timestamps"],
            train_origins=arrays["train_origins"], valid_origins=arrays["valid_origins"],
            test_origins=arrays["test_origins"], train_is_oversampled=arrays["train_is_oversampled"],
            scaler_mean=float(arrays["scaler_mean"]), scaler_std=float(arrays["scaler_std"]),
            metadata=json.loads(str(arrays["metadata_json"])),
        )
    if prepared.metadata.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("Unsupported prepared hydrology protocol")
    if (prepared.values.ndim != 1 or prepared.timestamps.shape != prepared.values.shape
            or not np.isfinite(prepared.values).all()
            or not np.isfinite([prepared.scaler_mean, prepared.scaler_std]).all()
            or prepared.scaler_std <= 0):
        raise ValueError("Invalid prepared timeline or scaler")
    if not np.all(np.diff(prepared.timestamps) == np.timedelta64(1, "h")):
        raise ValueError("Prepared timeline is not strictly hourly")
    if prepared.train_is_oversampled.shape != prepared.train_origins.shape:
        raise ValueError("Training origin/type arrays are inconsistent")
    for split in ("train", "valid", "test"):
        origins = prepared.origins(split)
        if (origins.ndim != 1 or not len(origins)
                or not np.issubdtype(origins.dtype, np.integer)
                or np.any(origins < INPUT_LEN) or np.any(origins + HORIZON > len(prepared.values))):
            raise ValueError(f"Invalid prepared {split} origins")
    return prepared


def rolling_metrics(prediction: np.ndarray, target: np.ndarray, hours: int) -> dict:
    """Original-unit first-8 / first-72 RMSE and MAPE with denominator y + 1."""
    prediction, target = np.asarray(prediction), np.asarray(target)
    if prediction.shape != target.shape or prediction.ndim not in (2, 3):
        raise ValueError("Prediction and target must have equal (B,T[,C]) shape")
    if hours not in (8, 72) or prediction.shape[1] < hours:
        raise ValueError("Released evaluation uses the first 8 or 72 prediction hours")
    prediction, target = prediction[:, :hours], target[:, :hours]
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError("Nonfinite values are not accepted in hydrology metrics")
    if np.any(target < 0):
        raise ValueError("Released reservoir MAPE adapter expects nonnegative targets")
    error = prediction - target
    return {"rmse": float(np.sqrt(np.mean(error ** 2))),
            "mape": float(np.mean(np.abs(error / (target + 1)))),
            "mape_percent": float(np.mean(np.abs(error / (target + 1))) * 100),
            "hours": hours, "origins": len(target)}
