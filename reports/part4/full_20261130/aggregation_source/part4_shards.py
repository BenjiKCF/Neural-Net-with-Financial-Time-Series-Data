"""Derive one auditable report from independently registered Part 4 shards.

Legacy registrations included acquisition metadata in their identity. Identical
market-data bytes can therefore have different original protocol hashes. This
module never changes those protocols or fit receipts: it verifies each shard
under its own identity and records a new aggregation identity before evaluation.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock

from financial_ts.hpo import _code_identity, _digest, _now, _paired_interval, _save_json
from financial_ts.part4 import (
    _label_frame,
    _read_saved_predictions,
    _score_frame,
    _verify_metrics,
    _versions,
    _write_predictions,
    paired_optimizer_audit,
    validate_part4_config,
)
from financial_ts.part4_data import HORIZONS, make_part4_folds, prepare_part4_dataset
from financial_ts.part4_provenance import immutable_source_identity, protocol_identity_fields
from financial_ts.part4_training import Part4TrainedCandidate
from financial_ts.workflow import _provider_fingerprint, _read_calendar

KIND = "financial_ts.part4_shards.v1"
ARMS = (
    "mixer_muon",
    "mixer_adamw_matched",
    "transformer",
    "mixer_moe",
    "looped_mixer",
    "mixer_rank_01",
    "mixer_rank_03",
    "mixer_multihorizon",
    "combined",
)
ORCHESTRATION_FILES = {"part4.py", "cli.py"}
ADDED_AGGREGATION_FILES = {"part4_shards.py", "part4_provenance.py"}
FIT_METADATA_KEYS = (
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


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _inventory(root, *, omit_manifest=False):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected a real artifact directory: {root}")
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Artifact symlinks are not allowed: {path}")
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if omit_manifest and relative == "manifest.json":
            continue
        result[relative] = {"bytes": path.stat().st_size, "sha256": _sha(path)}
    return result


def _source_hashes(root):
    inventory = _inventory(root)
    if not inventory or any(not name.endswith(".py") for name in inventory):
        raise ValueError("A source snapshot must contain only registered Python source files")
    return {name: entry["sha256"] for name, entry in inventory.items()}


def _original_identity(protocol):
    identity = protocol_identity_fields(protocol)
    if _digest(identity) != protocol.get("identity_sha256"):
        raise ValueError("Original shard protocol identity checksum mismatch")
    canonical = copy.deepcopy(identity)
    canonical["source"] = immutable_source_identity(protocol["source"])
    return canonical


def _validate_common(common):
    config = validate_part4_config(common["config"])
    if set(common["arms"]) != set(ARMS):
        raise ValueError("Aggregation requires all nine predeclared Part 4 arms")
    if len(common["folds"]) != config["validation_folds"]:
        raise ValueError("The declared validation fold count is incomplete")
    if len({fold["id"] for fold in common["folds"]}) != len(common["folds"]):
        raise ValueError("Fold identities must be distinct")
    if [fold["id"] for fold in common["folds"]] != [
        f"fold-{i}" for i in range(len(common["folds"]))
    ]:
        raise ValueError("Unexpected fold identifiers")
    for name, arm in common["arms"].items():
        expected = list(HORIZONS) if name in {"mixer_multihorizon", "combined"} else [1]
        if arm["horizons"] != expected:
            raise ValueError(f"Unexpected declared horizons: {name}")
    if common.get("live_promotion_allowed") is not False:
        raise ValueError("Aggregation does not authorize model promotion")
    if common["source"].get("release_tag") != "2026-11-26":
        raise ValueError("Aggregation requires the frozen 26 November release")
    return config


def _read_originals(roots):
    if set(roots) != set(ARMS):
        raise ValueError("All nine original artifact directories are required")
    protocols, references, common = {}, {}, None
    for name in ARMS:
        root = Path(roots[name])
        inventory = _inventory(root)
        if "protocol.json" not in inventory:
            raise ValueError(f"Original protocol missing: {name}")
        protocol = _read(root / "protocol.json")
        canonical = _original_identity(protocol)
        _validate_common(canonical)
        if common is None:
            common = canonical
        elif canonical != common:
            raise ValueError(f"Substantive original study identities differ: {name}")
        protocols[name] = protocol
        references[name] = {
            "path": f"originals/{name}",
            "identity_sha256": protocol["identity_sha256"],
            "protocol_file_sha256": inventory["protocol.json"]["sha256"],
            "artifact_files": inventory,
        }
    return protocols, references, common


def _verify_training_code(training_code, aggregation_code):
    removed = set(training_code) - set(aggregation_code)
    added = set(aggregation_code) - set(training_code)
    changed = {
        name
        for name in training_code.keys() & aggregation_code.keys()
        if training_code[name] != aggregation_code[name]
    }
    if removed or added - ADDED_AGGREGATION_FILES or changed - ORCHESTRATION_FILES:
        raise ValueError(
            "Training/inference source drift: "
            f"removed={sorted(removed)}, added={sorted(added - ADDED_AGGREGATION_FILES)}, "
            f"changed={sorted(changed - ORCHESTRATION_FILES)}"
        )


def _compare_metrics(expected, actual, context):
    _verify_metrics(expected, actual, context)
    if set(expected) != set(actual):
        raise ValueError(f"Recomputed metric schema differs: {context}")
    groups = [
        (
            "primary",
            {k: v for k, v in expected.items() if k != "per_horizon"},
            {k: v for k, v in actual.items() if k != "per_horizon"},
        )
    ]
    groups += [
        (horizon, expected["per_horizon"][horizon], actual["per_horizon"][horizon])
        for horizon in expected["per_horizon"]
    ]
    for group, left_group, right_group in groups:
        if set(left_group) != set(right_group):
            raise ValueError(f"Recomputed metric schema differs: {context}/{group}")
        for metric, left in left_group.items():
            right = right_group[metric]
            if left is None or right is None:
                equal = left is right
            elif isinstance(left, int) and isinstance(right, int):
                equal = left == right
            else:
                equal = bool(np.isclose(left, right, atol=1e-9, rtol=1e-7))
            if not equal:
                raise ValueError(f"Recomputed {group}/{metric} disagrees: {context}")


def _fit(root, protocol, name, fold, seed, *, validate_weights=True):
    folder = root / "fits" / name / fold["id"] / f"seed-{seed}"
    record = _read(folder / "fit.json")
    arm = protocol["arms"][name]
    expected = {
        "protocol_sha256": protocol["identity_sha256"],
        "arm": name,
        "fold": fold["id"],
        "seed": seed,
        "config": arm["config"],
        "horizons": arm["horizons"],
    }
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Fit does not belong to its ORIGINAL protocol: {folder}")
    metadata = _read(folder / "checkpoint" / "metadata.json")
    if (
        metadata.get("format") != "financial_ts.part4_training.npz"
        or metadata.get("schema_version") != 1
        or any(metadata.get(key) != record.get(key) for key in FIT_METADATA_KEYS)
    ):
        raise ValueError(f"Original checkpoint metadata/fit identity mismatch: {folder}")
    weight_sha = _sha(folder / "checkpoint" / "weights.npz")
    if (
        weight_sha != record["checkpoint_weights_sha256"]
        or weight_sha != metadata["weights_sha256"]
    ):
        raise ValueError(f"Original checkpoint weight checksum mismatch: {folder}")
    epochs = protocol["config"]["epochs"]
    history = record["history"]
    if [row["epoch"] for row in history] != list(range(1, epochs + 1)) or history[-1][
        "optimizer_steps"
    ] != record["optimizer_steps"]:
        raise ValueError(f"Fit did not complete the declared epoch budget: {folder}")
    scores = np.asarray([row["rank_ic"] for row in history], dtype=float)
    if not np.isfinite(scores).all() or record["best_epoch"] != int(scores.argmax()) + 1:
        raise ValueError(f"Checkpoint was not selected by declared validation Rank IC: {folder}")
    mean, scale = np.asarray(record["target_mean"]), np.asarray(record["target_std"])
    if (
        mean.shape != (len(arm["horizons"]),)
        or scale.shape != mean.shape
        or not np.isfinite(mean).all()
        or not np.isfinite(scale).all()
        or (scale <= 0).any()
    ):
        raise ValueError(f"Invalid original per-head normalization: {folder}")
    if validate_weights:
        model = Part4TrainedCandidate.load(folder / "checkpoint", device="cpu", threads=1)
        if (
            sum(parameter.numel() for parameter in model.model.parameters())
            != record["parameter_count"]
        ):
            raise ValueError(f"Original checkpoint parameter count mismatch: {folder}")
    prediction, labels = _read_saved_predictions(folder / "validation_predictions.csv.gz")
    expected_columns = [f"return_{h}d" for h in arm["horizons"]]
    if list(prediction.columns) != expected_columns or list(labels.columns) != [
        f"return_{h}d" for h in HORIZONS
    ]:
        raise ValueError(f"Original prediction label schema mismatch: {folder}")
    dates = prediction.index.get_level_values("datetime")
    first, last = map(pd.Timestamp, fold["segments"]["valid"])
    if (
        dates.min() != first
        or dates.max() != last
        or len(dates.unique()) != protocol["config"]["valid_sessions"]
    ):
        raise ValueError(f"Original validation predictions differ from registered dates: {folder}")
    metrics, _ = _score_frame(prediction, labels)
    _compare_metrics(record["validation"], metrics, str(folder))
    chosen = history[record["best_epoch"] - 1]
    for metric in ("rank_ic", "ic", "rmse", "mae"):
        if not np.isclose(metrics[metric], chosen[metric], atol=1e-9, rtol=1e-7) or not np.isclose(
            metrics[metric], metadata["best_valid_metrics"][metric], atol=1e-9, rtol=1e-7
        ):
            raise ValueError(
                f"Saved predictions disagree with the validation-selected epoch: {folder}"
            )
    return record, metrics, labels


def _collect(roots, protocols, common, *, validate_weights=True):
    rows, records, panels, hashes = [], {}, {}, {}
    for name in ARMS:
        root, protocol = Path(roots[name]), protocols[name]
        expected_files = {
            f"fits/{name}/{fold['id']}/seed-{seed}/fit.json"
            for fold in common["folds"]
            for seed in common["config"]["seeds"]
        }
        actual_files = {
            path.relative_to(root).as_posix() for path in (root / "fits").rglob("fit.json")
        }
        if actual_files != expected_files:
            raise ValueError(f"Shard must have exactly its declared complete original fits: {name}")
        for fold in common["folds"]:
            for seed in common["config"]["seeds"]:
                record, metrics, labels = _fit(
                    root, protocol, name, fold, seed, validate_weights=validate_weights
                )
                if fold["id"] not in panels:
                    panels[fold["id"]] = labels
                else:
                    try:
                        pd.testing.assert_frame_equal(panels[fold["id"]], labels, check_exact=True)
                    except AssertionError as error:
                        raise ValueError(
                            "Validation label panel/endpoints differ across shards"
                        ) from error
                records[name, fold["id"], seed] = record
                relative = f"originals/{name}/fits/{name}/{fold['id']}/seed-{seed}/fit.json"
                hashes[relative] = _sha(root / relative.split(f"originals/{name}/", 1)[1])
                rows.append(
                    {
                        "arm": name,
                        "fold": fold["id"],
                        "seed": seed,
                        "rank_ic": metrics["rank_ic"],
                        "rmse": metrics["rmse"],
                        "parameters": record["parameter_count"],
                        "optimizer_steps": record["optimizer_steps"],
                        "fit_seconds": record["fit_seconds"],
                    }
                )
    if len(rows) != len(ARMS) * len(common["folds"]) * len(common["config"]["seeds"]):
        raise ValueError("The declared original fit matrix is not complete")
    return pd.DataFrame(rows), records, hashes


def _selection(protocol, frame, records, fit_hashes):
    ranking = []
    for name, group in frame.groupby("arm"):
        if not np.isfinite(group.rank_ic).all() or group.parameters.nunique() != 1:
            raise ValueError("Invalid or inconsistent validation fit scores")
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
    return {
        "protocol_sha256": protocol["identity_sha256"],
        "selected": ranking[0]["arm"],
        "ranking": ranking,
        "test_used_for_selection": False,
        "evaluated_arms": list(ARMS),
        "ensemble_seeds": protocol["config"]["seeds"],
        "optimizer_pair_audit": paired_optimizer_audit(protocol, records),
        "original_fit_record_sha256": fit_hashes,
        "original_protocol_sha256": {
            name: item["identity_sha256"] for name, item in protocol["original_protocols"].items()
        },
    }


def _lock(output, protocol, frame, records, fit_hashes):
    expected = _selection(protocol, frame, records, fit_hashes)
    path = output / "selection_lock.json"
    if path.exists():
        lock = _read(path)
        if set(lock) != set(expected) | {"locked_at_utc"} or any(
            lock.get(k) != v for k, v in expected.items()
        ):
            raise ValueError(
                "Global selection lock differs from complete original validation evidence"
            )
    else:
        if (output / "evaluation").exists() or (output / "result.json").exists():
            raise ValueError("Evaluation artifacts exist without a prior global selection lock")
        lock = {**expected, "locked_at_utc": _now()}
        _save_json(path, lock)
    stamp = pd.Timestamp(lock["locked_at_utc"])
    if stamp.tz is None or stamp > pd.Timestamp.now(tz="UTC"):
        raise ValueError("Global selection lock needs a valid existing UTC timestamp")
    return lock


def _compare_source_runtime(common, aggregation_code):
    _verify_training_code(common["code"], aggregation_code)
    if _versions() != common["packages"]:
        raise ValueError("Aggregation package versions differ from original training/inference")


def _verify_provider(provider, common):
    metadata = _read(provider / "metadata.json")
    if immutable_source_identity(metadata) != common["source"]:
        raise ValueError("Local provider immutable source identity differs from original shards")
    fingerprint = _provider_fingerprint(provider)
    if fingerprint != common["provider"]:
        raise ValueError("Actual consumed provider bytes differ from the original shards")
    calendar = _read_calendar(provider)
    folds = make_part4_folds(calendar, common["config"])
    if json.loads(json.dumps(folds)) != common["folds"]:
        raise ValueError("Actual observed calendar does not reproduce original fold chronology")
    return {
        "verified_at_utc": _now(),
        "expected": common["provider"],
        "observed": fingerprint,
        "canonical_source": common["source"],
        "raw_acquisition": metadata,
        "observed_calendar_sha256": _sha(provider / "calendars" / "day.txt"),
    }


def _derived_identity(common, references, aggregation_code, receipt_sha):
    return {
        "schema_version": 1,
        "kind": KIND,
        **{
            key: common[key]
            for key in (
                "config",
                "arms",
                "folds",
                "provider",
                "source",
                "packages",
                "comparisons",
                "selection",
                "ensemble",
                "test_policy",
            )
        },
        "common_training_identity": common,
        "common_training_identity_sha256": _digest(common),
        "training_code": common["code"],
        "aggregation_code": aggregation_code,
        "original_protocols": references,
        "provider_verification_sha256": receipt_sha,
        "aggregation_policy": "Original protocols and fit receipts remain byte-identical. "
        "Each fit retains its own original protocol SHA. Only acquisition metadata is "
        "canonicalized for cross-shard data identity; original provenance is retained.",
        "live_promotion_allowed": False,
    }


def _evaluate(provider, output, protocol, lock):
    cfg, fold = protocol["config"], protocol["folds"][-1]
    # This function is reached only after a persisted global validation lock.
    if _read(output / "selection_lock.json") != lock:
        raise ValueError("A persisted unchanged global lock is required before test preparation")
    started = _now()
    dataset, task = prepare_part4_dataset(
        provider, fold, cfg | {"output_dir": str(output)}, evaluation=True
    )
    _save_json(output / "tasks" / "evaluation.json", task)
    labels = _label_frame(dataset, "test")
    target = output / "evaluation"
    target.mkdir(exist_ok=True)
    summaries, daily_scores = {}, {}
    for name in lock["evaluated_arms"]:
        members = []
        for seed in cfg["seeds"]:
            checkpoint = (
                output
                / "originals"
                / name
                / "fits"
                / name
                / fold["id"]
                / f"seed-{seed}"
                / "checkpoint"
            )
            model = Part4TrainedCandidate.load(
                checkpoint, device=cfg["device"], threads=cfg["num_threads"]
            )
            predicted = model.predict(dataset, "test")
            if members and (
                not predicted.index.equals(members[0].index)
                or not predicted.columns.equals(members[0].columns)
            ):
                raise ValueError("Original seed ensemble endpoints/horizons differ")
            members.append(predicted)
        prediction = sum(members) / len(members)
        metrics, daily = _write_predictions(target, name, prediction, labels)
        summaries[name] = metrics
        daily_scores[name] = daily[daily.horizon == "return_1d"].set_index("datetime").rank_ic
    comparisons = {
        name: {
            "left": left,
            "right": right,
            **_paired_interval(daily_scores[left], daily_scores[right], block=11),
        }
        for name, (left, right) in protocol["comparisons"].items()
    }
    result = {
        "status": "completed",
        "kind": KIND,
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
        "selection_lock_sha256": _sha(output / "selection_lock.json"),
        "total_fits": len(ARMS) * len(protocol["folds"]) * len(cfg["seeds"]),
        "original_protocol_sha256": lock["original_protocol_sha256"],
        "interpretation": "Complete original fits aggregated without rewriting original identities. "
        "Validation selected the model before historical test preparation. Exploratory reused "
        "historical data; paired intervals are not multiplicity-adjusted; no profitability "
        "or prospective improvement claim.",
        "live_promotion_allowed": False,
    }
    _save_json(output / "result.json", result)
    return result


def aggregate_part4_shards(provider, shards_dir, output, *, source_snapshot=None):
    """Verify all original fits, lock global selection, then evaluate their ensembles.

    Input directories are ``part4-fit-<arm>/`` below ``shards_dir``. Repeating an
    invocation with unchanged inputs resumes aggregation/evaluation only; no
    training, original receipt rewriting or new model selection is performed.
    """
    provider, shards_dir, output = [
        Path(p).expanduser().resolve() for p in (provider, shards_dir, output)
    ]
    for other in (provider, shards_dir):
        if output == other or output in other.parents or other in output.parents:
            raise ValueError(
                "Aggregation output must be separate from provider and input artifacts"
            )
    roots = {name: shards_dir / f"part4-fit-{name}" for name in ARMS}
    observed_dirs = {p.name for p in shards_dir.glob("part4-fit-*") if p.is_dir()}
    if observed_dirs != {f"part4-fit-{name}" for name in ARMS}:
        raise ValueError("Expected exactly nine named original shard artifact directories")
    protocols, references, common = _read_originals(roots)
    aggregation_code = _code_identity()
    _compare_source_runtime(common, aggregation_code)
    if source_snapshot is None:
        source_snapshot = (
            Path(__file__).resolve().parents[2] / "reports/part4/execution_20261130/source"
        )
    source_snapshot = Path(source_snapshot).expanduser().resolve()
    if _source_hashes(source_snapshot) != common["code"]:
        raise ValueError("Original training source snapshot does not match original registrations")
    frame, records, fit_hashes = _collect(roots, protocols, common)
    receipt = _verify_provider(provider, common)
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output.parent / f".{output.name}.aggregation.lock"), timeout=0):
        if output.exists():
            protocol = _read(output / "protocol.json")
            if protocol.get("kind") != KIND:
                raise ValueError("Existing output is not a Part 4 shard aggregation")
            saved_receipt = _read(output / "provider_verification.json")
            identity = _derived_identity(
                common, references, aggregation_code, _sha(output / "provider_verification.json")
            )
            if (
                protocol_identity_fields(protocol) != identity
                or _digest(identity) != protocol["identity_sha256"]
            ):
                raise ValueError(
                    "Aggregation inputs/code/source changed; use a new output directory"
                )
            if (
                saved_receipt["observed"] != receipt["observed"]
                or saved_receipt["canonical_source"] != receipt["canonical_source"]
            ):
                raise ValueError("Provider identity changed since aggregation registration")
            if (output / "result.json").exists():
                verify_part4_shards(output)
                return _read(output / "result.json")
        else:
            output.mkdir()
            for name in ARMS:
                shutil.copytree(roots[name], output / "originals" / name)
            shutil.copytree(source_snapshot, output / "training_source")
            source_root = Path(__file__).resolve().parent
            for name in aggregation_code:
                destination = output / "aggregation_source" / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_root / name, destination)
            if _source_hashes(output / "aggregation_source") != aggregation_code:
                raise ValueError("Source changed while retaining the aggregation snapshot")
            _save_json(output / "provider_verification.json", receipt)
            identity = _derived_identity(
                common, references, aggregation_code, _sha(output / "provider_verification.json")
            )
            protocol = {
                **identity,
                "identity_sha256": _digest(identity),
                "registered_at_utc": _now(),
            }
            _save_json(output / "protocol.json", protocol)
        # Confirm copies remain byte-identical to their original input artifacts.
        for name in ARMS:
            if _inventory(output / "originals" / name) != references[name]["artifact_files"]:
                raise ValueError("Original artifact changed during or after copying")
        frame.to_csv(output / "validation_fits.csv", index=False, float_format="%.12g")
        lock = _lock(output, protocol, frame, records, fit_hashes)
        result = _evaluate(provider, output, protocol, lock)
        # MLflow creates no experiment during inference, but its directory is
        # not part of the portable evidence contract if a future version does.
        if (output / "mlruns").exists():
            raise ValueError("Unexpected MLflow files in portable aggregation output")
        _save_json(
            output / "manifest.json",
            {
                "schema_version": 1,
                "kind": KIND,
                "protocol_sha256": protocol["identity_sha256"],
                "files": _inventory(output, omit_manifest=True),
            },
        )
        verify_part4_shards(output)
        return result


def verify_part4_shards(output):
    """Verify portable source/protocol custody, original fits and recomputed metrics.

    Raw provider bytes are external. The retained provider verification receipt
    records the actual comparison performed before evaluation; its fingerprint
    must match every original protocol and the aggregate identity.
    """
    output = Path(output).expanduser().resolve()
    manifest = _read(output / "manifest.json")
    if manifest.get("kind") != KIND or _inventory(output, omit_manifest=True) != manifest["files"]:
        raise ValueError("Aggregated evidence file inventory/checksum mismatch")
    protocol = _read(output / "protocol.json")
    if (
        protocol.get("kind") != KIND
        or _digest(protocol_identity_fields(protocol)) != protocol["identity_sha256"]
    ):
        raise ValueError("Aggregated protocol identity mismatch")
    if manifest["protocol_sha256"] != protocol["identity_sha256"]:
        raise ValueError("Manifest references a different aggregate protocol")
    roots = {name: output / "originals" / name for name in ARMS}
    protocols, references, common = _read_originals(roots)
    if (
        references != protocol["original_protocols"]
        or common != protocol["common_training_identity"]
    ):
        raise ValueError("Original shard provenance differs from the derived protocol")
    training_code, aggregation_code = (
        _source_hashes(output / "training_source"),
        _source_hashes(output / "aggregation_source"),
    )
    if training_code != common["code"] or aggregation_code != protocol["aggregation_code"]:
        raise ValueError("Retained original/aggregation code identity mismatch")
    _verify_training_code(training_code, aggregation_code)
    receipt_path = output / "provider_verification.json"
    receipt = _read(receipt_path)
    identity = _derived_identity(common, references, aggregation_code, _sha(receipt_path))
    if identity != protocol_identity_fields(protocol):
        raise ValueError("Derived protocol does not follow the retained original evidence")
    if (
        receipt["expected"] != common["provider"]
        or receipt["observed"] != common["provider"]
        or receipt["canonical_source"] != common["source"]
        or immutable_source_identity(receipt["raw_acquisition"]) != common["source"]
    ):
        raise ValueError("Retained actual-provider verification does not match original data")
    frame, records, fit_hashes = _collect(roots, protocols, common)
    if not (output / "selection_lock.json").exists():
        raise ValueError("Missing global pre-evaluation selection lock")
    lock = _lock(output, protocol, frame, records, fit_hashes)
    result = _read(output / "result.json")
    if (
        result["status"] != "completed"
        or result["kind"] != KIND
        or result["protocol_sha256"] != protocol["identity_sha256"]
        or result["selection_lock_sha256"] != _sha(output / "selection_lock.json")
        or result["selected"] != lock["selected"]
        or result["validation_ranking"] != lock["ranking"]
        or result["best_config"] != protocol["arms"][lock["selected"]]
        or result["optimizer_pair_audit"] != lock["optimizer_pair_audit"]
        or result["original_protocol_sha256"] != lock["original_protocol_sha256"]
        or result["test_period"] != protocol["folds"][-1]["segments"]["test"]
        or result["total_fits"] != len(frame)
        or result["live_promotion_allowed"] is not False
    ):
        raise ValueError("Aggregated result and global validation selection disagree")
    locked, started, completed = [
        pd.Timestamp(value)
        for value in (
            lock["locked_at_utc"],
            result["evaluation_started_at_utc"],
            result["completed_at_utc"],
        )
    ]
    if (
        any(value.tz is None for value in (locked, started, completed))
        or not locked <= started <= completed
    ):
        raise ValueError("Global selection was not locked before evaluation")
    daily_scores, common_panel = {}, None
    for name in ARMS:
        scores, labels = _read_saved_predictions(
            output / "evaluation" / f"{name}_predictions.csv.gz"
        )
        dates = scores.index.get_level_values("datetime")
        first, last = map(pd.Timestamp, protocol["folds"][-1]["segments"]["test"])
        if (
            dates.min() != first
            or dates.max() != last
            or len(dates.unique()) != protocol["config"]["test_sessions"]
        ):
            raise ValueError("Evaluation predictions differ from the registered test interval")
        if common_panel is None:
            common_panel = labels
        else:
            try:
                pd.testing.assert_frame_equal(common_panel, labels, check_exact=True)
            except AssertionError as error:
                raise ValueError("Evaluation endpoints/labels differ between arms") from error
        expected_columns = [f"return_{h}d" for h in protocol["arms"][name]["horizons"]]
        if list(scores.columns) != expected_columns:
            raise ValueError("Evaluation output heads differ from original arm")
        metrics, daily = _score_frame(scores, labels)
        _compare_metrics(result["test"][name], metrics, name)
        daily_scores[name] = daily[daily.horizon == "return_1d"].set_index("datetime").rank_ic
    for name, (left, right) in protocol["comparisons"].items():
        expected = {
            "left": left,
            "right": right,
            **_paired_interval(daily_scores[left], daily_scores[right], block=11),
        }
        if expected != result["paired_test_rank_ic_intervals"][name]:
            raise ValueError(f"Recomputed paired historical interval differs: {name}")
    return {
        "status": "verified",
        "kind": KIND,
        "files": len(manifest["files"]),
        "fits": len(frame),
        "original_protocols": len(protocols),
        "selected": lock["selected"],
        "protocol_sha256": protocol["identity_sha256"],
    }
