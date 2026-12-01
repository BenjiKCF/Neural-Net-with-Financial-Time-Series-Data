#!/usr/bin/env python3
"""Publish or verify a completed HPO study's curated numerical evidence.

No provider, SQLite database, cache, executable pickle or local environment is
copied. Existing destinations are never overwritten. Publication first checks
selection identities, all final-fold checkpoints and saved prediction metrics.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from financial_ts.hpo import _digest, _paired_interval, _score
from financial_ts.hpo_training import TrainedCandidate, resolve_config

IDENTITY_FIELDS = (
    "schema_version",
    "config",
    "folds",
    "provider",
    "source",
    "code",
    "packages",
    "label",
    "selection",
    "pruning",
    "holdout",
    "sampling",
    "precision",
    "incumbent",
)
CORE_FILES = (
    "protocol.json",
    "shortlist.json",
    "trials.json",
    "trials.csv",
    "confirmation.csv",
    "selection_lock.json",
    "result.json",
)
CORE_PACKAGES = ("torch", "optuna", "pyqlib", "numpy", "pandas", "scipy")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _distribution_name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def publication_environment(protocol):
    """Capture package versions only, with no local installation paths or URLs."""
    distributions = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        if not name:
            raise ValueError("Installed distribution has no package name")
        name = _distribution_name(name)
        version = distribution.version
        if name in distributions and distributions[name] != version:
            raise ValueError(f"Conflicting installed versions for {name}")
        distributions[name] = version
    expected = protocol["packages"]
    if set(expected) != set(CORE_PACKAGES):
        raise ValueError("Protocol must record all six core training-package versions")
    for name, version in expected.items():
        if distributions.get(_distribution_name(name)) != version:
            raise ValueError(f"Publication environment differs from training core package {name}")
    return {
        "schema_version": 1,
        "scope": "publication environment",
        "recorded_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "distributions": dict(sorted(distributions.items())),
        "core_training_versions": expected,
        "core_versions_match_training": True,
        "interpretation": "Full installed package name/version mapping at publication. "
        "The six core versions match the registered training protocol. Other distributions "
        "and Python are recorded here at publication time, not independently attested as "
        "a complete training-environment lockfile. Package names are normalized.",
    }


def verify_environment(environment, protocol):
    if (
        environment.get("schema_version") != 1
        or environment.get("scope") != "publication environment"
    ):
        raise ValueError("Unsupported publication environment receipt")
    if set(protocol["packages"]) != set(CORE_PACKAGES):
        raise ValueError("Protocol must record all six core training-package versions")
    if environment.get("core_versions_match_training") is not True:
        raise ValueError("Publication environment does not claim verified core versions")
    if environment.get("core_training_versions") != protocol["packages"]:
        raise ValueError("Publication environment core-version receipt differs from protocol")
    for name, version in protocol["packages"].items():
        if environment["distributions"].get(_distribution_name(name)) != version:
            raise ValueError(f"Recorded publication distribution differs from training: {name}")


def _relative(value):
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Invalid relative evidence path: {value}")
    return path


def _assert_close(observed, expected, name):
    """Saved CSVs use 12 significant digits; allow their numerical roundoff."""
    if isinstance(expected, dict):
        if not isinstance(observed, dict) or set(observed) != set(expected):
            raise ValueError(f"Metric keys differ: {name}")
        for key in expected:
            _assert_close(observed[key], expected[key], f"{name}.{key}")
    elif isinstance(expected, list):
        if not isinstance(observed, list) or len(observed) != len(expected):
            raise ValueError(f"Receipt sequence differs: {name}")
        for index, (actual, wanted) in enumerate(zip(observed, expected, strict=True)):
            _assert_close(actual, wanted, f"{name}[{index}]")
    elif expected is None:
        if observed is not None and not (isinstance(observed, float) and math.isnan(observed)):
            raise ValueError(f"Expected undefined metric: {name}")
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if observed is None or not np.isclose(observed, expected, rtol=2e-7, atol=2e-9):
            raise ValueError(f"Metric mismatch {name}: {observed!r} != {expected!r}")
    elif observed != expected:
        raise ValueError(f"Receipt mismatch {name}: {observed!r} != {expected!r}")


def _read_prediction_file(path):
    if not path.exists():
        path = path.with_suffix(".csv.gz")
    frame = pd.read_csv(path, parse_dates=["datetime"], dtype={"instrument": str})
    if set(frame.columns) != {"datetime", "instrument", "score", "label"}:
        raise ValueError(f"Unexpected prediction columns: {path}")
    frame = frame.set_index(["datetime", "instrument"])
    if not frame.index.is_unique:
        raise ValueError(f"Duplicate prediction endpoints: {path}")
    return frame


def _prediction_frame(root, name):
    return _read_prediction_file(root / f"test-{name}.csv")


def audit_study(root):
    """Validate receipts and independently rescore retained test predictions."""
    root = Path(root)
    protocol, lock, result = (
        _read(root / name) for name in ("protocol.json", "selection_lock.json", "result.json")
    )
    identity = {key: protocol[key] for key in IDENTITY_FIELDS}
    if _digest(identity) != protocol["identity_sha256"]:
        raise ValueError("Protocol identity hash does not match its contents")
    if lock["protocol_sha256"] != protocol["identity_sha256"]:
        raise ValueError("Selection lock belongs to another protocol")
    if result.get("status") != "completed":
        raise ValueError("Only a completed study can be published")
    if result["selection_lock_sha256"] != _sha(root / "selection_lock.json"):
        raise ValueError("Result selection-lock hash mismatch")
    if lock.get("test_used_for_selection") is not False:
        raise ValueError("Selection receipt must explicitly exclude test selection")
    if result["selected"] != lock["selected"] or result["validation_ranking"] != lock["ranking"]:
        raise ValueError("Result does not match the locked validation selection")
    selected = lock["selected"]
    if resolve_config(result["best_config"]) != resolve_config(lock["candidates"][selected]):
        raise ValueError("Selected configuration differs from selection lock")
    if _read(root / "shortlist.json")["candidates"] != lock["candidates"]:
        raise ValueError("Shortlist and locked candidates differ")
    references = protocol["config"].get("reference_candidates", {})
    for name, recipe in references.items():
        if name not in lock["candidates"] or resolve_config(recipe) != resolve_config(
            lock["candidates"][name]
        ):
            raise ValueError("Registered reference recipe differs from confirmation lock")
    seeds = protocol["config"]["confirmation_seeds"]
    if lock["ensemble_seeds"] != seeds:
        raise ValueError("Ensemble seeds differ from the registered protocol")
    timestamps = {
        "registered": protocol["registered_at_utc"],
        "selection_locked": lock["locked_at_utc"],
        "evaluation_started": result["evaluation_started_at_utc"],
        "evaluation_completed": result["completed_at_utc"],
    }
    dates = [pd.Timestamp(value) for value in timestamps.values()]
    if any(date.tz is None for date in dates) or dates != sorted(dates):
        raise ValueError("Study timestamps do not establish the declared execution order")

    confirmation_rows = []
    expected_fits = set()
    for fold in protocol["folds"]:
        for name, candidate in lock["candidates"].items():
            _relative(name)
            for seed in seeds:
                folder = root / "confirmation" / name / fold["id"] / f"seed-{seed}"
                expected_fits.add(folder / "fit.json")
                fitted = _read(folder / "fit.json")
                if fitted["seed"] != seed or resolve_config(fitted["config"]) != resolve_config(
                    candidate
                ):
                    raise ValueError("Validation fit identity differs from the locked candidate")
                if len(fitted["history"]) != protocol["config"]["confirmation_epochs"]:
                    raise ValueError(
                        "Validation fit did not reach its declared confirmation budget"
                    )
                frame = _read_prediction_file(folder / "validation_predictions.csv")
                metrics, _, _ = _score(frame["score"], frame["label"])
                _assert_close(
                    metrics, fitted["validation"], f"validation.{name}.{fold['id']}.{seed}"
                )
                confirmation_rows.append(
                    {
                        "candidate": name,
                        "fold": fold["id"],
                        "seed": seed,
                        "rank_ic": fitted["validation"]["rank_ic"],
                        "rmse": fitted["validation"]["rmse"],
                        "parameter_count": fitted["parameter_count"],
                        "fit_seconds": fitted["fit_seconds"],
                    }
                )
    if set(root.glob("confirmation/*/*/seed-*/fit.json")) != expected_fits:
        raise ValueError("Confirmation fit roster differs from the locked folds/candidates/seeds")
    confirmation = pd.DataFrame(confirmation_rows)
    saved_confirmation = pd.read_csv(root / "confirmation.csv")
    _assert_close(saved_confirmation.to_dict("records"), confirmation_rows, "confirmation.csv")
    ranking = []
    for name, group in confirmation.groupby("candidate"):
        ranking.append(
            {
                "candidate": name,
                "mean_validation_rank_ic": float(group.rank_ic.mean()),
                "std_across_fold_seeds": float(group.rank_ic.std(ddof=0)),
                "mean_validation_rmse": float(group.rmse.mean()),
                "parameter_count": int(group.parameter_count.iloc[0]),
                "fits": len(group),
            }
        )
    ranking.sort(
        key=lambda row: (-row["mean_validation_rank_ic"], row["parameter_count"], row["candidate"])
    )
    _assert_close(ranking, lock["ranking"], "validation_ranking")
    if selected != ranking[0]["candidate"]:
        raise ValueError("Selected candidate is not the declared validation-ranking winner")

    final_fold = protocol["folds"][-1]["id"]
    checkpoint_rows = []
    expected_checkpoints = set()
    for name, candidate in lock["candidates"].items():
        _relative(name)
        recipe = resolve_config(candidate)
        for seed in seeds:
            folder = root / "confirmation" / name / final_fold / f"seed-{seed}"
            expected_checkpoints.add(folder / "checkpoint/metadata.json")
            fitted = _read(folder / "fit.json")
            checkpoint = TrainedCandidate.load(folder / "checkpoint", threads=1)
            if checkpoint.seed != seed or checkpoint.config != recipe:
                raise ValueError(f"Checkpoint identity mismatch: {name}, seed {seed}")
            if fitted["seed"] != seed or resolve_config(fitted["config"]) != recipe:
                raise ValueError(f"Fit receipt identity mismatch: {name}, seed {seed}")
            if len(checkpoint.history) != protocol["config"]["confirmation_epochs"]:
                raise ValueError("Confirmation checkpoint did not reach the declared budget")
            if checkpoint.best_epoch != fitted["best_epoch"]:
                raise ValueError("Checkpoint and fit receipt select different epochs")
            if checkpoint.history != fitted["history"]:
                raise ValueError("Checkpoint and fit learning curves differ")
            for key, value in checkpoint.best_valid_metrics.items():
                if key in fitted["validation"]:
                    _assert_close(fitted["validation"][key], value, f"{name}.{seed}.{key}")
            checkpoint_rows.append(
                {
                    "candidate": name,
                    "seed": seed,
                    "fold": final_fold,
                    "weights_sha256": _sha(folder / "checkpoint/weights.npz"),
                    "best_epoch": checkpoint.best_epoch,
                    "parameter_count": checkpoint.parameter_count,
                }
            )
    if set(root.glob("confirmation/*/*/seed-*/checkpoint/metadata.json")) != expected_checkpoints:
        raise ValueError("Checkpoint roster differs from the locked final-fold candidates/seeds")

    scores, daily_scores = {}, {}
    expected_tests = list(dict.fromkeys([selected, "incumbent", *references]))
    if set(result["test"]) != {*expected_tests, "zero_return"}:
        raise ValueError("Test candidate roster differs from the registered evaluation set")
    expected_index, expected_labels = None, None
    for name in expected_tests:
        frame = _prediction_frame(root, name)
        if expected_index is None:
            expected_index, expected_labels = frame.index, frame["label"].to_numpy()
        elif not frame.index.equals(expected_index) or not np.array_equal(
            frame["label"].to_numpy(), expected_labels, equal_nan=True
        ):
            raise ValueError("Test forecasts do not share identical endpoints and labels")
        metrics, daily, _ = _score(frame["score"], frame["label"])
        _assert_close(metrics, result["test"][name], f"test.{name}")
        scores[name], daily_scores[name] = metrics, daily
    zero, _, _ = _score(pd.Series(0.0, index=frame.index), frame["label"])
    _assert_close(zero, result["test"]["zero_return"], "test.zero_return")
    interval = _paired_interval(daily_scores[selected].rank_ic, daily_scores["incumbent"].rank_ic)
    _assert_close(interval, result["rank_ic_difference_block_bootstrap"], "paired_interval")
    if references:
        comparisons = {
            name: _paired_interval(daily_scores[selected].rank_ic, daily_scores[name].rank_ic)
            for name in references
            if name != selected
        }
        _assert_close(comparisons, result["reference_comparisons"], "reference_comparisons")
    trials = _read(root / "trials.json")["trials"]
    if len({row["number"] for row in trials}) != len(trials):
        raise ValueError("Duplicate trial numbers")
    states = dict(sorted(Counter(row["state"] for row in trials).items()))
    if states.get("RUNNING", 0):
        raise ValueError("Completed publication cannot contain a running trial")
    full_resource = []
    for trial in trials:
        reports = trial.get("intermediate_values", {})
        value = reports.get(str(protocol["config"]["max_epochs"]))
        if value is not None and not trial.get("attributes", {}).get("incumbent"):
            full_resource.append(
                {
                    "candidate": f"trial-{trial['number']:04d}",
                    "state": trial["state"],
                    "rank_ic": value,
                }
            )
    full_resource.sort(key=lambda row: (-row["rank_ic"], row["candidate"]))
    top_full = [row["candidate"] for row in full_resource[: protocol["config"]["top_k"]]]
    admitted = [
        name for name in lock["candidates"] if name != "incumbent" and name not in references
    ]
    return {
        "status": "passed",
        "protocol_sha256": protocol["identity_sha256"],
        "selection_lock_sha256": result["selection_lock_sha256"],
        "selected": selected,
        "trial_states": states,
        "full_resource_screening_ranking": full_resource,
        "full_resource_top_k_matches_shortlist": (set(top_full) == set(admitted))
        if full_resource
        else None,
        "checkpoints_verified": checkpoint_rows,
        "confirmation_fits_rescored": len(confirmation_rows),
        "validation_ranking_recomputed": ranking,
        "test_metrics_recomputed": scores,
        "zero_return_rmse": zero["rmse"],
        "rank_ic_difference_block_bootstrap": interval,
        "execution_receipts": timestamps,
        "timestamp_scope": "Recorded execution order plus code boundary; not an independent "
        "timestamp attestation or proof that historical prices were unseen.",
        "csv_precision_tolerance": {"relative": 2e-7, "absolute": 2e-9},
    }


def _model_card(protocol, lock, result):
    selected = lock["selected"]
    config = resolve_config(result["best_config"])
    if config["optimizer"] == "muon":
        optimizer = (
            f"Muon handles eligible hidden matrices with learning rate {config['muon_lr']:.8g}, "
            f"momentum {config['momentum']:.3g}, and LR adjustment "
            f"`{config['muon_adjust_lr_fn'] or 'original scaling'}`. "
            f"AdamW handles the remaining parameters with learning rate {config['lr']:.8g} "
            f"and betas ({config['beta1']:.3g}, {config['beta2']:.3g})."
        )
    else:
        optimizer = f"Optimizer `{config['optimizer']}`, learning rate {config['lr']:.8g}."
    loss_detail = (
        f" Huber delta is {config['huber_delta']:.8g} on train-standardized targets."
        if config["loss"] == "huber"
        else ""
    )
    lines = [
        "# Validation-selected financial forecasting model",
        "",
        f"Selected candidate: **{selected}** (`{config['architecture']}`). Selection maximizes "
        "mean daily validation RankIC across the registered folds and seeds. The incumbent "
        "remains eligible to win. Test performance never changes this selection.",
        "",
        "This is a bounded, exploratory historical search. The reserved interval was already "
        "used in earlier project research; it is not a pristine or prospective confirmation. "
        "These forecast metrics do not establish portfolio profitability.",
        "",
        "## Evidence",
        "",
        "| Forecast | Test daily RankIC | Test RMSE |",
        "| --- | ---: | ---: |",
    ]
    for name in dict.fromkeys(
        [selected, "incumbent", *protocol["config"].get("reference_candidates", {}), "zero_return"]
    ):
        row = result["test"][name]
        rank = "undefined" if row["rank_ic"] is None else f"{row['rank_ic']:.6f}"
        lines.append(f"| {name} | {rank} | {row['rmse']:.8f} |")
    lines.extend(
        [
            "",
            f"Test signals: **{result['test_period'][0]}–{result['test_period'][1]}**. "
            f"The selected forecast averages seeds {lock['ensemble_seeds']} from the final "
            "validation fold, in raw-return units. See [result.json](result.json) for the "
            "paired date-block uncertainty interval and complete metrics.",
            "",
            "## Model and training recipe",
            "",
            f"Width {config['d_model']}, depth {config['num_layers']}, lookback "
            f"{config['sequence_length']} sessions; weight decay {config['weight_decay']:.8g}, "
            f"loss `{config['loss']}`, schedule `{config['schedule']}`.{loss_detail} "
            "The complete resolved recipe is [best_config.json](best_config.json).",
            "",
            optimizer,
            "",
            "| Fold | Training signals | Validation signals |",
            "| --- | --- | --- |",
        ]
    )
    for fold in protocol["folds"]:
        train, valid = fold["segments"]["train"], fold["segments"]["valid"]
        lines.append(f"| {fold['id']} | {train[0]}–{train[1]} | {valid[0]}–{valid[1]} |")
    lines.extend(
        [
            "",
            f"Target: `{protocol['label']}`. Two observed sessions are purged at each "
            "split boundary. Train-only robust feature normalization and train-only target "
            "scaling are fitted separately for each fold. Inputs are the existing 157 OHLCV "
            "factors over historical CSI300 membership intervals.",
            "",
            "## Reproduce and verify",
            "",
            "```bash",
            'python -m pip install -e ".[search]"',
            f"fts download-chenditc --provider .data/cn --release {protocol['config']['release']}",
            "fts hpo --provider .data/cn --config PATH/TO/search_config.json --output runs/hpo-reproduction",
            "python scripts/publish_hpo_evidence.py --verify PATH/TO/THIS/DIRECTORY",
            "```",
            "",
            "Use the recorded source commit and package versions in [protocol.json](protocol.json) "
            "for exact reproduction. The source hash map identifies every research module. "
            "Full study reconstruction needs the pinned provider; it is not copied here.",
            "",
            "[environment.json](environment.json) records the publication-time Python version "
            "and every installed distribution name/version, without local paths. Its six core "
            "packages are verified to match the training protocol. The full mapping is a "
            "publication-environment receipt, not an independently attested training lockfile.",
            "",
            "Each final-fold checkpoint is a numerical `weights.npz` plus JSON metadata under "
            "`confirmation/<candidate>/<fold>/seed-<seed>/checkpoint/`. Load with "
            "`TrainedCandidate.load(path)`. Its `predict` method expects a Qlib dataset prepared "
            "with the same fold's fitted normalization and configured sequence length; the "
            "weight file alone does not preprocess raw market prices.",
            "",
            "## Limits and scope",
            "",
            "The source is a revised historical dataset, not certified publication-time snapshots. "
            "Repeated seeds measure training variation; the chronological folds add a limited "
            "regime check. Validation has been used for selection, and the date-block interval "
            "is exploratory. No live order, model alias, frozen five-seed study or prospective "
            "pilot was changed. Unsuccessful and pruned trial receipts are retained.",
            "",
            "[Integrity and numerical audit](audit.json) · [All trial states](trials.json) · "
            "[Validation confirmation](confirmation.csv) · [File checksums](manifest.json)",
            "",
        ]
    )
    return "\n".join(lines)


def _copy_file(source, root, destination, *, compress=False):
    relative = source.relative_to(root)
    target = destination / relative
    if compress:
        target = target.with_suffix(target.suffix + ".gz")
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"Expected a regular evidence file: {source}")
    if compress:
        with source.open("rb") as incoming, target.open("wb") as outgoing:
            with gzip.GzipFile(filename="", mode="wb", fileobj=outgoing, mtime=0) as compressed:
                shutil.copyfileobj(incoming, compressed)
    else:
        shutil.copyfile(source, target)


def publish(study, output):
    study, output = Path(study).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Publication destination already exists; choose a new directory")
    if study == output or study in output.parents or output in study.parents:
        raise ValueError("Study and publication directories must be separate")
    audit = audit_study(study)
    protocol, lock, result = (
        _read(study / name) for name in ("protocol.json", "selection_lock.json", "result.json")
    )
    environment = publication_environment(protocol)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        for name in CORE_FILES:
            _copy_file(study / name, study, staging)
        for pattern in (
            "execution_receipts/*.json",
            "screening/trial-*/progress.json",
            "screening/trial-*/fit.json",
            "confirmation/*/*/seed-*/fit.json",
            "confirmation/*/*/seed-*/checkpoint/metadata.json",
            "confirmation/*/*/seed-*/checkpoint/weights.npz",
        ):
            for source in sorted(study.glob(pattern)):
                _copy_file(source, study, staging)
        for pattern in (
            "screening/trial-*/validation_predictions.csv",
            "screening/trial-*/validation_daily.csv",
            "confirmation/*/*/seed-*/validation_predictions.csv",
            "confirmation/*/*/seed-*/validation_daily.csv",
            "test-*.csv",
        ):
            for source in sorted(study.glob(pattern)):
                _copy_file(source, study, staging, compress=True)
        _write(staging / "best_config.json", resolve_config(result["best_config"]))
        _write(staging / "search_config.json", protocol["config"])
        _write(staging / "environment.json", environment)
        _write(staging / "audit.json", audit)
        (staging / "MODEL_CARD.md").write_text(
            _model_card(protocol, lock, result), encoding="utf-8"
        )
        files = {
            path.relative_to(staging).as_posix(): {
                "sha256": _sha(path),
                "bytes": path.stat().st_size,
            }
            for path in sorted(staging.rglob("*"))
            if path.is_file()
        }
        manifest = {
            "schema_version": 1,
            "kind": "financial_ts_hpo_public_evidence",
            "protocol_sha256": protocol["identity_sha256"],
            "selection_lock_sha256": result["selection_lock_sha256"],
            "source_commit": protocol["source_commit"],
            "selected": lock["selected"],
            "dataset_release": protocol["source"]["release_tag"],
            "dataset_archive_sha256": protocol["source"]["validation"]["manifest"][
                "archive_sha256"
            ],
            "trial_states": audit["trial_states"],
            "files": files,
            "artifact_note": "Curated completed-study evidence. CSVs use deterministic gzip; "
            "numerical checkpoints are NPZ plus JSON. No provider, database, "
            "cache, pickle, environment binaries, lock or temporary file is included. "
            "Publication package-version metadata is retained in environment.json. "
            "This manifest excludes itself from its file checksum table.",
        }
        _write(staging / "manifest.json", manifest)
        verify(staging)
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {
        "status": "published",
        "output": str(output),
        "files": len(files),
        "selected": lock["selected"],
        "protocol_sha256": protocol["identity_sha256"],
    }


def verify(output):
    output = Path(output).resolve()
    manifest = _read(output / "manifest.json")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("kind") != "financial_ts_hpo_public_evidence"
    ):
        raise ValueError("Unsupported evidence manifest")
    files = manifest["files"]
    actual = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
    if actual != set(files) | {"manifest.json"}:
        raise ValueError("Published file roster differs from the manifest")
    for relative, receipt in files.items():
        path = output.joinpath(*_relative(relative).parts)
        if (
            path.is_symlink()
            or path.stat().st_size != receipt["bytes"]
            or _sha(path) != receipt["sha256"]
        ):
            raise ValueError(f"Published file checksum/size/type mismatch: {relative}")
    audit = audit_study(output)
    verify_environment(_read(output / "environment.json"), _read(output / "protocol.json"))
    for key in ("protocol_sha256", "selection_lock_sha256", "selected", "trial_states"):
        if audit[key] != manifest[key]:
            raise ValueError(f"Manifest differs from retained evidence: {key}")
    _assert_close(audit, _read(output / "audit.json"), "audit")
    return {
        "status": "verified",
        "files": len(files),
        "selected": audit["selected"],
        "trial_states": audit["trial_states"],
        "protocol_sha256": audit["protocol_sha256"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--study", type=Path, help="Completed local HPO study to publish")
    mode.add_argument("--verify", type=Path, help="Verify an already published evidence directory")
    parser.add_argument(
        "--output", type=Path, help="New publication directory; required with --study"
    )
    args = parser.parse_args(argv)
    if args.study is not None:
        if args.output is None:
            parser.error("--study requires --output")
        result = publish(args.study, args.output)
    else:
        if args.output is not None:
            parser.error("--output is not used with --verify")
        result = verify(args.verify)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
