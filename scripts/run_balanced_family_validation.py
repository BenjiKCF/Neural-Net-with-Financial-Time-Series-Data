"""Equal-budget, validation-only comparison of five financial model families.

Eight independent groups share one immutable design. Five groups each screen
four common recipes and confirm one winner; three groups confirm protected
historical recipes. No code in this runner constructs a test dataset.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from filelock import FileLock

from financial_ts.hpo import (
    LABEL,
    _digest,
    _now,
    _record_fit,
    _score,
    _versions,
    make_validation_folds,
    prepare_dataset,
)
from financial_ts.hpo_training import TrainedCandidate, _network, resolve_config, train_candidate
from financial_ts.workflow import _provider_fingerprint, _read_calendar

REPO = Path(__file__).resolve().parents[1]
H3 = Path("reports/hyperparameter_search/research2026_20261201")
FAMILIES = {
    "multiscale_residual_mixer", "regime_linear_moe", "spectral_regime_moe",
    "progressive_patch_mixer", "spectral_patch_moe",
}
REFERENCES = {
    "reference_initial_mixer", "reference_stage2_moe", "reference_spectral_patch_trial3",
}
RTOL, ATOL = 2e-7, 2e-9


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_commit():
    commit = subprocess.check_output(
        ["git", "-c", f"safe.directory={REPO}", "rev-parse", "HEAD"],
        cwd=REPO, text=True,
    ).strip()
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise ValueError("A full source commit identity is required")
    return commit


def candidates(config):
    """Resolve the complete registered grid, keeping protected recipes separate."""
    if set(config["families"]) != FAMILIES or set(config["references"]) != REFERENCES:
        raise ValueError("Require the five declared families and three protected references")
    recipes = config["recipes"]
    expected = {(optimizer, loss) for optimizer in ("adamw", "muon")
                for loss in ("mse", "huber")}
    if len(recipes) != 4 or {(r["optimizer"], r["loss"]) for r in recipes.values()} != expected:
        raise ValueError("Each family requires all four common optimizer/objective recipes")
    if any(set(r) != {"optimizer", "loss"} for r in recipes.values()):
        raise ValueError("Recipe-specific overrides may only choose optimizer and objective")
    if any(not name.replace("_", "").isalnum() for name in recipes):
        raise ValueError("Invalid recipe identifier")
    if (config["release"] != "2026-11-26" or config["validation_folds"] != 2
            or config["screen_epochs"] != 6 or config["confirmation_epochs"] != 12
            or config["screen_seed"] != 42
            or config["confirmation_seeds"] != [7, 42, 101, 913, 2026]
            or config["device"] != "cpu"):
        raise ValueError("Frozen data, fold, seed and epoch contract differs")
    if type(config["num_threads"]) is not int or config["num_threads"] < 1:
        raise ValueError("Invalid CPU thread budget")
    if config["expected_fits"] != {"screening": 40, "confirmation": 80, "total": 120}:
        raise ValueError("Expected fit counts differ")
    result = {}
    for family, extra in config["families"].items():
        if set(extra) != {"architecture_kwargs"}:
            raise ValueError("Family overrides may only set architecture-specific arguments")
        result[family] = {
            recipe: resolve_config({**config["shared_candidate"], **extra, **options,
                                    "architecture": family})
            for recipe, options in recipes.items()
        }
    for name, recipe in config["references"].items():
        result[name] = {name: resolve_config(recipe)}
    for group in result.values():
        for recipe in group.values():
            with torch.random.fork_rng(devices=[]):
                count = sum(p.numel() for p in _network(recipe).parameters())
            if count > config["parameter_ceiling"]:
                raise ValueError("Candidate exceeds registered parameter ceiling")
    return result


def rank(rows):
    if not rows:
        raise ValueError("Cannot rank an empty fit roster")
    frame = pd.DataFrame(rows)
    if frame.duplicated(["candidate", "fold", "seed"]).any():
        raise ValueError("Duplicate fit")
    if not np.isfinite(frame.rank_ic).all() or not np.isfinite(frame.rmse).all():
        raise ValueError("Nonfinite validation metric")
    if (frame.groupby("candidate").parameter_count.nunique() != 1).any():
        raise ValueError("Inconsistent candidate parameter counts")
    result = frame.groupby("candidate").agg(
        mean_validation_rank_ic=("rank_ic", "mean"),
        std_across_fold_seeds=("rank_ic", lambda values: values.std(ddof=0)),
        mean_validation_rmse=("rmse", "mean"),
        parameter_count=("parameter_count", "first"), fits=("seed", "size"),
    ).reset_index().sort_values(
        ["mean_validation_rank_ic", "parameter_count", "candidate"],
        ascending=[False, True, True],
    )
    return result.to_dict("records")


def roster(rows, names, folds, seeds):
    expected = {(name, fold["id"], seed) for name in names for fold in folds for seed in seeds}
    actual = {(r["candidate"], r["fold"], r["seed"]) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("Fit roster differs from the registered design")


def evidence_files(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*"))
            if p.is_file() and not any(x in p.relative_to(root).parts for x in
                                      ("runtime", "mlruns", ".group.lock"))
            and p.name not in {"manifest.json", "audit.json"} and not p.name.endswith(".tmp")}


def checked_path(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Evidence path escapes its root")
    return path


def frozen_folds(calendar, config, expected):
    # Segment bounds produced by resolve_segments are tuples; the immutable
    # reference protocol stores the same bounds as JSON arrays. Compare their
    # canonical stored representation without weakening any date boundary.
    folds = json.loads(json.dumps(make_validation_folds(calendar, config)))
    if folds != expected:
        raise ValueError("Chronological folds differ from the frozen H3 folds")
    return folds


def register(provider, root, config, config_path, group):
    resolved = candidates(config)
    if group not in resolved:
        raise ValueError("Unknown group")
    frozen = read(REPO / H3 / "protocol.json")
    provider_identity = _provider_fingerprint(provider)
    metadata = read(provider / "metadata.json")
    if (provider_identity != frozen["provider"] or metadata.get("synthetic")
            or metadata.get("release_tag") != config["release"]
            or metadata.get("source") != "chenditc/investment_data"):
        raise ValueError("Provider differs from the verified frozen H3 data")
    folds = frozen_folds(_read_calendar(provider), config, frozen["folds"])
    original = read(REPO / "configs/hpo_research2026.json")["reference_candidates"]
    trial = next(t for t in read(REPO / H3 / "trials.json")["trials"] if t["number"] == 3)
    expected_refs = {**original, "reference_spectral_patch_trial3": trial["attributes"]["config"]}
    if trial["state"] != "COMPLETE" or config["references"] != expected_refs:
        raise ValueError("Protected reference recipe differs from its retained source")
    sources = list(sorted((REPO / "src/financial_ts").rglob("*.py")))
    sources += [Path(__file__).resolve(), config_path.resolve(),
                REPO / "configs/hpo_research2026.json", REPO / H3 / "protocol.json",
                REPO / H3 / "trials.json", REPO / "requirements/research-constraints.txt"]
    hashes = {p.relative_to(REPO).as_posix(): sha(p) for p in sources}
    design = {
        "schema_version": 1, "config": config, "resolved_candidates": resolved,
        "provider": provider_identity, "folds": folds, "label": LABEL,
        "source_commit": source_commit(), "source_sha256": hashes, "packages": _versions(),
        "selection": "One winner per family by mean daily validation Rank IC over both folds; "
                     "ties use parameter count then recipe name. Confirm each family winner "
                     "and all three protected references on all five declared seeds.",
        "test_evaluated": False,
    }
    digest = _digest(design)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "protocol.json").exists():
        prior = read(root / "protocol.json")
        if prior["identity_sha256"] != digest or prior["group"] != group:
            raise ValueError("Existing group has a different immutable study identity")
        return prior
    for path in sources:
        target = root / "source" / path.relative_to(REPO)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    protocol = {**design, "identity_sha256": digest, "group": group,
                "registered_at_utc": _now()}
    save(root / "protocol.json", protocol)
    return protocol


def validation_frame(folder):
    frame = pd.read_csv(folder / "validation_predictions.csv", parse_dates=["datetime"],
                        dtype={"instrument": str}).set_index(["datetime", "instrument"])
    if frame.index.has_duplicates or not np.isfinite(frame.score).all():
        raise ValueError("Invalid validation predictions or duplicate endpoints")
    return frame


def verify_fit(folder, candidate, seed, epochs, identity):
    completion = read(folder / "complete.json")
    if completion["identity"] != identity:
        raise ValueError("Fit identity differs")
    files = {p.relative_to(folder).as_posix(): sha(p) for p in folder.rglob("*")
             if p.is_file() and p.name != "complete.json"}
    if files != completion["files"]:
        raise ValueError("Fit file hashes differ")
    receipt = read(folder / "fit.json")
    if receipt["config"] != candidate or receipt["seed"] != seed:
        raise ValueError("Fit recipe or seed differs")
    history = receipt["history"]
    if len(history) != epochs or [r["epoch"] for r in history] != list(range(1, epochs + 1)):
        raise ValueError("Fit did not complete its full registered epoch budget")
    model = TrainedCandidate.load(folder / "checkpoint", threads=1)
    if (model.config != candidate or model.seed != seed or model.history != history
            or model.best_epoch != receipt["best_epoch"]
            or model.parameter_count != receipt["parameter_count"]
            or sum(p.numel() for p in model.model.parameters()) != model.parameter_count):
        raise ValueError("Numerical checkpoint differs from the fit receipt")
    best = max(history, key=lambda row: row["rank_ic"])
    if best["epoch"] != receipt["best_epoch"]:
        raise ValueError("Checkpoint is not selected by validation Rank IC")
    frame = validation_frame(folder)
    metrics, _, _ = _score(frame.score, frame.label)
    for key in ("rank_ic", "rmse", "ic"):
        if (not np.isclose(metrics[key], receipt["validation"][key], rtol=RTOL, atol=ATOL)
                or not np.isclose(metrics[key], best[key], rtol=RTOL, atol=ATOL)):
            raise ValueError(f"Saved validation {key} does not reproduce")
    return receipt, frame


def fit_one(dataset, folder, candidate, seed, epochs, protocol, phase, name, fold):
    identity = {"protocol_sha256": protocol["identity_sha256"], "group": protocol["group"],
                "phase": phase, "candidate": name, "fold": fold["id"], "seed": seed,
                "epochs": epochs}
    if (folder / "complete.json").exists():
        receipt, _ = verify_fit(folder, candidate, seed, epochs, identity)
    else:
        if folder.exists():
            destination = folder.parents[3] / "interrupted" / f"{phase}-{name}-{fold['id']}-{seed}"
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination = destination.with_name(destination.name + f"-{pd.Timestamp.now().value}")
            folder.rename(destination)
        dataset.step_len = candidate["sequence_length"]
        fitted = train_candidate(dataset, candidate, seed=seed, max_epochs=epochs,
                                 threads=protocol["config"]["num_threads"], device="cpu")
        receipt = _record_fit(fitted, folder, dataset, save_weights=True)
        save(folder / "complete.json", {"identity": identity, "files": {
            p.relative_to(folder).as_posix(): sha(p) for p in folder.rglob("*") if p.is_file()
        }})
    row = {"candidate": name, "fold": fold["id"], "seed": seed,
           "rank_ic": receipt["validation"]["rank_ic"],
           "rmse": receipt["validation"]["rmse"],
           "parameter_count": receipt["parameter_count"], "fit_seconds": receipt["fit_seconds"]}
    print(json.dumps({"group": protocol["group"], "phase": phase, **row}), flush=True)
    return row


def run_phase(provider, root, protocol, selected, phase):
    config = protocol["config"]
    seeds = [config["screen_seed"]] if phase == "screening" else config["confirmation_seeds"]
    epochs = config["screen_epochs"] if phase == "screening" else config["confirmation_epochs"]
    rows = []
    for fold in protocol["folds"]:
        dataset = prepare_dataset(provider, fold, root / "runtime" / phase / fold["id"],
                                  evaluation=False)
        if set(dataset.segments) != {"train", "valid"}:
            raise ValueError("Validation-only dataset exposed an unexpected segment")
        for name, candidate in selected.items():
            for seed in seeds:
                folder = root / phase / name / fold["id"] / f"seed-{seed}"
                rows.append(fit_one(dataset, folder, candidate, seed, epochs, protocol,
                                    phase, name, fold))
                pd.DataFrame(rows).to_csv(root / f"{phase}.csv", index=False)
        del dataset
    roster(rows, selected, protocol["folds"], seeds)
    return rows


def run(provider, root, config, config_path, group):
    root.mkdir(parents=True, exist_ok=True)
    if provider == root or provider in root.parents or root in provider.parents:
        raise ValueError("Provider and evidence directories must be separate")
    with FileLock(str(root / ".group.lock"), timeout=0):
        protocol = register(provider, root, config, config_path, group)
        if (root / "manifest.json").exists():
            return verify(root)
        all_candidates = protocol["resolved_candidates"][group]
        if group in FAMILIES:
            screening = run_phase(provider, root, protocol, all_candidates, "screening")
            ranking = rank(screening)
            winner = ranking[0]["candidate"]
            save(root / "shortlist.json", {"selected": winner, "ranking": ranking,
                                           "locked_at_utc": _now(),
                                           "protocol_sha256": protocol["identity_sha256"]})
            selected = {winner: all_candidates[winner]}
        else:
            screening, selected = [], all_candidates
        confirmed = run_phase(provider, root, protocol, selected, "confirmation")
        result = {"group": group, "protocol_sha256": protocol["identity_sha256"],
                  "screening": rank(screening) if screening else [],
                  "confirmation": rank(confirmed), "selected_candidates": selected,
                  "screening_fits": len(screening), "confirmation_fits": len(confirmed),
                  "test_evaluated": False, "completed_at_utc": _now()}
        save(root / "result.json", result)
        save(root / "manifest.json", evidence_files(root))
        audit = verify(root)
        save(root / "audit.json", audit)
        return audit


def assert_rankings(claimed, computed):
    if len(claimed) != len(computed):
        raise ValueError("Ranking length differs")
    for left, right in zip(claimed, computed, strict=True):
        for key in ("candidate", "parameter_count", "fits"):
            if left[key] != right[key]:
                raise ValueError("Ranking identities differ")
        for key in ("mean_validation_rank_ic", "std_across_fold_seeds", "mean_validation_rmse"):
            if not np.isclose(left[key], right[key], rtol=RTOL, atol=ATOL):
                raise ValueError("Ranking metric differs")


def verify_phase(root, protocol, selected, phase, common_rosters):
    config = protocol["config"]
    seeds = [config["screen_seed"]] if phase == "screening" else config["confirmation_seeds"]
    epochs = config["screen_epochs"] if phase == "screening" else config["confirmation_epochs"]
    rows = pd.read_csv(root / f"{phase}.csv").to_dict("records")
    roster(rows, selected, protocol["folds"], seeds)
    expected_paths = set()
    computed = []
    for row in rows:
        name, fold, seed = row["candidate"], row["fold"], int(row["seed"])
        folder = root / phase / name / fold / f"seed-{seed}"
        expected_paths.add(folder / "complete.json")
        identity = {"protocol_sha256": protocol["identity_sha256"], "group": protocol["group"],
                    "phase": phase, "candidate": name, "fold": fold, "seed": seed,
                    "epochs": epochs}
        receipt, frame = verify_fit(folder, selected[name], seed, epochs, identity)
        if fold in common_rosters:
            reference = common_rosters[fold]
            if not frame.index.equals(reference.index) or not np.array_equal(
                frame.label.to_numpy(), reference.to_numpy(), equal_nan=True
            ):
                raise ValueError("Validation endpoint or label rosters differ across fits")
        else:
            common_rosters[fold] = frame.label
        for key in ("rank_ic", "rmse"):
            if not np.isclose(row[key], receipt["validation"][key], rtol=RTOL, atol=ATOL):
                raise ValueError("Fit table differs from saved predictions")
        if row["parameter_count"] != receipt["parameter_count"]:
            raise ValueError("Fit table parameter count differs")
        computed.append({**row, "rank_ic": receipt["validation"]["rank_ic"],
                         "rmse": receipt["validation"]["rmse"]})
    if set((root / phase).rglob("complete.json")) != expected_paths:
        raise ValueError("Unexpected fit outside the registered roster")
    return computed


def verify(root, common_rosters=None):
    root = Path(root)
    manifest = read(root / "manifest.json")
    for name in manifest:
        checked_path(root, name)
    if manifest != evidence_files(root):
        raise ValueError("Group evidence manifest differs")
    protocol, result = read(root / "protocol.json"), read(root / "result.json")
    design = {key: value for key, value in protocol.items()
              if key not in {"identity_sha256", "group", "registered_at_utc"}}
    if _digest(design) != protocol["identity_sha256"]:
        raise ValueError("Protocol identity does not reproduce")
    for name, digest in protocol["source_sha256"].items():
        if sha(checked_path(root / "source", name)) != digest:
            raise ValueError("Bundled source hash differs")
    config, group = protocol["config"], protocol["group"]
    resolved = candidates(config)
    if resolved != protocol["resolved_candidates"] or group not in resolved:
        raise ValueError("Resolved candidates differ from the protocol")
    if result["group"] != group or result["protocol_sha256"] != protocol["identity_sha256"]:
        raise ValueError("Result belongs to a different group or protocol")
    if result["test_evaluated"] is not False or protocol["test_evaluated"] is not False:
        raise ValueError("Validation-only scope differs")
    common_rosters = {} if common_rosters is None else common_rosters
    if group in FAMILIES:
        screening = verify_phase(root, protocol, resolved[group], "screening", common_rosters)
        ranking = rank(screening)
        shortlist = read(root / "shortlist.json")
        if (shortlist["selected"] != ranking[0]["candidate"]
                or shortlist["protocol_sha256"] != protocol["identity_sha256"]):
            raise ValueError("Family shortlist does not reproduce")
        assert_rankings(shortlist["ranking"], ranking)
        selected = {ranking[0]["candidate"]: resolved[group][ranking[0]["candidate"]]}
        assert_rankings(result["screening"], ranking)
    else:
        screening, selected = [], resolved[group]
        if (root / "screening.csv").exists() or result["screening"]:
            raise ValueError("Protected references must not be screened or reselected")
    confirmed = verify_phase(root, protocol, selected, "confirmation", common_rosters)
    if (result["selected_candidates"] != selected or result["screening_fits"] != len(screening)
            or result["confirmation_fits"] != len(confirmed)):
        raise ValueError("Result fit coverage or selected recipe differs")
    assert_rankings(result["confirmation"], rank(confirmed))
    return {"status": "passed", "group": group, "protocol_sha256": protocol["identity_sha256"],
            "screening_fits": len(screening), "confirmation_fits": len(confirmed),
            "checkpoints_verified": len(screening) + len(confirmed),
            "test_evaluated": False, "inference_replayed": False,
            "csv_precision_tolerance": {"relative": RTOL, "absolute": ATOL}}


def aggregate(root):
    root = Path(root)
    common_rosters, protocols, audits, rows, screens = {}, [], [], [], []
    for group in sorted(FAMILIES | REFERENCES):
        folder = root / group
        audits.append(verify(folder, common_rosters))
        protocol = read(folder / "protocol.json")
        if protocol["group"] != group:
            raise ValueError("Group directory and identity differ")
        protocols.append(protocol)
        for phase, destination in (("screening", screens), ("confirmation", rows)):
            path = folder / f"{phase}.csv"
            if path.exists():
                for row in pd.read_csv(path).to_dict("records"):
                    destination.append({**row, "group": group,
                                        "recipe": row["candidate"],
                                        "candidate": f"{group}/{row['candidate']}"})
    if len({p["identity_sha256"] for p in protocols}) != 1:
        raise ValueError("Groups have different config, source, package or provider identities")
    if len(screens) != 40 or len(rows) != 80:
        raise ValueError("Aggregated study does not have exactly 40 screening and 80 confirmation fits")
    ranking = rank(rows)
    matched = rank([row for row in rows if row["group"] in FAMILIES])
    output = root / "summary"
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "confirmation.csv", index=False)
    pd.DataFrame(screens).to_csv(output / "screening.csv", index=False)
    result = {"status": "complete_independently_verified_validation_only",
              "protocol_sha256": protocols[0]["identity_sha256"],
              "selected": ranking[0]["candidate"], "matched_family_selected": matched[0]["candidate"],
              "confirmation": ranking, "matched_family_confirmation": matched,
              "fit_counts": {"screening": len(screens), "confirmation": len(rows),
                             "total": len(screens) + len(rows)},
              "test_evaluated": False, "scope": protocols[0]["config"]["scope"],
              "interpretation": "Equal new search budget applies to the five common-recipe "
                                "families. Protected historical recipes are separate anchors. "
                                "Fold-seed standard deviations are descriptive, not confidence "
                                "intervals. All folds were inspected in prior development.",
              "group_manifests": {group: sha(root / group / "manifest.json")
                                  for group in sorted(FAMILIES | REFERENCES)},
              "audits": audits}
    save(output / "result.json", result)
    save(output / "protocol.json", {key: value for key, value in protocols[0].items()
                                    if key not in {"group", "registered_at_utc"}})
    save(output / "manifest.json", evidence_files(output))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/balanced_family_validation.json"))
    parser.add_argument("--provider", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--group", choices=sorted(FAMILIES | REFERENCES))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate-config", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    if args.validate_config:
        resolved = candidates(read(args.config))
        result = {"groups": list(resolved), "candidate_counts": {k: len(v) for k, v in resolved.items()},
                  "fit_counts": read(args.config)["expected_fits"]}
    elif args.output is None:
        parser.error("An output path is required")
    elif args.aggregate:
        result = aggregate(args.output.resolve())
    elif args.verify:
        result = verify(args.output.resolve())
    elif args.provider is None or args.group is None:
        parser.error("Training requires --provider and --group")
    else:
        result = run(args.provider.resolve(), args.output.resolve(), read(args.config),
                     args.config.resolve(), args.group)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
