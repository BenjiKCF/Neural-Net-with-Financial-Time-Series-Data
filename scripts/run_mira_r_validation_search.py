"""Validation-only, independent MIRA-R screening and matched confirmation.

No test dataset is constructed. The previous seven-arm study stays unchanged.
All fits reuse its complete-date trainer and numerical checkpoint format.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from financial_ts.hpo import _score
from financial_ts.part4_data import make_part4_folds, prepare_part4_dataset
from financial_ts.workflow import _provider_fingerprint, _read_calendar
from run_panel_five_day import fit, network, panel, restore, save, sha

OVERRIDES = {"sequence_length", "lr", "weight_decay", "grad_clip", "tail_weight", "ic_weight"}


def source_commit(repo):
    """Trust only this explicit checkout for this read-only Git command.

    Actions mounts its host-owned .git directory into a root-owned image.
    A command-local exception avoids disabling ownership checks globally.
    """
    repo = Path(repo).resolve()
    commit = subprocess.check_output(
        ["git", "-c", f"safe.directory={repo}", "rev-parse", "HEAD"],
        cwd=repo, text=True,
    ).strip()
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise ValueError("Expected a full Git commit identity")
    return commit


def recipe_config(config, arm, epochs):
    if set(arm) != {"recipe", "overrides"} or set(arm["overrides"]) - OVERRIDES:
        raise ValueError("Unknown arm or override")
    result = {**config, **arm["overrides"], "epochs": epochs}
    if not 1 <= result["sequence_length"] <= config["sequence_length"]:
        raise ValueError("Arm exceeds registered maximum lookback")
    if any(not np.isfinite(result[k]) or result[k] <= 0 for k in ("lr", "grad_clip")):
        raise ValueError("Invalid optimizer configuration")
    if any(not np.isfinite(result[k]) or result[k] < 0 for k in
           ("weight_decay", "tail_weight", "ic_weight")):
        raise ValueError("Invalid regularization or rank weight")
    return result


def window_view(data, length):
    x, mask, labels, groups = data
    if not 1 <= length <= x.shape[1]:
        raise ValueError("Invalid trailing window")
    return x[:, -length:], mask[:, -length:], labels, groups


def validate(config):
    names = set(config["controls"]) | set(config["challengers"])
    if len(names) != len(config["controls"]) + len(config["challengers"]):
        raise ValueError("Duplicate candidate name")
    if set(config["controls"]) != {"mira_r_reference", "moe", "linear"}:
        raise ValueError("Fixed reference controls required")
    if not 1 <= config["shortlist_size"] <= len(config["challengers"]):
        raise ValueError("Invalid shortlist size")
    if config["screen_epochs"] < 1 or config["confirmation_epochs"] < config["screen_epochs"]:
        raise ValueError("Invalid epoch budgets")
    seeds = config["confirmation_seeds"]
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError("Require five distinct confirmation seeds")
    counts = {}
    for name, arm in {**config["controls"], **config["challengers"]}.items():
        if not name.replace("_", "").isalnum():
            raise ValueError("Invalid candidate identifier")
        local = recipe_config(config, arm, config["screen_epochs"])
        if arm["recipe"]["loss"] not in {"rank", "mse"}:
            raise ValueError("Unsupported objective")
        counts[name] = sum(p.numel() for p in network(arm["recipe"], local).parameters())
        if counts[name] > config["parameter_ceiling"]:
            raise ValueError(f"Candidate exceeds parameter ceiling: {name}")
    return counts


def rank(rows):
    table = pd.DataFrame(rows)
    if table.empty or table.duplicated(["fold", "model", "seed"]).any():
        raise ValueError("Incomplete or duplicate fit roster")
    if not np.isfinite(table.rank_ic).all():
        raise ValueError("Undefined validation Rank IC")
    if (table.groupby("model").parameters.nunique() != 1).any():
        raise ValueError("Parameter counts differ across fits")
    result = table.groupby("model").agg(
        rank_ic=("rank_ic", "mean"), rank_ic_sd=("rank_ic", lambda x: x.std(ddof=0)),
        parameters=("parameters", "first"),
    ).reset_index().sort_values(["rank_ic", "parameters", "model"],
                                ascending=[False, True, True])
    return result.to_dict("records")


def roster(rows, models, folds, seeds):
    expected = {(f["id"], n, s) for f in folds for n in models for s in seeds}
    actual = {(r["fold"], r["model"], r["seed"]) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("Fit roster differs from registered design")


def run_phase(provider, root, config, folds, arms, seeds, epochs, phase):
    rows = []
    for fold in folds:
        # Every contender sees the same endpoints and labels. Only the
        # trailing slice changes for a lookback ablation.
        dataset, task = prepare_part4_dataset(
            provider, fold, {**config, "output_dir": str(root)}, evaluation=False
        )
        if "test" in task["dataset"]["kwargs"]["segments"]:
            raise ValueError("Validation-only task unexpectedly exposed test")
        save(root / f"{phase}-{fold['id']}-task.json", task)
        train, valid = (panel(dataset, s, config) for s in ("train", "valid"))
        for name, arm in arms.items():
            local = recipe_config(config, arm, epochs)
            tr, va = (window_view(data, local["sequence_length"]) for data in (train, valid))
            for seed in seeds:
                folder = root / phase / fold["id"] / name / str(seed)
                receipt = fit(tr, va, arm["recipe"], local, seed, folder)
                save(folder / "arm.json", {"arm": arm, "epochs": epochs, "fold": fold["id"]})
                rows.append({"fold": fold["id"], "model": name, "seed": seed,
                             "rank_ic": receipt["best"]["metrics"]["rank_ic"],
                             "parameters": receipt["parameters"]})
                print(phase, rows[-1], flush=True)
        del dataset, train, valid, tr, va
    roster(rows, arms, folds, seeds)
    pd.DataFrame(rows).to_csv(root / f"{phase}.csv", index=False)
    return rows


def run(provider, root, config, reference):
    counts = validate(config)
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(config["num_threads"])
    torch.use_deterministic_algorithms(True)
    prior = json.loads(reference.read_text())
    fingerprint = _provider_fingerprint(provider)
    if fingerprint != prior["provider"] or config["release"] != prior["config"]["release"]:
        raise ValueError("Provider differs from frozen H2 data")
    folds = make_part4_folds(_read_calendar(provider), config)
    repo = Path(__file__).resolve().parents[1]
    paths = [Path(__file__), Path(__file__).with_name("run_panel_five_day.py")]
    paths += sorted((repo / "src/financial_ts").rglob("*.py"))
    protocol = {"config": config, "provider": fingerprint, "folds": folds,
                "parameters": counts, "torch": torch.__version__,
                "source_commit": source_commit(repo),
                "source_sha256": {str(p.resolve().relative_to(repo)): sha(p) for p in paths},
                "scope": "Validation-only development on previously used historical periods.",
                "selection": "Screen all challengers on both folds, seed 42; "
                             "confirm top two plus all three controls on five seeds. "
                             "Maximize mean daily validation Rank IC; tie: parameters then name.",
                "label": "Ref($close, -6) / Ref($close, -1) - 1"}
    save(root / "protocol.json", protocol)
    screen = run_phase(provider, root, config, folds, config["challengers"],
                       [config["screen_seed"]], config["screen_epochs"], "screen")
    ranking = rank(screen)
    shortlist = [r["model"] for r in ranking[:config["shortlist_size"]]]
    save(root / "shortlist.json", {"shortlist": shortlist, "ranking": ranking})
    arms = {**config["controls"], **{name: config["challengers"][name] for name in shortlist}}
    confirmed = run_phase(provider, root, config, folds, arms, config["confirmation_seeds"],
                          config["confirmation_epochs"], "confirmation")
    ranking = rank(confirmed)
    winner = ranking[0]["model"]
    save(root / "result.json", {"selected": winner, "selected_arm": arms[winner],
                                "confirmation": ranking, "screening": rank(screen),
                                "screening_fits": len(screen), "confirmation_fits": len(confirmed),
                                "scope": protocol["scope"], "test_evaluated": False})
    save(root / "manifest.json", {str(p.relative_to(root)): sha(p)
                                 for p in sorted(root.rglob("*")) if p.is_file()
                                 and "mlruns" not in p.parts and p.name != "manifest.json"})
    verify(root)


def verify_phase(root, config, folds, arms, seeds, epochs, phase):
    rows = pd.read_csv(root / f"{phase}.csv").to_dict("records")
    roster(rows, arms, folds, seeds)
    labels_by_fold = {}
    for row in rows:
        name, fold, seed = row["model"], row["fold"], row["seed"]
        arm = arms[name]
        folder = root / phase / fold / name / str(seed)
        if json.loads((folder / "arm.json").read_text()) != {
            "arm": arm, "epochs": epochs, "fold": fold
        }:
            raise ValueError("Fit arm identity differs")
        local = recipe_config(config, arm, epochs)
        model, _, _ = restore(folder, arm["recipe"], local)
        if sum(p.numel() for p in model.parameters()) != row["parameters"]:
            raise ValueError("Parameter count differs")
        receipt = json.loads((folder / "fit.json").read_text())
        if receipt["seed"] != seed or len(receipt["history"]) != epochs:
            raise ValueError("Fit seed or epoch coverage differs")
        df = pd.read_csv(folder / "validation.csv.gz", parse_dates=["datetime"],
                         dtype={"instrument": str}).set_index(["datetime", "instrument"])
        if df.index.has_duplicates or not np.isfinite(df.score).all():
            raise ValueError("Invalid validation predictions")
        if fold in labels_by_fold:
            ref = labels_by_fold[fold]
            if not df.index.equals(ref.index) or not np.array_equal(
                df.label.to_numpy(), ref.to_numpy(), equal_nan=True
            ):
                raise ValueError("Validation roster or labels differ between arms")
        else:
            labels_by_fold[fold] = df.label
        metrics, _, _ = _score(df.score, df.label)
        if not np.isclose(metrics["rank_ic"], row["rank_ic"], rtol=1e-7, atol=1e-10):
            raise ValueError("Saved validation Rank IC does not reproduce")
        if not np.isclose(max(e["metrics"]["rank_ic"] for e in receipt["history"]),
                          row["rank_ic"], rtol=1e-7, atol=1e-10):
            raise ValueError("Checkpoint is not validation-selected")
    return rank(rows)


def verify(root):
    manifest = json.loads((root / "manifest.json").read_text())
    for name, digest in manifest.items():
        if sha(root / name) != digest:
            raise ValueError(f"Artifact hash differs: {name}")
    protocol = json.loads((root / "protocol.json").read_text())
    config, folds = protocol["config"], protocol["folds"]
    result = json.loads((root / "result.json").read_text())
    screening = verify_phase(root, config, folds, config["challengers"],
                             [config["screen_seed"]], config["screen_epochs"], "screen")
    shortlist = [r["model"] for r in screening[:config["shortlist_size"]]]
    if shortlist != json.loads((root / "shortlist.json").read_text())["shortlist"]:
        raise ValueError("Shortlist differs")
    arms = {**config["controls"], **{name: config["challengers"][name] for name in shortlist}}
    confirmation = verify_phase(root, config, folds, arms, config["confirmation_seeds"],
                                config["confirmation_epochs"], "confirmation")
    if result["selected"] != confirmation[0]["model"] or result["test_evaluated"] is not False:
        raise ValueError("Invalid result selection/scope")
    if result["selected_arm"] != arms[result["selected"]]:
        raise ValueError("Selected arm differs")
    for key, computed in (("screening", screening), ("confirmation", confirmation)):
        claimed = result[key]
        if len(claimed) != len(computed):
            raise ValueError("Ranking length differs")
        for a, b in zip(claimed, computed, strict=True):
            if a["model"] != b["model"] or a["parameters"] != b["parameters"]:
                raise ValueError("Ranking differs")
            if any(not np.isclose(a[k], b[k], rtol=1e-7, atol=1e-10)
                   for k in ("rank_ic", "rank_ic_sd")):
                raise ValueError("Ranking metric differs")
    print("Verified validation-only selection, numerical weights, receipts and common rosters")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/mira_r_validation_search.json"))
    parser.add_argument("--reference", type=Path, default=Path(
        "reports/hyperparameter_search/stage2_20261130/protocol.json"))
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.validate_config:
        print(json.dumps(validate(json.loads(args.config.read_text())), indent=2))
    elif args.verify:
        verify(args.output)
    else:
        if args.provider is None or args.output is None:
            parser.error("Training requires --provider and --output")
        run(args.provider, args.output, json.loads(args.config.read_text()), args.reference)


if __name__ == "__main__":
    main()
