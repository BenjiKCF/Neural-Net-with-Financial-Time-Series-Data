#!/usr/bin/env python3
"""Descriptive replay of the frozen second-stage forecast on the original paper year.

The first-stage scores on this date range were known before the second-stage
registration. Independent temporal confirmation is reported for the later year.
"""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from financial_ts.hydrology_protocol import rolling_metrics
from register_reservoir_confirmation import fit_confirmation, read_lock
from run_reservoir_math import SEEDS, digest, dump, read_site, windows
from summarize_reservoir_math import HOURS, PAPER, SOURCE, compare_rounded_mape, seed_stats


def load(path):
    return json.loads(path.read_text())


def array_digest(a, dtype):
    return hashlib.sha256(np.asarray(a, dtype=dtype, order="C").tobytes()).hexdigest()


def evaluate_one(site, seed, lock, args):
    directory = args.output
    site_receipt = directory / f"{site}-{seed}.json"
    forecast_file = directory / f"{site}-{seed}.npz"
    runner_hash = digest(Path(__file__).read_bytes())
    reference = load(args.reference_receipt)
    if (reference["lock_sha256"] != lock["first_lock"] or reference["seed"] != 1010
            or site not in reference["sites"]):
        raise ValueError("Expected the original seed-1010 receipt for the first-stage lock")
    if site_receipt.exists():
        result = load(site_receipt)
        if (result["site"] != site or result["seed"] != seed or result["lock_sha256"] != args.lock_sha256
                or result["runner_sha256"] != runner_hash or result["sha256"] != digest(forecast_file.read_bytes())
                or result["targets_sha256"] != reference["sites"][site]["targets_sha256"]):
            raise ValueError("Existing replay differs from the selected source, targets or prediction bytes")
        return
    dataset, identity = read_site(args.data_dir, site)
    x, truth = windows(dataset, "test")
    target_hash = array_digest(truth, "<f4")
    if target_hash != reference["sites"][site]["targets_sha256"]:
        raise ValueError("Canonical targets differ from first-stage held-out scoring")
    if len(dataset.test_origins) != 1086 or truth.shape != (1086, 72):
        raise ValueError("Unexpected original-paper evaluation grid")
    with threadpool_limits(1):
        model = fit_confirmation(site, dataset, lock, seed=seed)
        prediction = model.predict(x)
    if prediction.shape != truth.shape or not np.isfinite(prediction).all():
        raise ValueError("Invalid forecast shape or nonfinite forecasts")
    metrics = {str(h): rolling_metrics(prediction, truth, h) for h in HOURS}
    temp = directory / f"{site}-{seed}.partial.npz"
    np.savez_compressed(temp, origins=dataset.test_origins, timestamps=dataset.timestamps[dataset.test_origins],
                        prediction=prediction)
    temp.replace(forecast_file)
    dump(site_receipt, {
        "site": site, "seed": seed, "lock_sha256": args.lock_sha256, "runner_sha256": runner_hash,
        "sha256": digest(forecast_file.read_bytes()), "targets_sha256": target_hash,
        "origins_sha256": identity["test"], "metrics": metrics, "weights": lock["sites"][site]["weights"],
    })
    print(f"Replayed {site}, seed {seed}", flush=True)


def summarize(args, lock):
    cells, receipts = [], {}
    runner_hash = digest(Path(__file__).read_bytes())
    for site, table in PAPER.items():
        rows = []
        for seed in SEEDS:
            path = args.output / f"{site}-{seed}.json"
            record = load(path)
            expected = lock["sites"][site]
            prediction = args.output / f"{site}-{seed}.npz"
            if (record["site"] != site or record["seed"] != seed or record["lock_sha256"] != args.lock_sha256
                    or record["runner_sha256"] != runner_hash or record["origins_sha256"] != expected["identity"]["test"]
                    or record["weights"] != expected["weights"] or digest(prediction.read_bytes()) != record["sha256"]
                    or record["targets_sha256"] != load(args.reference_receipt)["sites"][site]["targets_sha256"]):
                raise ValueError("Unexpected frozen replay receipt")
            receipts[path.name] = digest(path.read_bytes())
            receipts[prediction.name] = record["sha256"]
            rows.append(record["metrics"])
        for h in HOURS:
            paper_rmse, paper_mape = table[h]
            rmse = seed_stats([row[str(h)]["rmse"] for row in rows])
            mape = seed_stats([row[str(h)]["mape"] for row in rows])
            cells.append({"site": site, "hours": h, "rmse": rmse, "mape": mape, "paper_rmse": paper_rmse,
                          "paper_mape": paper_mape, "rmse_ratio_to_paper": rmse["mean"] / paper_rmse,
                          "mape_vs_rounding_interval": compare_rounded_mape(mape["mean"], paper_mape)})
    by_horizon = {}
    for h in HOURS:
        ratios = [c["rmse_ratio_to_paper"] for c in cells if c["hours"] == h]
        by_horizon[str(h)] = {"geometric_mean_rmse_ratio": statistics.geometric_mean(ratios),
                              "lower": sum(r < 1 for r in ratios), "equal": sum(r == 1 for r in ratios),
                              "higher": sum(r > 1 for r in ratios)}
    result = {
        "status": "descriptive replay on the previously opened July 2018–June 2019 test period",
        "paper_source": SOURCE, "lock_sha256": args.lock_sha256, "stage1_lock_sha256": lock["first_lock"],
        "runner_sha256": runner_hash, "seeds": SEEDS, "metric_aggregation": "five individually scored fits, arithmetic mean",
        "site_weights": {s: lock["sites"][s]["weights"] for s in PAPER},
        "by_horizon": by_horizon, "cells": cells, "files_sha256": receipts,
    }
    dump(args.output / "summary.json", result)
    lines = ["# Descriptive replay on the original reservoir benchmark", "",
             "Stage I results for July 2018 through June 2019 were already known when the second-stage "
             "model was proposed. The frozen second-stage recipe was then fitted at each reservoir for "
             "five model seeds. Each fit forecasts the same 1,086 origins.", ""]
    for h in HOURS:
        row = by_horizon[str(h)]
        lines.append(f"- **{h} hours** · RMSE below the printed mean at {row['lower']}/5 sites. "
                     f"Geometric mean candidate/paper RMSE ratio {row['geometric_mean_rmse_ratio']:.4f}.")
    lines.extend(["", "| Reservoir | Hours | Stage II RMSE, mean ± SD | Paper RMSE | Improvement "
                  "| Stage II MAPE | Paper MAPE | MAPE comparison |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"])
    for c in cells:
        lines.append(f"| {c['site'].replace('_', ' ')} | {c['hours']} | {c['rmse']['mean']:.3f} ± "
                     f"{c['rmse']['sample_sd']:.3f} | {c['paper_rmse']:.3f} | "
                     f"{100*(1-c['rmse_ratio_to_paper']):+.2f}% | {c['mape']['mean']:.5f} "
                     f"| {c['paper_mape']:.3f} | {c['mape_vs_rounding_interval']} |")
    lines.extend(["", "MAPE is presented as a fraction. Unresolved values fall inside the paper's "
                  "three-decimal rounding interval. [Huang et al., Table 1](" + SOURCE + ")", ""])
    (args.output / "comparison.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--reference-receipt", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", choices=SEEDS, type=int, action="append")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    lock = read_lock(args.lock, args.lock_sha256)
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        for seed in args.seed or SEEDS:
            for site in PAPER:
                evaluate_one(site, seed, lock, args)
    if args.summarize_only or not args.seed:
        summarize(args, lock)


if __name__ == "__main__":
    main()
