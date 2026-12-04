#!/usr/bin/env python3
"""Compare frozen Stage II and official seed 1010 forecasts on the original paper year."""

import argparse
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_reservoir_modal import ARCHIVE_SHA256, BLOCKS, REPLICATES, SEED, check_coordinates, matrix
from financial_ts.hydrology_protocol import load_prepared, sha256_file
from financial_ts.reservoir_bootstrap import synchronized_rmse_ratios
from summarize_reservoir_math import HOURS, PAPER, matched_official, require

LOCK_SHA = "af1576b885fe0e61a44c51fffea7512522a6c0f7bf2c94055e9465e81c238328"


def read(path):
    return json.loads(path.read_text())


def bundle_map(args):
    """Accept a downloaded zip with its independent GitHub digest or an intake receipt."""
    bundles = {}
    for site, filename, expected in args.official_archive:
        require(site in PAPER and site not in bundles, "Unknown or repeated site")
        bundles[site] = Path(filename), expected
    if args.official_dir:
        for site in PAPER:
            path = args.official_dir / (site + ".json")
            if not path.exists():
                continue
            item = read(path)
            require(item["reservoir"] == site and item["official_seed"] == 1010
                    and item["test_origins"] == 1086, "Wrong official intake receipt")
            value = args.official_dir / item["archive"], item["archive_sha256"]
            require(site not in bundles or bundles[site][1] == value[1], "Conflicting archive digests")
            bundles[site] = value
    for site, (path, expected) in bundles.items():
        require(path.suffix == ".zip" and sha256_file(path) == expected, "Official archive SHA-256 differs")
        if site == "Almaden":
            require(expected == ARCHIVE_SHA256, "Wrong Almaden control archive")
    return bundles


def evaluate(args):
    require(sha256_file(args.lock) == LOCK_SHA, "Wrong second-stage lock")
    lock = read(args.lock)
    identities = {site: spec["identity"] for site, spec in lock["sites"].items()}
    data_archive = identities["Almaden"]["archive"]
    require(all(identity["archive"] == data_archive for identity in identities.values()),
            "The registered datasets have different sources")
    # Reuse the Stage I verifier, with the identical original-year data identities.
    data_lock = {"archive_sha256": data_archive, "sites": identities}
    bundles = bundle_map(args)
    sites, candidates, controls, targets = {}, [], [], []
    calendars = []
    for site in PAPER:
        stem = f"{site}-1010"
        file, receipt_file = args.forecasts/(stem + ".npz"), args.receipts/(stem + ".json")
        receipt = read(receipt_file)
        identity = identities[site]
        require(receipt["site"] == site and receipt["seed"] == 1010 and receipt["lock_sha256"] == LOCK_SHA
                and receipt["weights"] == lock["sites"][site]["weights"]
                and receipt["origins_sha256"] == identity["test"] and sha256_file(file) == receipt["sha256"],
                "Candidate identity, weights, origins, or forecast SHA-256 differ")
        row = {"candidate": receipt["metrics"], "candidate_sha256": receipt["sha256"],
               "candidate_receipt_sha256": sha256_file(receipt_file), "targets_sha256": receipt["targets_sha256"]}
        sites[site] = row
        if site not in bundles:
            continue
        archive, expected = bundles[site]
        peer = matched_official(archive, data_lock, {1010: {site: receipt}}, args.forecasts, args.data_dir)
        require(peer["site"] == site and peer["seed"] == 1010, "Wrong verified official arm")
        row["official_archive_sha256"] = expected
        row["paired"] = peer
        # Explicitly synchronize the actual forecast dates across sites before
        # using shared bootstrap starts. matched_official checked each site individually.
        with ZipFile(archive) as z:
            data = z.read("verified/test_forecasts.npz")
        with np.load(io.BytesIO(data), allow_pickle=False) as off, np.load(file, allow_pickle=False) as cand:
            check_coordinates(cand, off)
            calendars.append(off["timestamps"])
            candidates.append(matrix(cand["prediction"]))
            controls.append(matrix(off["prediction"]))
        dataset = load_prepared(args.data_dir / (site + ".npz"))
        _, standard = dataset.windows("test")
        targets.append(matrix(standard * np.float32(dataset.scaler_std) + np.float32(dataset.scaler_mean)))
    count = len(bundles)
    ans = {
        "period": "July 2018–June 2019, original M2FMoE benchmark",
        "interpretation": "descriptive comparison on the previously opened year",
        "status": "complete" if count == len(PAPER) else "provisional",
        "verified_controls": count, "seed": 1010, "origins_per_site": 1086,
        "stage2_lock_sha256": LOCK_SHA, "sites": sites,
        "uncertainty": {"method": "paired circular-block bootstrap", "replicates": REPLICATES,
                        "seed": SEED, "primary_block_origins": BLOCKS[0], "sensitivity_block_origins": BLOCKS[1]},
        "pending": [site for site in PAPER if site not in bundles],
    }
    if count == len(PAPER):
        require(all(np.array_equal(calendars[0], later) for later in calendars[1:]), "Site calendars differ")
        group = {str(b): synchronized_rmse_ratios(candidates, controls, targets, b) for b in BLOCKS}
        outcomes = {}
        for h in map(str, HOURS):
            ratios = [row["paired"]["metrics"][h]["candidate_rmse"] / row["paired"]["metrics"][h]["official_rmse"]
                      for row in sites.values()]
            ratio = math.exp(sum(map(math.log, ratios)) / len(ratios))
            require(math.isclose(ratio, group[str(BLOCKS[0])][h]["geometric_rmse_ratio"], rel_tol=2e-6),
                    "Sitewise and synchronized point ratios differ")
            outcomes[h] = {"sites_lower": sum(r < 1 for r in ratios), "sites_equal": sum(r == 1 for r in ratios),
                           "sites_higher": sum(r > 1 for r in ratios), "geometric_rmse_ratio": ratio}
        ans["by_horizon"] = outcomes
        ans["synchronized_paired_intervals"] = group
    return ans


def markdown(result):
    text = ["# Stage II against directly fitted M²FMoE on the original year", "",
            "Both models use seed 1010 and the same 1,086 forecast origins and targets per site. "
            "The comparison is descriptive because Stage I results on these dates were available "
            "during development. The fitting budgets differ.", "",
            f"**{result['verified_controls']}/5 official controls verified.**", ""]
    if result["status"] == "complete":
        for h, row in result["by_horizon"].items():
            ratio = row["geometric_rmse_ratio"]
            lower, upper = result["synchronized_paired_intervals"]["90"][h]["geometric_rmse_ratio_95pct_ci"]
            text.append(f"- **{h} hours** · Lower RMSE at {row['sites_lower']}/5 sites. Geometric mean "
                        f"Stage II / official RMSE ratio {ratio:.4f} (30-day block 95% interval "
                        f"{lower:.4f} to {upper:.4f}).")
        text.append("")
    text.extend(["| Reservoir | Hours | Stage II RMSE | Official RMSE | Reduction | 30-day block 95% interval | "
                 "Stage II / official MAPE |", "|---|---:|---:|---:|---:|---|---|"])
    for site, row in result["sites"].items():
        for h in map(str, HOURS):
            own = row["candidate"][h]
            start = f"| {site.replace('_', ' ')} | {h} | {own['rmse']:.3f} | "
            if "paired" in row:
                scores = row["paired"]["metrics"][h]
                stats = row["paired"]["paired_block_intervals"]["90"][h]
                low, high = stats["percent_improvement_95pct_ci"]
                text.append(start + f"{scores['official_rmse']:.3f} | {stats['percent_improvement']:+.2f}% "
                            f"| {low:+.2f}% to {high:+.2f}% | {own['mape']:.5f} / {scores['official_mape']:.5f} |")
            else:
                text.append(start + f"Pending | — | — | {own['mape']:.5f} / — |")
    text += ["", "Positive reductions favor Stage II. Block intervals condition on the fitted models "
             "and this test year. The aggregate resamples the same dates across reservoirs. The score file "
             "also includes seven-day sensitivity intervals. [Full results](summary.json)", ""]
    return "\n".join(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lock", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--forecasts", type=Path, required=True)
    p.add_argument("--receipts", type=Path, required=True)
    p.add_argument("--official-archive", nargs=3, metavar=("SITE", "ZIP", "SHA256"), action="append", default=[])
    p.add_argument("--official-dir", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = evaluate(args)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, content in (("summary.json", json.dumps(result, indent=2, allow_nan=False) + "\n"),
                              ("comparison.md", markdown(result))):
        temp = args.output / (filename + ".tmp")
        temp.write_text(content)
        temp.replace(args.output / filename)


if __name__ == "__main__":
    main()
