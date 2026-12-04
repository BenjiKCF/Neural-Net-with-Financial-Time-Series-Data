#!/usr/bin/env python3
"""Summarize a frozen five-seed experiment from run_reservoir_math.py receipts."""

import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from zipfile import ZipFile


# Horizon -> (RMSE, fractional MAPE). Huang et al., AAAI 2026, Table 1.
SOURCE = "https://arxiv.org/html/2601.08631v1"
PAPER = {
    "Almaden": {8: (7.990, .002), 72: (54.120, .015)},
    "Coyote": {8: (48.797, .002), 72: (449.944, .012)},
    "Lexington": {8: (251.957, .004), 72: (772.836, .014)},
    "Stevens_Creek": {8: (10.559, .002), 72: (76.939, .014)},
    "Vasona": {8: (5.129, .004), 72: (19.571, .021)},
}
SEEDS = [1010, 1011, 1012, 1013, 1014]
HOURS = [8, 72]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def metric(row, h):
    require(row["hours"] == h and row["origins"] == 1086, "Wrong origin count or horizon")
    require(all(math.isfinite(row[k]) and row[k] >= 0 for k in ("rmse", "mape", "mape_percent")),
            "Invalid recorded metric")
    require(math.isclose(row["mape_percent"], 100 * row["mape"], rel_tol=2e-6, abs_tol=1e-12),
            "Fractional and percentage MAPE disagree")
    return row


def seed_stats(values):
    return {
        "mean": statistics.fmean(values), "sample_sd": statistics.stdev(values),
        "min": min(values), "max": max(values),
    }


def relative_improvement(candidate, base):
    require(base > 0, "A positive reference error is required for percentage improvement")
    return 100 * (1 - candidate / base)


def compare_rounded_mape(value, printed):
    if value < printed - .0005:
        return "lower"
    if value > printed + .0005:
        return "higher"
    return "unresolved"


def comparison(candidate, reference):
    return "lower" if candidate < reference else ("higher" if candidate > reference else "equal")


def load_receipts(args, lock):
    lock_hash = digest(args.lock)
    require(set(lock["sites"]) == set(PAPER) and lock["seeds_for_test"] == SEEDS
            and lock["seed_for_selection"] == 1010, "Unexpected frozen site or seed roster")
    require(set(lock["weights"]) == set(lock["family_order"])
            and all(math.isfinite(w) and w >= 0 for w in lock["weights"].values())
            and math.isclose(sum(lock["weights"].values()), 1), "Invalid frozen weights")
    receipts, identities = {}, {}
    for seed in SEEDS:
        file = args.receipts / f"seed-{seed}.json"
        item = read(file)
        require(item["seed"] == seed and item["lock_sha256"] == lock_hash
                and set(item["sites"]) == set(PAPER), f"Wrong frozen receipt for seed {seed}")
        receipts[seed] = item["sites"]
        identities[seed] = digest(file)
        for site, row in item["sites"].items():
            require(valid_digest(row["targets_sha256"]) and valid_digest(row["sha256"]),
                    f"Missing pinned hashes for {site}, seed {seed}")
            require(row["targets_sha256"] == receipts[SEEDS[0]][site]["targets_sha256"],
                    f"Targets changed across seeds for {site}")
            require(row["persistence"] == receipts[SEEDS[0]][site]["persistence"],
                    f"Persistence changed across seeds for {site}")
            if args.forecasts:
                forecast = args.forecasts / f"{site}-{seed}.npz"
                require(digest(forecast) == row["sha256"], f"Forecast bytes changed: {forecast}")
            for h in HOURS:
                metric(row["metrics"][str(h)], h)
                metric(row["persistence"][str(h)], h)
    return receipts, identities


def matched_official(path, lock, receipts, forecasts, data_dir):
    if path.suffix == ".zip":
        with ZipFile(path) as archive:
            verification = archive.read("verified/verification.json")
            official = json.loads(verification)
            for name, recorded in official["published_files"].items():
                require(hashlib.sha256(archive.read("verified/" + name)).hexdigest() == recorded,
                        f"Archived official file changed: {name}")
            protocol = json.loads(archive.read("verified/protocol.json"))
            require(protocol["source_commit"] == "f306df4f186594dfedd2f856b2d8a67ab8e678c8",
                    "The official implementation revision differs")
            verification_hash = hashlib.sha256(verification).hexdigest()
    else:
        official = read(path)
        verification_hash = digest(path)
    b, hashes = official["budget"], official["paired"]
    site = b["reservoir"]
    require(official["verified"] is True and official["model"] == "official_m2fmoe"
            and site in PAPER and len(b["seeds"]) == 1 and b["seeds"][0] in SEEDS
            and official["test_origins"] == 1086, "Unexpected official verification record")
    seed = b["seeds"][0]
    local = receipts[seed][site]
    identity = lock["sites"][site]
    for split in ("train", "valid", "test"):
        require(hashes[split + "_origins"] == identity[split], "Official origin roster differs")
    require(hashes["data_archive"] == lock["archive_sha256"]
            and hashes["dataset_values"] == identity["values"]
            and hashes["scaler"] == identity["scaler"]
            and hashes["test_targets"] == local["targets_sha256"], "Official values/targets/scaler differ")
    results = {}
    for h in HOURS:
        candidate = local["metrics"][str(h)]
        base = metric(official["test"][f"{h}h"], h)
        results[str(h)] = {
            "candidate_rmse": candidate["rmse"], "official_rmse": base["rmse"],
            "rmse_improvement_pct": relative_improvement(candidate["rmse"], base["rmse"]),
            "candidate_mape": candidate["mape"], "official_mape": base["mape"],
        }
    pair = {"site": site, "seed": seed, "run_id": str(official["run_id"]),
            "verification_sha256": verification_hash, "epochs_official": b["epochs"],
            "metrics": results}
    if data_dir:
        import io

        import numpy as np

        from audit_reservoir_modal import BLOCKS, array_digest, check_coordinates, matrix, paired_intervals
        from financial_ts.hydrology_protocol import load_prepared

        require(forecasts is not None, "Bootstrapping official records also needs candidate --forecasts")
        if path.suffix == ".zip":
            with ZipFile(path) as archive:
                source = io.BytesIO(archive.read("verified/test_forecasts.npz"))
        else:
            file = path.with_name("test_forecasts.npz")
            require(digest(file) == official["published_files"][file.name], "Official forecast differs")
            source = file
        prepared = load_prepared(data_dir / (site + ".npz"))
        origins = prepared.test_origins
        require(prepared.metadata["reservoir"] == site
                and array_digest(origins, "<i8") == hashes["test_origins"], "Wrong bootstrap origin roster")
        coords = {"origins": origins, "timestamps": prepared.timestamps[origins]}
        _, scaled = prepared.windows("test")
        truth = matrix(scaled * np.float32(prepared.scaler_std) + np.float32(prepared.scaler_mean))
        require(array_digest(truth, "<f4") == local["targets_sha256"], "Bootstrap target hash differs")
        with np.load(source, allow_pickle=False) as off:
            check_coordinates(off, coords)
            off_pred = matrix(off["prediction"])
        with np.load(forecasts / f"{site}-{seed}.npz", allow_pickle=False) as cand:
            check_coordinates(cand, coords)
            pred = matrix(cand["prediction"])
        blocks = {str(block): paired_intervals(pred, off_pred, truth, block) for block in BLOCKS}
        for h in HOURS:
            reproduced = blocks[str(BLOCKS[0])][str(h)]
            for arm in ("candidate", "official"):
                field = arm + "_rmse"
                require(math.isclose(reproduced[field], results[str(h)][field], rel_tol=2e-6),
                        "Bootstrap input forecasts disagree with verified RMSE")
        pair["paired_block_intervals"] = blocks
    return pair


def build(args):
    lock = read(args.lock)
    receipts, identities = load_receipts(args, lock)
    cells = []
    for site, table in PAPER.items():
        for h in HOURS:
            scores = [receipts[s][site]["metrics"][str(h)] for s in SEEDS]
            rmse = seed_stats([score["rmse"] for score in scores])
            mape = seed_stats([score["mape"] for score in scores])
            published_rmse, published_mape = table[h]
            persistence = receipts[SEEDS[0]][site]["persistence"][str(h)]
            cells.append({
                "site": site, "hours": h, "rmse": rmse, "mape": mape,
                "paper_rmse": published_rmse, "paper_mape": published_mape,
                "rmse_ratio_to_paper": rmse["mean"] / published_rmse,
                "rmse_improvement_pct": relative_improvement(rmse["mean"], published_rmse),
                "rmse_vs_printed": comparison(rmse["mean"], published_rmse),
                "mape_vs_rounding_interval": compare_rounded_mape(mape["mean"], published_mape),
                "persistence_rmse": persistence["rmse"], "persistence_mape": persistence["mape"],
                "rmse_ratio_to_persistence": rmse["mean"] / persistence["rmse"],
            })
    summary = {}
    for h in HOURS:
        group = [c for c in cells if c["hours"] == h]
        geo = math.prod(c["rmse_ratio_to_paper"] for c in group) ** (1 / len(group))
        wins = sum(c["rmse_vs_printed"] == "lower" for c in group)
        summary[str(h)] = {
            "lower": wins, "equal": sum(c["rmse_vs_printed"] == "equal" for c in group),
            "higher": sum(c["rmse_vs_printed"] == "higher" for c in group),
            "geometric_mean_rmse_ratio_to_paper": geo,
            "geometric_mean_rmse_improvement_pct": 100 * (1 - geo),
            "geometric_mean_rmse_ratio_to_persistence": math.prod(
                c["rmse_ratio_to_persistence"] for c in group
            ) ** (1 / len(group)),
            "registered_criterion_met": wins >= 3 and geo < 1,
        }

    records = list(args.official_record)
    if args.official_dir:
        for site in PAPER:
            record = args.official_dir / f"{site}.json"
            if record.exists():
                verified_bundle = read(record)
                archive = args.official_dir / (site + ".zip")
                require(verified_bundle["reservoir"] == site and valid_digest(verified_bundle["archive_sha256"])
                        and verified_bundle["archive_sha256"] == digest(archive), "Hosted archive digest differs")
                records.append(archive)
    paired = [matched_official(p, lock, receipts, args.forecasts, args.data_dir) for p in records]
    require(len({(p["site"], p["seed"]) for p in paired}) == len(paired), "Duplicate official seed")
    audit = None
    if args.paired_audit:
        audit = read(args.paired_audit)
        a = receipts[1010]["Almaden"]
        require(audit["reservoir"] == "Almaden" and audit["model_seed_official"] == 1010
                and audit["origins"] == 1086 and audit["candidate_forecasts_sha256"] == a["sha256"]
                and audit["test_targets_sha256_f32"] == a["targets_sha256"]
                and audit["test_origins_sha256_i64"] == lock["sites"]["Almaden"]["test"]
                and audit["primary_block_origins"] == 90 and audit["sensitivity_block_origins"] == 21
                and audit["replicates"] == 10000 and set(audit["block_results"]) == {"90", "21"},
                "Paired audit does not identify the registered candidate and targets")
        for h in HOURS:
            for b in ("90", "21"):
                entry = audit["block_results"][b][str(h)]
                require(math.isclose(entry["candidate_rmse"], a["metrics"][str(h)]["rmse"], rel_tol=1e-9),
                        "Candidate score differs in paired audit")
            for official in paired:
                if (official["site"], official["seed"]) == ("Almaden", 1010):
                    require(math.isclose(entry["official_rmse"], official["metrics"][str(h)]["official_rmse"],
                                         rel_tol=2e-6), "Paired official score differs")
    return {
        "paper_source": SOURCE, "lock_sha256": digest(args.lock), "selection_seed": 1010,
        "model_seeds": SEEDS, "seed_receipt_sha256": identities, "weights": lock["weights"],
        "seed_summary": "arithmetic mean and sample standard deviation of individually scored fits",
        "origins_per_site": 1086, "forecast_digests_checked": args.forecasts is not None,
        "paper_mape_half_unit": .0005, "cells": cells, "by_horizon": summary,
        "registered_paper_criterion_met": all(v["registered_criterion_met"] for v in summary.values()),
        "official_seed_pairs": paired, "paired_almaden_audit": audit,
    }


def markdown(result):
    decision = "met" if result["registered_paper_criterion_met"] else "did not meet"
    lines = ["# MIRA on the M²FMoE reservoir benchmark", "",
             f"The frozen recipe **{decision}** the registered published-table criterion. "
             "Each horizon requires lower RMSE at three or more sites and a cross-site "
             "geometric mean RMSE ratio below one.", ""]
    for h in HOURS:
        item = result["by_horizon"][str(h)]
        lines.append(f"- **{h} hours** · Lower RMSE on {item['lower']}/5 reservoirs, "
                     f"geometric mean MIRA/paper ratio {item['geometric_mean_rmse_ratio_to_paper']:.4f}. "
                     f"The corresponding MIRA/persistence ratio was {item['geometric_mean_rmse_ratio_to_persistence']:.4f}.")
    lines += ["", "The five-seed arithmetic mean and sample standard deviation describe changes "
              "across fits on the same test origins. Each site contributed 1,086 forecast origins. "
              "Positive RMSE improvement means a smaller error than the paper's printed mean.", "",
              "| Reservoir | Hours | MIRA RMSE, mean ± SD | Paper RMSE | Improvement | Persistence RMSE "
              "| MIRA MAPE | Paper MAPE | MAPE comparison |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for c in result["cells"]:
        lines.append(f"| {c['site'].replace('_', ' ')} | {c['hours']} | {c['rmse']['mean']:.3f} ± "
                     f"{c['rmse']['sample_sd']:.3f} | {c['paper_rmse']:.3f} | {c['rmse_improvement_pct']:+.2f}% "
                     f"| {c['persistence_rmse']:.3f} | {c['mape']['mean']:.5f} | {c['paper_mape']:.3f} "
                     f"| {c['mape_vs_rounding_interval']} |")
    lines += ["", "MAPE is a fraction with denominator observed storage plus one. An unresolved comparison "
              "falls within half a unit of the paper’s last printed decimal. Original model seeds and "
              "training-window draws were unpublished. This experiment uses the reconstructed training "
              "rosters and a different fitting budget. [Huang et al., Table 1](" + SOURCE + ")"]
    if result["official_seed_pairs"]:
        lines += ["", "## Matched official-code results", "",
                  "Both arms used matching test origins and targets. The fitting budgets differ.", "",
                  "| Reservoir | Seed | Hours | MIRA RMSE | Official RMSE | Improvement | 30-day block 95% interval |",
                  "|---|---:|---:|---:|---:|---:|---|"]
        for pair in result["official_seed_pairs"]:
            for h, scores in pair["metrics"].items():
                interval = "—"
                if "paired_block_intervals" in pair:
                    low, high = pair["paired_block_intervals"]["90"][h]["percent_improvement_95pct_ci"]
                    interval = f"{low:+.2f}% to {high:+.2f}%"
                lines.append(f"| {pair['site'].replace('_', ' ')} | {pair['seed']} | {h} | "
                             f"{scores['candidate_rmse']:.3f} | {scores['official_rmse']:.3f} | "
                             f"{scores['rmse_improvement_pct']:+.2f}% | {interval} |")
    if result["paired_almaden_audit"]:
        lines += ["", "## Paired uncertainty on Almaden", "",
                  "The 95% circular-block bootstrap intervals condition on this test year and both seed-1010 fits. "
                  "The primary resampling uses 30-day blocks, with 7-day blocks as a sensitivity check.", ""]
        blocks = result["paired_almaden_audit"]["block_results"]
        for h in HOURS:
            primary, sensitivity = blocks["90"][str(h)], blocks["21"][str(h)]
            a, b = primary["percent_improvement_95pct_ci"]
            c, d = sensitivity["percent_improvement_95pct_ci"]
            lines.append(f"- **{h} hours** · RMSE improvement {primary['percent_improvement']:+.2f}% "
                         f"(30-day 95% interval {a:+.2f}% to {b:+.2f}%, "
                         f"7-day interval {c:+.2f}% to {d:+.2f}%).")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--forecasts", type=Path)
    parser.add_argument("--official-record", type=Path, action="append", default=[],
                        help="Verified official ZIP or extracted verification.json; repeat per seed/site")
    parser.add_argument("--official-dir", type=Path, help="Directory of completed site.json/site.zip receipt pairs")
    parser.add_argument("--data-dir", type=Path, help="Prepared site NPZs for paired official block intervals")
    parser.add_argument("--paired-audit", type=Path)
    args = parser.parse_args()
    result = build(args)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (args.output / "comparison.md").write_text(markdown(result))


if __name__ == "__main__":
    main()
