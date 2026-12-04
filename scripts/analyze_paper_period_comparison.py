"""Paired uncertainty, diagnostics and figure for the completed F1 comparison."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from financial_ts.paper_financial_experiment import (
    file_sha256,
    read_json,
    summarize_study,
    write_json,
)

LABELS = {
    "linear_anchor": "Linear anchor",
    "mira_mixer": "MIRA Mixer",
    "mira_linear_moe": "MIRA Linear MoE",
    "mira_innovation": "MIRA Innovation Router",
    "mira_innovation_mean": "Router: mean detrending",
    "mira_innovation_static": "Router: static gates",
    "mira_innovation_normalized": "Router: normalized values",
    "stockmamba_inspired": "StockMamba-inspired control",
}


def paired_intervals(differences, *, block, draws, seed):
    """Time resampling preserves paired model/date comparisons after seed averaging.

    differences is [contrast, seed, chronological date]. Calendar positions are
    never removed or shuffled independently; each draw uses contiguous blocks.
    The five fitted seed identities are fixed, not independently bootstrapped.
    """
    differences = np.asarray(differences, dtype=np.float64)
    if (differences.ndim != 3 or not np.isfinite(differences).all()
            or min(differences.shape) < 1 or not 1 <= block <= differences.shape[-1]
            or draws < 100):
        raise ValueError("Finite paired contrast/seed/date arrays and valid budget required")
    comparisons, seeds, dates = differences.shape
    estimate = differences.mean(axis=(1, 2))
    averaged = differences.mean(axis=1)
    samples = np.empty((draws, comparisons))
    rng = np.random.default_rng(seed)
    for draw in range(draws):
        starts = rng.integers(0, dates, size=(dates + block - 1) // block)
        chosen_dates = ((starts[:, None] + np.arange(block)) % dates).ravel()[:dates]
        samples[draw] = averaged[:, chosen_dates].mean(axis=1)
    standard_error = samples.std(axis=0, ddof=1)
    supported = standard_error > 0
    standardized = np.zeros_like(samples)
    standardized[:, supported] = (
        samples[:, supported] - estimate[supported]
    ) / standard_error[supported]
    critical = float(np.quantile(np.abs(standardized).max(axis=1), 0.95))
    return {
        "block_sessions": block, "draws": draws, "seed": seed,
        "paired_seeds": seeds, "dates": dates, "simultaneous_critical_value": critical,
        "conditioning": "Fixed five fitted seeds; paired temporal uncertainty only",
        "contrasts": [{
            "mean_difference": float(estimate[index]),
            "bootstrap_standard_error": float(standard_error[index]),
            "pointwise_percentile_95": np.quantile(samples[:, index], [0.025, 0.975]).tolist(),
            "simultaneous_95": [float(estimate[index] - critical * standard_error[index]),
                                float(estimate[index] + critical * standard_error[index])],
        } for index in range(comparisons)],
    }


def load_daily(study, model, seeds):
    rows, identity = [], None
    for seed in seeds:
        with np.load(study / "test" / f"{model}_seed{seed}" / "forecasts.npz",
                     allow_pickle=False) as arrays:
            dates = arrays["group_dates"]
            if identity is not None and not np.array_equal(dates, identity):
                raise ValueError("Seed dates differ")
            identity = dates.copy()
            rows.append(arrays["daily_rank_ic"].copy())
    return np.stack(rows), identity


def analyze(study, destination, config_path):
    study, destination = Path(study), Path(destination)
    config = read_json(config_path)
    if not (study / "summary.json").is_file() or not (study / "test_release.json").is_file():
        raise ValueError("Analysis requires the complete frozen test roster")
    summary = read_json(study / "summary.json")
    if summary["status"] != "historical_test_complete":
        raise ValueError("Analysis requires the complete frozen test roster")
    release = read_json(study / "test_release.json")
    analysis_registration = read_json(study / "analysis-registration.json")
    if (analysis_registration["config_sha256"] != file_sha256(config_path)
            or analysis_registration["analysis_source_sha256"] != file_sha256(__file__)
            or analysis_registration["test_release_exists"] is not False):
        raise ValueError("Analysis configuration or source differs from its pre-test registration")
    declared = datetime.fromisoformat(analysis_registration["created_utc"])
    released = datetime.fromisoformat(release["released_utc"])
    if (declared.tzinfo is None or released.tzinfo is None or declared >= released
            or config["declared_before_test_release_utc"] != analysis_registration["created_utc"]):
        raise ValueError("Uncertainty design was not declared before test release")
    registration = read_json(study / "registration.json")
    if (config["study_id"] != summary["study_id"]
            or config["study_id"] != registration["config"]["study_id"]
            or config["candidate"] != "mira_innovation"
            or len(config["comparators"]) != 7
            or set(config["comparators"]) != set(registration["config"]["models"]) - {
                config["candidate"]}):
        raise ValueError("Analysis contrast roster differs from the registered study")
    seeds = registration["config"]["seeds"]
    for name in registration["config"]["models"]:
        for seed in seeds:
            if not (study / "test" / f"{name}_seed{seed}" / "manifest.json").is_file():
                raise ValueError("Analysis requires the complete frozen test roster")
    # Only now may the independent verifier open forecasts and recompute scores.
    summary = summarize_study(study)
    candidate, dates = load_daily(study, config["candidate"], seeds)
    differences = []
    for comparator in config["comparators"]:
        other, other_dates = load_daily(study, comparator, seeds)
        if not np.array_equal(dates, other_dates):
            raise ValueError("Paired model dates differ")
        differences.append(candidate - other)
    uncertainty = {}
    specification = config["bootstrap"]
    for block in (specification["primary_block_sessions"],
                  specification["sensitivity_block_sessions"]):
        result = paired_intervals(differences, block=block, draws=specification["draws"],
                                  seed=specification["seed"])
        for comparator, record in zip(config["comparators"], result["contrasts"], strict=True):
            record["candidate"] = config["candidate"]
            record["comparator"] = comparator
        uncertainty[str(block)] = result
    diagnostics = {}
    for record in summary["models"]:
        name = record["model"]
        values = [read_json(study / "fits" / f"{name}_seed{seed}" / "receipt.json")[
            "innovation_diagnostics"] for seed in seeds]
        if values[0] is not None:
            diagnostics[name] = values
    output = {
        "study_id": summary["study_id"], "config": config,
        "config_sha256": file_sha256(config_path),
        "analysis_registration_sha256": file_sha256(study / "analysis-registration.json"),
        "test_release_sha256": file_sha256(study / "test_release.json"),
        "uncertainty": uncertainty, "validation_branch_diagnostics": diagnostics,
    }
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "paired-analysis.json", output)
    render_figure(summary, destination)
    render_report(summary, output, registration, destination)
    return output


def render_figure(summary, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = summary["models"]
    positions = np.arange(len(records))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), sharey=True,
                             gridspec_kw={"wspace": 0.12})
    colors = ["#167a9c" if row["model"] == "mira_innovation" else
              "#cf7040" if row["model"] == "stockmamba_inspired" else "#617589"
              for row in records]
    for axis, split, title in zip(axes, ("validation", "test"),
                                  ("Validation: Q2 2020", "Historical test: Jul 2020–Dec 2022"),
                                  strict=True):
        means = [row[split]["rank_ic"]["mean"] for row in records]
        deviations = [row[split]["rank_ic"]["sd_ddof1"] for row in records]
        axis.barh(positions, means, height=0.58, color=colors, alpha=0.85)
        axis.errorbar(means, positions, xerr=deviations, fmt="none", ecolor="#243647",
                       capsize=3, linewidth=1)
        for index, row in enumerate(records):
            values = row[split]["rank_ic"]["seed_values"]
            axis.scatter(values, positions[index] + np.linspace(-.17, .17, len(values)),
                         s=18, color="#172c3b", zorder=3)
        axis.axvline(0, color="#9aa8b2", linewidth=.8)
        axis.set_title(title, fontsize=12, loc="left", pad=13)
        axis.set_xlabel("Mean daily Rank IC", fontsize=10)
        axis.grid(axis="x", color="#dbe3e8", linewidth=.6)
        axis.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            axis.spines[spine].set_visible(False)
    axes[0].set_yticks(positions, [LABELS[row["model"]] for row in records], fontsize=10)
    axes[0].invert_yaxis()
    fig.suptitle("MIRA: matched paper-period architecture comparison", x=.02, ha="left",
                  fontsize=16, fontweight="bold")
    fig.text(.02, .91, "CSI300 · 221 factors · 8 sessions · t+1→t+5 return · 8 models × 5 seeds",
             fontsize=10, color="#455866")
    fig.text(.02, .035, "Order fixed by validation. Dots show paired seeds; bars show means ± sample SD.\n"
             "Common five-epoch compact-model screen; StockMamba-inspired is an independent adaptation.",
             fontsize=9, color="#455866")
    fig.subplots_adjust(left=.25, right=.98, top=.83, bottom=.17)
    fig.savefig(destination / "comparison.png", dpi=180, facecolor="white")
    fig.savefig(destination / "comparison.svg", facecolor="white")
    plt.close(fig)


def render_report(summary, analysis, registration, destination):
    lines = [
        "# F1: paper-period architecture comparison", "",
        "All 40 registered fits are complete. Each used the same historical CSI300 membership, "
        "native 221-factor inputs, eight-session history, five full training epochs and one of "
        "seeds 0–4. Checkpoints were selected using validation RankIC; all eight arms were frozen "
        "before historical-test release. The ranking below remains ordered by validation.", "",
        "![Paired model comparison](comparison.png)", "",
        "| Model | Parameters | Validation RankIC, mean ± SD | Test IC, mean ± SD | Test RankIC, mean ± SD |",
        "|---|---:|---:|---:|---:|",
    ]
    def value(record, split, metric):
        cell = record[split][metric]
        return f"{cell['mean']:.6f} ± {cell['sd_ddof1']:.6f}"
    for row in summary["models"]:
        lines.append(f"| {LABELS[row['model']]} | {row['parameters']:,} | "
                     f"{value(row, 'validation', 'rank_ic')} | {value(row, 'test', 'ic')} | "
                     f"{value(row, 'test', 'rank_ic')} |")
    lines += ["", f"**Validation-selected arm:** {LABELS[summary['validation_winner']]}. "
              "SD is across five seeds sharing one historical panel; it is not an independent-time "
              "confidence interval.", "", "## Exact temporal and target contract", "",
              "Nominal training: 2008-01-01–2020-03-31. Validation: 2020-04-01–2020-06-30. "
              "Test: 2020-07-01–2022-12-31. With actual observed sessions and target-contained "
              "boundaries, eligible decision dates end on 2020-03-24, 2020-06-19 and 2022-12-23 "
              "respectively. Historical input context can precede a partition.", "",
              "The explicit public-MASTER target is close(t+5)/close(t+1)−1, four close intervals. "
              "The StockMamba article does not print its exact label formula. This choice, the "
              "public provider, the compact model capacity, and the shared optimizer/loss make "
              "this a matched independent experiment rather than an exact published-paper reproduction.", "",
              "| Partition | Eligible dates | Inference endpoints |", "|---|---:|---:|"]
    for name, record in registration["split_counts"].items():
        lines.append(f"| {name} | {record['groups']:,} | {record['rows']:,} |")
    lines += ["", "All stocks remain in the forward/inference panels. Training loss alone removes "
              "nonfinite labels and both 2.5% tails and uses sample-SD cross-sectional normalization. "
              "Inference does not trim tails. Missing bars keep their session positions. The "
              "source/scaler/input hashes and complete fit and forecast artifacts are retained.", "",
              "## Paired temporal uncertainty", "",
              "The following differences are Innovation Router minus each registered comparator. "
              "A positive number favors the router. Intervals average the fixed five fitted seeds, "
              "then resample paired contiguous 20-session circular blocks; the simultaneous interval covers all seven "
              "contrasts using the bootstrap maximum standardized deviation. A 60-session "
              "sensitivity is retained in paired-analysis.json. These are approximate exploratory "
              "intervals conditional on these fitted models and the historical panel. They do not "
              "include additional training-seed uncertainty; that variation is shown separately in the score table.", "",
              "| Comparator | Mean test RankIC difference | Simultaneous 95% interval |",
              "|---|---:|---:|"]
    for row in analysis["uncertainty"]["20"]["contrasts"]:
        low, high = row["simultaneous_95"]
        lines.append(f"| {LABELS[row['comparator']]} | {row['mean_difference']:+.6f} | "
                     f"[{low:+.6f}, {high:+.6f}] |")
    lines += ["", "## Does the correction contribute?", "",
              "These diagnostics use only the selected validation checkpoints. The anchor output "
              "inside a jointly trained router is a counterfactual branch removal, not the separate "
              "refitted linear-anchor control in the main table.", "",
              "| Router arm | Mean correction/anchor RMS | Mean branch-removal RankIC increment |",
              "|---|---:|---:|"]
    for name, rows in analysis["validation_branch_diagnostics"].items():
        amplitude = np.mean([row["correction_to_anchor_rms"] for row in rows])
        increment = np.mean([row["incremental_rank_ic_of_correction"] for row in rows])
        lines.append(f"| {LABELS[name]} | {amplitude:.6f} | {increment:+.6f} |")
    lines += ["", "## Interpretation limits", "",
              "Five equal-budget passes do not establish convergence under each architecture's "
              "best learning rate. The independent StockMamba-inspired arm has 16 hidden units, "
              "one block, no dropout and common MSE, rather than the paper's 256-unit/RPL recipe. "
              "No inference about superiority over the published StockMamba model follows.", "",
              "The innovation correction has an exact-arithmetic affine null response in the "
              "normalized input space. Classical polynomial-annihilating filters share that property. "
              "Novelty remains a hypothesis about the particular conditional residual mechanism, "
              "and benefit must survive the direct ablations and further matched controls. This "
              "historical experiment does not close account-level corporate-action reconciliation "
              "or prospective arrival-record validation.", "",
              "Sources and reconstruction details: [paper protocols](../../../docs/paper-comparison-protocols.md), "
              "[mechanism](../../../docs/innovation-router.md), "
              "[critical prior-art review](../../../docs/innovation-prior-art-review.md).", ""]
    (destination / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", default="runs/paper-financial-F1")
    parser.add_argument("--output", default="reports/paper_period_financial/20261204")
    parser.add_argument("--config", default="configs/paper_financial_F1_analysis.json")
    args = parser.parse_args()
    analyze(args.study, args.output, args.config)


if __name__ == "__main__":
    main()
