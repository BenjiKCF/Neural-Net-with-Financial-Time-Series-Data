"""Render MIRA's study-separated result tables and figures from frozen evidence.

Only report files are written. The renderer checks every included study's
manifest, selection lock and validation aggregates before using its numbers.
It does not replace the independent model/evidence verifiers or rerun training.
Run from any directory: python scripts/render_results_overview.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PART4 = Path("reports/part4/full_20261130")
TRAINING_AUDIT = Path("reports/part4/training_receipt_audit.json")
CROSS_STUDY = Path("reports/hyperparameter_search/stage2_comparison_audit.json")
HPO_STUDIES = (
    ("Stage 2: 48-trial search", Path("reports/hyperparameter_search/stage2_20261130")),
    ("Initial 24-trial search", Path("reports/hyperparameter_search/cpu_20261129")),
)
NAMES = {
    "mixer_adamw_matched": "Mixer · matched AdamW",
    "looped_mixer": "Looped Mixer · 3 passes",
    "mixer_muon": "Mixer · Muon + AdamW",
    "mixer_rank_01": "Mixer · ranking 0.1",
    "mixer_moe": "Mixer–MoE hybrid",
    "mixer_multihorizon": "Mixer · 1/5/10-day heads",
    "mixer_rank_03": "Mixer · ranking 0.3",
    "combined": "Combined · loop/MoE/rank/heads",
    "transformer": "Transformer",
}
ARCHITECTURES = {
    "multiscale_residual_mixer": "Multiscale Residual Mixer",
    "regime_linear_moe": "Regime Linear MoE",
    "transformer": "Transformer",
}


def read_json(path: Path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def markdown_table(headers, rows, numeric=()):
    result = ["| " + " | ".join(headers) + " |"]
    result.append("| " + " | ".join("---:" if i in numeric else "---"
                                      for i in range(len(headers))) + " |")
    result.extend("| " + " | ".join(str(item) for item in row) + " |" for row in rows)
    return "\n".join(result)


def number(value, digits=6):
    return "—" if value is None else f"{value:.{digits}f}"


def rmse_gain(metrics):
    """Positive means lower RMSE than this study/horizon's zero-return baseline."""
    return 100.0 * (1.0 - metrics["rmse"] / metrics["zero_return_rmse"])


def period(result):
    return "–".join(result["test_period"])


def verify_manifest(base: Path):
    manifest = read_json(base / "manifest.json")
    for name, record in manifest["files"].items():
        file = (ROOT / base / name).resolve()
        if not file.is_relative_to((ROOT / base).resolve()):
            raise ValueError(f"Manifest path escapes study: {name}")
        if file.stat().st_size != record["bytes"] or digest(file) != record["sha256"]:
            raise ValueError(f"Frozen evidence does not match manifest: {file}")
    return manifest


def close(actual, expected, label):
    if not math.isclose(actual, expected, rel_tol=1e-8, abs_tol=5e-10):
        raise ValueError(f"Inconsistent {label}: {actual!r} != {expected!r}")


def load_study(base: Path, part4=False):
    manifest = verify_manifest(base)
    result = read_json(base / "result.json")
    protocol = read_json(base / "protocol.json")
    lock = read_json(base / "selection_lock.json")
    if result["status"] != "completed" or lock["selected"] != result["selected"]:
        raise ValueError(f"Study incomplete or selection changed: {base}")
    if digest(ROOT / base / "selection_lock.json") != result["selection_lock_sha256"]:
        raise ValueError(f"Selection-lock hash changed: {base}")
    if manifest["protocol_sha256"] != protocol["identity_sha256"]:
        raise ValueError(f"Protocol identity mismatch: {base}")
    file = "validation_fits.csv" if part4 else "confirmation.csv"
    with (ROOT / base / file).open(encoding="utf-8", newline="") as handle:
        fits = list(csv.DictReader(handle))
    key = "arm" if part4 else "candidate"
    sd_key = "std_fold_seed_rank_ic" if part4 else "std_across_fold_seeds"
    params_key = "parameters" if part4 else "parameter_count"
    for row in result["validation_ranking"]:
        selected_fits = [fit for fit in fits if fit[key] == row[key]]
        if len(selected_fits) != row["fits"]:
            raise ValueError(f"Unexpected validation fit count: {row[key]}")
        values = [float(fit["rank_ic"]) for fit in selected_fits]
        close(statistics.mean(values), row["mean_validation_rank_ic"], "validation mean")
        close(statistics.pstdev(values), row[sd_key], "validation SD")
        close(statistics.mean(float(fit["rmse"]) for fit in selected_fits),
              row["mean_validation_rmse"], "validation RMSE")
        if {int(fit[params_key]) for fit in selected_fits} != {row["parameter_count"]}:
            raise ValueError(f"Inconsistent parameter counts: {row[key]}")
    if result["validation_ranking"][0][key] != result["selected"]:
        raise ValueError(f"Selected model is not validation leader: {base}")
    return {"base": base.as_posix(), "result": result, "protocol": protocol,
            "manifest": manifest, "fits": fits}


def sources(study, prefix="../"):
    base = prefix + study["base"]
    fit_file = "validation_fits.csv" if study["base"] == PART4.as_posix() else "confirmation.csv"
    links = [("Result", "result.json"), ("Protocol", "protocol.json"),
             ("Selection lock", "selection_lock.json"), ("Validation fits", fit_file),
             ("Manifest", "manifest.json")]
    return " · ".join(f"[{label}]({base}/{file})" for label, file in links)


def part4_scorecard(study):
    result = study["result"]
    rows = []
    for rank in result["validation_ranking"]:
        arm = rank["arm"]
        test = result["test"][arm]
        name = NAMES[arm]
        if arm == result["selected"]:
            name = f"**{name}†**"
        rows.append((name, f"{rank['parameter_count']:,}",
                     f"{rank['mean_validation_rank_ic']:.6f} ± {rank['std_fold_seed_rank_ic']:.6f}",
                     number(test["rank_ic"]), number(test["rmse"]),
                     f"{rmse_gain(test):+.3f}%"))
    return markdown_table(
        ["Variant", "Parameters", "Validation Rank IC, mean ± SD ↑",
         "Test Rank IC ↑", "Test RMSE ↓", "RMSE gain vs zero ↑"], rows, range(1, 6))


def hpo_name(study, candidate):
    if candidate == "zero_return":
        return "Zero-return forecast"
    config = study["shortlist"]["candidates"][candidate]
    name = ARCHITECTURES.get(config["architecture"], config["architecture"])
    suffix = "selected" if candidate == study["result"]["selected"] else "control"
    if candidate not in {study["result"]["selected"], "incumbent"}:
        suffix = candidate
    return f"{name} ({suffix})"


def hpo_test_table(study, full=False):
    result = study["result"]
    ranks = {row["candidate"]: row for row in result["validation_ranking"]}
    rows = []
    for candidate, test in result["test"].items():
        rank = ranks.get(candidate)
        if full:
            rows.append((hpo_name(study, candidate), number(test["ic"]),
                         number(test["rank_ic"]), number(test["rank_ic_ir"]),
                         number(test["rmse"]), number(test["mae"]),
                         "—" if candidate == "zero_return" else f"{rmse_gain(test):+.3f}%"))
        else:
            validation = (f"{rank['mean_validation_rank_ic']:.6f} ± "
                          f"{rank['std_across_fold_seeds']:.6f}") if rank else "—"
            rows.append((hpo_name(study, candidate),
                         f"{rank['parameter_count']:,}" if rank else "0",
                         validation, number(test["rank_ic"]), number(test["rmse"]),
                         "—" if candidate == "zero_return" else f"{rmse_gain(test):+.3f}%"))
    headers = (["Forecast", "Test IC ↑", "Test Rank IC ↑", "Daily Rank IC / SD ↑",
                "RMSE ↓", "MAE ↓", "RMSE gain vs zero ↑"] if full else
               ["Forecast", "Parameters", "Validation Rank IC, mean ± SD ↑",
                "Test Rank IC ↑", "Test RMSE ↓", "RMSE gain vs zero ↑"])
    return markdown_table(headers, rows, range(1, len(headers)))


def hpo_details(study):
    result, config = study["result"], study["config"]
    selected = result["test"][result["selected"]]
    interval = result["rank_ic_difference_block_bootstrap"]
    rows = []
    for rank in result["validation_ranking"]:
        candidate = rank["candidate"]
        candidate_config = study["shortlist"]["candidates"][candidate]
        rows.append((f"`{candidate}`", ARCHITECTURES[candidate_config["architecture"]],
                     f"{rank['parameter_count']:,}",
                     f"{rank['mean_validation_rank_ic']:.6f} ± {rank['std_across_fold_seeds']:.6f}",
                     number(rank["mean_validation_rmse"]), rank["fits"]))
    budget = (f"{config['n_trials']} trials; {config['max_epochs']}-epoch screening; "
              f"{config['confirmation_epochs']}-epoch confirmation, "
              f"{config['validation_folds']} folds × {len(config['confirmation_seeds'])} seeds. "
              f"{len(study['fits'])} confirmation fits. "
              f"Trial outcomes: {study['shortlist']['trial_states']['COMPLETE']} complete, "
              f"{study['shortlist']['trial_states']['PRUNED']} pruned.")
    cfg = result["best_config"]
    recipe = markdown_table(["Selected recipe", "Value"], [
        ("Candidate / architecture", f"`{result['selected']}` / `{cfg['architecture']}`"),
        ("Width / configured depth / lookback", f"{cfg['d_model']} / {cfg['num_layers']} / {cfg['sequence_length']}"),
        ("Active architecture", "3 linear experts; configured depth counts hidden gate layers"
         if cfg["architecture"] == "regime_linear_moe" else "Configured depth counts unique Mixer blocks"),
        ("Optimizer / loss", f"`{cfg['optimizer']}` / `{cfg['loss']}`"),
        ("AdamW or RAdam learning rate", f"{cfg['lr']:.10f}"),
        *(([("Muon learning rate", f"{cfg['muon_lr']:.10f}")]) if cfg["optimizer"] == "muon" else []),
        ("Optimizer betas / Huber delta (standardized target)",
         f"({cfg['beta1']}, {cfg['beta2']}) / {cfg['huber_delta']:.8f}"),
        ("Batch size / dropout / weight decay", f"{cfg['batch_size']} / {cfg['dropout']:.4g} / {cfg['weight_decay']:.8g}"),
        ("Schedule / gradient clipping", f"`{cfg['schedule']}` / {cfg['grad_clip']}"),
    ])
    return "\n\n".join([
        f"## {study['title']}", budget,
        f"Test: **{period(result)}**, {selected['rank_ic_days']} sessions; "
        f"{selected['evaluated_count']:,} observed labels from {selected['prediction_count']:,} forecasts "
        f"({selected['unavailable_label_count']} unavailable labels). "
        f"Test forecasts average the {len(config['confirmation_seeds'])} final-fold seeds. "
        "One-day targets use the original two-session boundary purge and sample batching. "
        "The Transformer shares confirmation epochs, folds and seeds. Candidate batch sizes "
        "and optimization settings can differ, so this is not an optimizer-step-matched ablation.",
        "### Validation confirmation",
        markdown_table(["Candidate", "Architecture", "Parameters", "Rank IC, mean ± SD ↑",
                        "Mean RMSE ↓", "Fits"], rows, range(2, 6)),
        "Validation selects the candidate and checkpoint. Only the selected candidate and the "
        "Transformer control receive historical test evaluation; an absent finalist test metric is not zero. "
        "SD describes the population variation across individual fold/seed fits, not a confidence interval. "
        "The shared dates and overlapping training periods mean these fits are not independent market samples.",
        "### Historical test", hpo_test_table(study, full=True),
        "The daily Rank IC / SD column is the stored, unannualized daily information ratio. "
        "It is neither a portfolio Sharpe ratio nor a confidence bound.",
        f"Selected minus Transformer paired daily Rank IC: **{interval['mean_difference']:+.6f}**, "
        f"exploratory 95% interval **[{interval['lower_95']:+.6f}, {interval['upper_95']:+.6f}]** "
        f"({interval['days']} dates, {interval['block_sessions']}-session circular blocks, "
        f"{interval['draws']:,} draws, seed {interval['seed']}). "
        "This interval does not account for prior historical reuse or repeated searches.",
        "### Selected configuration", recipe,
        sources(study) + f" · [Numerical audit](../{study['base']}/audit.json) "
        f"· [Full recipe](../{study['base']}/best_config.json)",
    ])


def read_cross_study():
    if not (ROOT / CROSS_STUDY).exists():
        return None
    comparison = read_json(CROSS_STUDY)
    if comparison["direction"] != "right_minus_left":
        raise ValueError("Unexpected cross-study comparison direction")
    for side in ("left", "right"):
        source = comparison[side]
        base = ROOT / source["evidence_directory"]
        for name, expected in source["input_sha256"].items():
            if digest(base / name) != expected:
                raise ValueError(f"Cross-study source hash changed: {base / name}")
    if not all(comparison["alignment"][key] for key in
               ("identical_ordered_endpoints", "identical_labels_including_missing")):
        raise ValueError("Cross-study comparison is not on identical endpoints and labels")
    close(comparison["right"]["rank_ic"] - comparison["left"]["rank_ic"],
          comparison["rank_ic_difference_block_bootstrap"]["mean_difference"],
          "cross-study Rank IC difference")
    return comparison


def cross_study_text(comparison, prefix="../", compact=False):
    interval = comparison["rank_ic_difference_block_bootstrap"]
    alignment = comparison["alignment"]
    conclusion = (
        f"On the same {alignment['prediction_count']:,} forecast endpoints and "
        f"{alignment['evaluated_count']:,} observed labels, Stage 2's selected MoE has "
        f"**{interval['mean_difference']:+.6f} higher test Rank IC** and "
        f"**{comparison['right_rmse_reduction_vs_left_pct']:.3f}% lower RMSE** than the "
        f"initial search's selected Mixer. The post-hoc paired 95% Rank IC interval "
        f"**[{interval['lower_95']:+.6f}, {interval['upper_95']:+.6f}] includes zero**. "
        "Confirmation changed from six epochs/three seeds to twelve epochs/five seeds; "
        "the difference does not isolate an architecture or optimizer gain.")
    source = f"[Same-endpoint comparison audit]({prefix}{CROSS_STUDY.as_posix()})"
    if compact:
        return conclusion + " " + source
    return "\n\n".join([
        "## Descriptive progress between the two HPO studies", conclusion,
        f"The separate comparison uses {interval['block_sessions']}-session circular date blocks, "
        f"{interval['draws']:,} draws and seed {interval['seed']}. It was calculated after both "
        "studies completed, is unadjusted for prior searches or historical reuse, and does not "
        "change either study's validation selection. This is evidence of an observed "
        "forecast difference with unresolved uncertainty, not proof of superiority.", source])


def study_index(part4, hpos, prefix="../"):
    rows = []
    for study in hpos:
        cfg, result = study["config"], study["result"]
        rows.append((f"[{study['title']}]({prefix}{study['base']}/MODEL_CARD.md)",
                     f"{cfg['n_trials']} trials; {len(study['fits'])} confirmation fits",
                     f"{cfg['confirmation_epochs']} epochs · {len(cfg['confirmation_seeds'])} seeds",
                     period(result), hpo_name(study, result["selected"])))
    cfg, result = part4["protocol"]["config"], part4["result"]
    rows.append((f"[Part 4 matched ablations]({prefix}docs/part4-full-results.md)",
                 f"9 variants; {result['total_fits']} fits", f"{cfg['epochs']} epochs · {len(cfg['seeds'])} seeds",
                 period(result), NAMES[result["selected"]]))
    return markdown_table(["Study", "Search / confirmation", "Per-fit confirmation budget",
                           "Historical test signals", "Validation selection"], rows)


def render_part4_details(study, audit):
    result, protocol, fits = study["result"], study["protocol"], study["fits"]
    cfg = protocol["config"]
    ranked = result["validation_ranking"]
    selected = result["test"][result["selected"]]
    rank_leader = max(result["test"], key=lambda arm: result["test"][arm]["rank_ic"])
    rmse_leader = min(result["test"], key=lambda arm: result["test"][arm]["rmse"])
    rows = [(row["id"], "–".join(row["segments"]["train"]),
             "–".join(row["segments"]["valid"]), row["purge_sessions"])
            for row in protocol["folds"]]
    parts = [
        "## Part 4: matched architecture and training ablations",
        f"**{result['total_fits']} completed fits:** 9 fixed variants × {cfg['validation_folds']} folds × "
        f"{len(cfg['seeds'])} seeds, each trained for {cfg['epochs']} epochs / "
        f"{audit['registered_budget']['optimizer_steps_per_fit']:,} optimizer updates. "
        f"Common inputs: 157 features, width 32, {cfg['sequence_length']}-session lookback, "
        "120 training and 20 validation sessions per fold. Each optimization batch is one date's "
        "stock cross-section. Equal epochs and update counts do not imply equal FLOPs or runtime.",
        markdown_table(["Fold", "Training signals", "Validation signals", "Boundary purge (sessions)"], rows, [3]),
        f"The common historical test is **{period(result)}**: {selected['rank_ic_days']} sessions, "
        f"{selected['evaluated_count']:,} observed one-day labels and {selected['missing_labels']} missing labels. "
        "The 10-day target needs an 11-session purge and shortens the final signal date to "
        "11 November; its final labels are observed by 26 November. "
        f"Validation averages ten individual fold/seed fits. Test averages the {len(cfg['seeds'])} "
        "final-fold seed forecasts in raw-return units.",
        "### Primary scorecard: one-day prediction",
        part4_scorecard(study),
        "† The validation-selected model. Rows retain validation order. SD is the population "
        "standard deviation across ten fold/seed results, not a confidence interval; seeds on the "
        "same dates are not independent market samples. RMSE gain is "
        "`100 × (1 − model RMSE / zero-return RMSE)`; a negative value is worse than zero. "
        f"The shared one-day zero-return RMSE is **{selected['zero_return_rmse']:.6f}**.",
        "![Part 4 validation variation, test ranking and error against zero](assets/results/part4-scorecard.svg)",
        f"**Selection and descriptive leaders differ.** Validation selected **{NAMES[result['selected']]}**. "
        f"The highest observed test Rank IC is **{NAMES[rank_leader]}** "
        f"({result['test'][rank_leader]['rank_ic']:.6f}); the lowest RMSE is **{NAMES[rmse_leader]}** "
        f"({result['test'][rmse_leader]['rmse']:.6f}, {rmse_gain(result['test'][rmse_leader]):.3f}% "
        "better than zero). The historical test leaders do not replace the locked validation selection.",
    ]
    rows = []
    for rank in ranked:
        arm, test = rank["arm"], result["test"][rank["arm"]]
        rows.append((NAMES[arm], number(rank["mean_validation_rmse"]), number(test["ic"]),
                     number(test["rank_ic"]), number(test["rmse"]), number(test["mae"])))
    parts += ["### Complete error and correlation metrics",
              markdown_table(["Variant", "Mean validation RMSE ↓", "Test IC ↑", "Test Rank IC ↑",
                              "Test RMSE ↓", "Test MAE ↓"], rows, range(1, 6)),
              "IC is the mean daily cross-sectional Pearson correlation; Rank IC is the mean "
              "daily cross-sectional Spearman correlation. RMSE and MAE pool observed "
              "instrument/date pairs in raw fractional-return units. A constant zero-return "
              "forecast has undefined correlation, so its IC is not reported as zero."]
    rows = []
    baseline = {(fit["fold"], fit["seed"]): float(fit["rank_ic"])
                for fit in fits if fit["arm"] == "mixer_muon"}
    for rank in ranked:
        arm = rank["arm"]
        arm_fits = [fit for fit in fits if fit["arm"] == arm]
        means = [statistics.mean(float(fit["rank_ic"]) for fit in arm_fits if fit["fold"] == fold["id"])
                 for fold in protocol["folds"]]
        wins = sum(float(fit["rank_ic"]) > baseline[(fit["fold"], fit["seed"])] for fit in arm_fits)
        deltas = [float(fit["rank_ic"]) - baseline[(fit["fold"], fit["seed"])] for fit in arm_fits]
        rows.append((NAMES[arm], *(number(mean) for mean in means),
                     "reference" if arm == "mixer_muon" else f"{wins}/{len(arm_fits)}",
                     "—" if arm == "mixer_muon" else f"{statistics.mean(deltas):+.6f}"))
    margin = ranked[0]["mean_validation_rank_ic"] - next(
        rank["mean_validation_rank_ic"] for rank in ranked if rank["arm"] == "mixer_muon")
    parts += ["### Validation stability", markdown_table(
        ["Variant", "Fold 0 mean Rank IC", "Fold 1 mean Rank IC", "Paired fit wins vs Muon",
         "Mean paired Δ Rank IC"], rows, range(1, 5)),
        f"The selected AdamW Mixer's validation advantage over Muon is **{margin:+.8f}**, "
        "far smaller than the variation between the two periods. Pair counts are descriptive; "
        "overlapping training windows and shared market dates prevent treating them as ten "
        "independent confirmations. More chronological validation periods are needed to resolve "
        "such a small advantage."]
    rows = []
    intervals = result["paired_test_rank_ic_intervals"]
    for pair in intervals.values():
        rows.append((f"{NAMES[pair['left']]} − {NAMES[pair['right']]}",
                     f"{pair['mean_difference']:+.6f}",
                     f"[{pair['lower_95']:+.6f}, {pair['upper_95']:+.6f}]",
                     "Yes" if pair["lower_95"] <= 0 <= pair["upper_95"] else "No"))
    first = next(iter(intervals.values()))
    count = sum(pair["lower_95"] <= 0 <= pair["upper_95"] for pair in intervals.values())
    parts += ["### Paired one-day ablations and uncertainty", markdown_table(
        ["Predeclared comparison (left − right)", "Mean test Δ Rank IC", "Exploratory 95% interval",
         "Includes zero?"], rows, [1, 2]),
        f"**All {count}/{len(intervals)} intervals include zero.** The registered circular block "
        f"bootstrap uses the same {first['days']} test sessions, {first['block_sessions']}-session "
        f"blocks, {first['draws']:,} resamples and seed {first['seed']}. Intervals are unadjusted "
        "for multiple comparisons and historical data reuse. The optimizer row subtracts "
        "matched AdamW from Muon; other rows subtract the Muon baseline from the variant.",
        "![Paired Part 4 differences and exploratory bootstrap intervals](assets/results/part4-ablation-intervals.svg)",
        "The evidence does not establish an independent Muon benefit, a looping benefit, or a "
        "hybrid-routing benefit. Ranking weight 0.3 is a candidate for another validation-led "
        "experiment; choosing it now from its historical test score would reuse the test for selection."]
    rows, coverage = [], {}
    for arm in ["mixer_multihorizon", "combined"]:
        for horizon, test in result["test"][arm]["per_horizon"].items():
            label = horizon.removeprefix("return_")
            rows.append((NAMES[arm], label, number(test["ic"]), number(test["rank_ic"]),
                         number(test["rmse"]), number(test["mae"]), f"{rmse_gain(test):+.3f}%"))
            coverage[horizon] = (label, number(test["zero_return_rmse"]),
                                 f"{test['evaluated_count']:,}", test["missing_labels"],
                                 test["rank_ic_days"])
    parts += ["### Joint 1-, 5- and 10-day heads", markdown_table(
        ["Variant", "Horizon", "Test IC ↑", "Test Rank IC ↑", "RMSE ↓", "MAE ↓",
         "RMSE gain vs zero ↑"], rows, range(2, 7)),
        markdown_table(["Horizon", "Zero-return RMSE", "Observed labels", "Missing labels",
                        "Test sessions"], coverage.values(), range(1, 5)),
        "For horizon `h`, the label is `close[t+h+1] / close[t+1] − 1`, with next-session "
        "entry. Five- and ten-day targets overlap across successive dates. Larger Rank IC at "
        "longer horizons is not evidence of a larger one-day edge. There are no matched "
        "single-head 5- or 10-day controls here, so these results cannot isolate the benefit "
        "of joint learning. The three heads use equal loss weight over observed labels per date."]
    rows = []
    baseline_parameters = audit["arms"]["transformer"]["actual_parameter_count"]
    for rank in ranked:
        arm, record = rank["arm"], audit["arms"][rank["arm"]]
        if record["actual_parameter_count"] != rank["parameter_count"]:
            raise ValueError(f"Training audit parameter mismatch: {arm}")
        rows.append((NAMES[arm], f"{record['actual_parameter_count']:,}",
                     f"{100 * (1 - record['actual_parameter_count'] / baseline_parameters):.2f}%",
                     f"{record['recorded_fit_seconds']['mean']:.1f}",
                     record["best_epoch_at_budget_limit_count"]))
    parts += ["### Model size and recorded training resources", markdown_table(
        ["Variant", "Parameters per seed", "Fewer parameters vs Transformer", "Mean fit seconds",
         "Best epoch = 12 (of 10 fits)"], rows, range(1, 5)),
        f"The audit covers {audit['fits_verified']} fits, "
        f"{audit['distinct_original_protocol_hash_count']} distinct original protocols and "
        f"{audit['source_snapshot_file_count']} frozen training source files. Total recorded fit "
        f"time is {audit['total_recorded_fit_seconds'] / 60:.2f} minutes, summed across concurrent "
        "workers. A fit includes data extraction, training and epoch validation. It excludes "
        "workflow setup, downloads and shared feature extraction. AWS and Azure runner "
        "processors/contention were not controlled; these timings are execution receipts, "
        "not a controlled architecture-speed benchmark. Parameter counts refer to one seed "
        "model; the reported ensemble evaluates five such models.",
        sources(study) + f" · [Independent training audit](../{TRAINING_AUDIT.as_posix()}) "
        "· [Full original study report](part4-full-results.md)"]
    return "\n\n".join(parts)


def render_overview(part4, hpos, audit, comparison):
    paragraphs = [
        "# MIRA — verified research results",
        "**Multiscale Investment Research Architecture**",
        "This report separates model selection, descriptive historical results and uncertainty. "
        "Every numerical table is generated from saved evidence. All studies use the verified "
        "26 November 2026 chenditc Qlib snapshot and historical CSI300 membership; their "
        "training budgets, test dates and batching contracts differ.",
        "## Study boundaries", study_index(part4, hpos),
        "The HPO studies use 21 September–23 November signals; Part 4 uses "
        "9 September–11 November to observe the 10-day target. Their scores must not be "
        "combined into a single architecture leaderboard. Even the two HPO studies, which "
        "share test dates, use different searches, confirmation epochs and ensemble sizes. "
        "A cross-study difference is descriptive, not a matched ablation.",
        "All test intervals were previously inspected in related research. These are "
        "exploratory forecasting results; they do not establish prospective generalization "
        "or cost-adjusted portfolio profitability.",
    ]
    paragraphs += [hpo_details(study) for study in hpos]
    if comparison:
        paragraphs.append(cross_study_text(comparison))
    paragraphs += [render_part4_details(part4, audit),
        "## Reproduce the report",
        "```bash\npython scripts/render_results_overview.py\n```",
        "The script verifies SHA-256 and file sizes against each frozen study manifest, "
        "checks the selection lock and recomputes validation mean/SD/RMSE from fit records "
        "before rendering. It does not modify evidence or rerun training. "
        "[Machine-readable report data](assets/results/overview-data.json) contains exact "
        "reported results and source-file hashes. Figure error bars are explicitly labeled "
        "as fold/seed SD or paired bootstrap intervals; the two quantities are different.",
        "Full model/data verification remains available through the original "
        "[Part 4 verifier](part4-full-results.md#interpretation-and-evidence) and "
        "[HPO evidence workflow](hyperparameter-search.md). The next research decision "
        "should be based on new chronological validation evidence, with the configuration "
        "locked before a fresh final evaluation. The [Stage 3 architecture search proposal]"
        "(architecture-search-stage3.md) specifies the next comparisons; proposed runs are not completed results.",
    ]
    return "\n\n".join(paragraphs) + "\n"


def render_readme_results(part4, hpos, comparison):
    latest = hpos[0]
    latest_result = latest["result"]
    selected = latest_result["test"][latest_result["selected"]]
    selected_architecture = ARCHITECTURES[latest_result["best_config"]["architecture"]]
    optimizer = latest_result["best_config"]["optimizer"]
    optimizer_label = "Muon + AdamW" if optimizer == "muon" else optimizer.title()
    if optimizer == "adamw":
        optimizer_label = "AdamW"
    paragraphs = ["## Current verified results", "<!-- Generated by scripts/render_results_overview.py. -->",
        f"The completed **{latest['config']['n_trials']}-trial search** selected "
        f"**{selected_architecture} + {optimizer_label}**, with historical test Rank IC "
        f"**{selected['rank_ic']:.6f}**. The separate **90-fit Part 4 study** completed all nine "
        "architecture/training ablations. The [complete results report](docs/results-overview.md) includes "
        "IC, Rank IC, RMSE, MAE, fold stability, paired intervals, horizon coverage and compute receipts.",
        study_index(part4, hpos, prefix=""),
        "All studies use the **26 November 2026** snapshot. Their budgets and data contracts "
        "differ: HPO uses sample batches and a two-session purge; Part 4 uses date batches and "
        "an eleven-session purge. Compare models within their study. These reused historical "
        "periods provide exploratory evidence, and portfolio profitability remains unproven. "
        "Validation SD measures variation across fold/seed fits; it is not a confidence interval."]
    for study in hpos:
        result, cfg = study["result"], study["config"]
        selected, control = result["test"][result["selected"]], result["test"]["incumbent"]
        ranks = {row["candidate"]: row for row in result["validation_ranking"]}
        params = ranks[result["selected"]]["parameter_count"]
        reduction = 100 * (1 - params / ranks["incumbent"]["parameter_count"])
        interval = result["rank_ic_difference_block_bootstrap"]
        paragraphs += [f"### {study['title']}", hpo_test_table(study),
            f"Validation averages {cfg['validation_folds']} folds × "
            f"{len(cfg['confirmation_seeds'])} seeds; test forecasts average "
            f"{len(cfg['confirmation_seeds'])} final-fold seeds on **{period(result)}**. "
            f"The selected model has **{reduction:.2f}% fewer parameters** and "
            f"**{100 * (1 - selected['rmse'] / control['rmse']):.2f}% lower test RMSE** than its "
            f"retrained Transformer control (same confirmation epochs/folds/seeds; batch sizes and "
            f"optimizer steps can differ). Its paired test Rank IC advantage is "
            f"**{interval['mean_difference']:+.6f}**, exploratory 95% interval "
            f"**[{interval['lower_95']:+.6f}, {interval['upper_95']:+.6f}]**. "
            "That interval is unadjusted for previous historical reuse.",
            f"[Full selection, metrics and configuration](docs/results-overview.md) · "
            f"[Audited evidence]({study['base']}/MODEL_CARD.md)"]
    if comparison:
        paragraphs += ["**Measured change from the initial search:** " +
                       cross_study_text(comparison, prefix="", compact=True)]
    result = part4["result"]
    zero = result["test"][result["selected"]]["zero_return_rmse"]
    paragraphs += ["### Part 4: all nine matched variants", part4_scorecard(part4),
        f"† **Validation selected matched AdamW.** Rows stay in validation order; SD describes "
        "variation across the ten fold/seed fits, not a confidence interval. Positive RMSE gain "
        f"means lower error than zero return (RMSE **{zero:.6f}**). "
        "The ranking-0.3 Mixer has the highest observed one-day test Rank IC, while the "
        "Transformer has the lowest RMSE. **All seven paired ablation intervals include zero**, "
        "so none establishes an independent improvement from Muon, looping, routing, ranking "
        "or joint horizons under this budget.",
        "![Part 4 scorecard with validation variation and zero-return comparison](docs/assets/results/part4-scorecard.svg)",
        "The 5- and 10-day heads, full IC/MAE tables, paired uncertainty and training-resource "
        "records are in the [detailed results report](docs/results-overview.md). "
        "[Part 4 protocol and recipes](docs/part4-neural-research.md) · "
        "[Independent training audit](reports/part4/training_receipt_audit.json)",
        "Earlier CSI300 and SPX/SPY experiments remain in [research history](docs/research-history.md). "
        "The [acceptance guide](docs/remaining-acceptance.md) tracks the separate frozen study, "
        "prospective pilot and corporate-action accounting requirements.",
        "The [Stage 3 architecture search proposal](docs/architecture-search-stage3.md) sets out "
        "the next validation-led comparisons and their budgets; it is a proposal, not an executed result.",
        "<!-- End generated results. -->"]
    return "\n\n".join(paragraphs) + "\n\n"


def render_figures(study, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "svg.hashsalt": "mira-verified-results-v1",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#cbd5e1", "text.color": "#172b46",
                         "axes.labelcolor": "#334155", "xtick.color": "#475569",
                         "ytick.color": "#334155", "figure.facecolor": "white"})
    result = study["result"]
    ranked = study["result"]["validation_ranking"]
    arms = [row["arm"] for row in ranked]
    y = np.arange(len(arms))
    labels = [NAMES[arm].replace("Combined · loop/MoE/rank/heads", "Combined") for arm in arms]
    colors = ["#0f766e" if arm == result["selected"] else "#a16207" if arm == "mixer_rank_03"
              else "#6d28d9" if arm == "transformer" else "#64748b" for arm in arms]
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.8), sharey=True,
                             gridspec_kw={"width_ratios": [1.5, 1, 1]})
    for axis in axes:
        axis.set_axisbelow(True)
        axis.xaxis.grid(True, color="#e2e8f0", linewidth=.65)
        axis.set_ylim(len(arms) - .4, -.6)
        axis.tick_params(axis="y", length=0)
        axis.spines["left"].set_visible(False)
        axis.axvline(0, color="#94a3b8", linewidth=.8)
    for idx, row in enumerate(ranked):
        axes[0].errorbar(row["mean_validation_rank_ic"], idx,
                         xerr=row["std_fold_seed_rank_ic"], color=colors[idx],
                         fmt="o", capsize=3, markersize=5, linewidth=1.2)
    axes[0].set_yticks(y, labels)
    axes[0].set_xlim(0, .13)
    axes[0].set_xticks([0, .03, .06, .09, .12])
    axes[0].set_title("Validation Rank IC\nMean ± fold/seed SD", loc="left", fontsize=11, pad=12)
    tests = [result["test"][arm] for arm in arms]
    axes[1].barh(y, [row["rank_ic"] for row in tests], color=colors, height=.40)
    axes[1].set_xlim(0, .046)
    axes[1].set_title("Historical test Rank IC\nFive-seed ensemble", loc="left", fontsize=11, pad=12)
    for idx, row in enumerate(tests):
        axes[1].text(row["rank_ic"] + .001, idx, f"{row['rank_ic']:.4f}", va="center", fontsize=8)
    gains = [rmse_gain(row) for row in tests]
    axes[2].barh(y, gains, color=colors, height=.40)
    axes[2].set_xlim(-.52, .48)
    axes[2].set_xticks([-.4, -.2, 0, .2, .4], ["−0.4%", "−0.2%", "0", "+0.2%", "+0.4%"])
    axes[2].set_title("RMSE gain vs zero\nPositive = lower error", loc="left", fontsize=11, pad=12)
    for idx, gain in enumerate(gains):
        axes[2].text(gain + (.018 if gain >= 0 else -.018), idx, f"{gain:+.3f}%", va="center",
                     ha="left" if gain >= 0 else "right", fontsize=8)
    fig.suptitle("MIRA Part 4 | nine matched variants", fontsize=17, fontweight="bold", x=.03, ha="left", y=.98)
    fig.text(.03, .915, "90 fits · 2 validation folds × 5 seeds · 12 epochs · frozen 26 November 2026 snapshot",
             fontsize=10, color="#475569")
    fig.text(.03, .065, "Teal: validation selection   ·   Gold: descriptive test Rank IC leader   ·   Purple: lowest test RMSE",
             fontsize=9, color="#475569")
    fig.text(.03, .032, "Test signals: 9 September–11 November 2026. Validation SD is not a confidence interval. Historical results are exploratory.",
             fontsize=9, color="#475569")
    fig.subplots_adjust(left=.245, right=.985, bottom=.15, top=.82, wspace=.22)
    for suffix in ("svg", "png"):
        metadata = {"Date": None} if suffix == "svg" else {"Software": "MIRA results renderer"}
        fig.savefig(destination / f"part4-scorecard.{suffix}", dpi=160, metadata=metadata)
    plt.close(fig)

    intervals = result["paired_test_rank_ic_intervals"]
    labels = ["Muon − matched AdamW", "Hybrid − Mixer", "Looped − Mixer", "Ranking 0.1 − Mixer",
              "Ranking 0.3 − Mixer", "Multi-horizon − Mixer", "Combined − Mixer"]
    fig, axis = plt.subplots(figsize=(10.5, 5.7))
    for idx, pair in enumerate(intervals.values()):
        mean, lower, upper = pair["mean_difference"], pair["lower_95"], pair["upper_95"]
        axis.errorbar(mean, idx, xerr=[[mean - lower], [upper - mean]], fmt="o", capsize=4,
                      color="#0f766e", linewidth=2, markersize=5)
    axis.set_yticks(range(len(labels)), labels)
    axis.set_ylim(len(labels) - .4, -.6)
    axis.set_xlim(-.016, .048)
    axis.axvline(0, color="#172b46", linewidth=1)
    axis.xaxis.grid(True, color="#e2e8f0")
    axis.set_axisbelow(True)
    axis.spines["left"].set_visible(False)
    axis.tick_params(axis="y", length=0)
    axis.set_xlabel("Paired daily Rank IC difference (left − right)", labelpad=10)
    fig.suptitle("MIRA Part 4 | all seven intervals include zero", fontsize=16,
                 fontweight="bold", x=.03, ha="left", y=.98)
    fig.text(.03, .91, "Exploratory paired 95% intervals · 40 dates · 11-session circular blocks · 2,000 resamples",
             fontsize=10, color="#475569")
    fig.text(.03, .025, "Unadjusted for multiple comparisons or prior historical reuse. Narrow optimizer/loop intervals are shown at the common scale.",
             fontsize=9, color="#475569")
    fig.subplots_adjust(left=.25, right=.97, top=.84, bottom=.18)
    for suffix in ("svg", "png"):
        metadata = {"Date": None} if suffix == "svg" else {"Software": "MIRA results renderer"}
        fig.savefig(destination / f"part4-ablation-intervals.{suffix}", dpi=160, metadata=metadata)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-readme", action="store_true", help="Do not update README's results section")
    args = parser.parse_args()
    part4 = load_study(PART4, part4=True)
    audit = read_json(TRAINING_AUDIT)
    comparison = read_cross_study()
    if audit["status"] != "passed":
        raise ValueError("The independent Part 4 training audit did not pass")
    hpos = []
    for title, base in HPO_STUDIES:
        if not (ROOT / base).exists():
            continue
        study = load_study(base)
        if read_json(base / "audit.json")["status"] != "passed":
            raise ValueError(f"HPO numerical audit did not pass: {base}")
        study.update(title=title, config=read_json(base / "search_config.json"),
                     shortlist=read_json(base / "shortlist.json"))
        hpos.append(study)
    output = ROOT / "docs/assets/results"
    output.mkdir(parents=True, exist_ok=True)
    (ROOT / "docs/results-overview.md").write_text(
        render_overview(part4, hpos, audit, comparison), encoding="utf-8")
    render_figures(part4, output)
    provenance = {}
    for study in [part4, *hpos]:
        base = Path(study["base"])
        for name in ("result.json", "protocol.json", "manifest.json", "selection_lock.json"):
            provenance[(base / name).as_posix()] = digest(ROOT / base / name)
    provenance[TRAINING_AUDIT.as_posix()] = digest(ROOT / TRAINING_AUDIT)
    if comparison:
        provenance[CROSS_STUDY.as_posix()] = digest(ROOT / CROSS_STUDY)
    data = {"schema_version": 1, "kind": "mira.results_overview.v1",
            "rmse_gain_definition": "100 * (1 - model_rmse / horizon_zero_return_rmse)",
            "source_sha256": provenance,
            "studies": [{"base": study["base"], "result": study["result"]} for study in [*hpos, part4]],
            "part4_training_audit": audit, "hpo_cross_study_comparison": comparison}
    (output / "overview-data.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not args.no_readme:
        path = ROOT / "README.md"
        readme = path.read_text(encoding="utf-8")
        start, end = readme.index("## Current verified results"), readme.index("## Documentation")
        path.write_text(readme[:start] + render_readme_results(part4, hpos, comparison) + readme[end:], encoding="utf-8")
    print(f"Rendered {len(hpos)} HPO studies and all {len(part4['result']['test'])} Part 4 variants.")
    print("Checked frozen manifests, locked selection, validation aggregates and parameter counts.")


if __name__ == "__main__":
    main()
