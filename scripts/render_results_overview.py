"""Render MIRA's unified result table and diagnostics from frozen evidence.

Only report files are written. The renderer checks every included study's
manifest, selection lock and validation aggregates before using its numbers.
It does not replace the independent model/evidence verifiers or rerun training.
Run from any directory: python scripts/render_results_overview.py
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PART4 = Path("reports/part4/full_20261130")
TRAINING_AUDIT = Path("reports/part4/training_receipt_audit.json")
CROSS_STUDY = Path("reports/hyperparameter_search/stage2_comparison_audit.json")
BALANCED_STUDY = Path("reports/balanced_family/20261203")
TEMPORAL_RL_STUDY = Path("reports/temporal_rl/20261204")
BALANCED_FAMILIES = (
    "multiscale_residual_mixer", "regime_linear_moe", "spectral_regime_moe",
    "progressive_patch_mixer", "spectral_patch_moe",
)
BALANCED_REFERENCES = (
    "reference_initial_mixer", "reference_stage2_moe", "reference_spectral_patch_trial3",
)
HPO_STUDIES = (
    ("H3", "2026 technique search", Path("reports/hyperparameter_search/research2026_20261201")),
    ("H2", "Stage 2: 48-trial search", Path("reports/hyperparameter_search/stage2_20261130")),
    ("H1", "Initial 24-trial search", Path("reports/hyperparameter_search/cpu_20261129")),
)
BACKTESTS = (
    ("H3", Path("reports/backtests/research2026_20261201")),
    ("H2", Path("reports/backtests/stage2_20261201")),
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
    "spectral_regime_moe": "Spectral Regime MoE",
    "progressive_patch_mixer": "Progressive Patch Mixer",
    "spectral_patch_moe": "Spectral Patch MoE",
}
MODEL_REFERENCES = {
    "transformer": ("Vaswani et al., 2017", "https://arxiv.org/abs/1706.03762"),
    "spectral_regime_moe": ("Huang et al., 2026", "https://arxiv.org/abs/2601.08631"),
    "progressive_patch_mixer": ("Zhang et al., 2026", "https://arxiv.org/abs/2602.16220v3"),
    "spectral_patch_moe": ("2026 sources", "docs/model-provenance.md#2026-research-hybrids"),
}
ARCHITECTURES = {
    "multiscale_residual_mixer": "Multiscale Residual Mixer",
    "regime_linear_moe": "Regime Linear MoE",
    "transformer": "Transformer",
    "spectral_regime_moe": "Spectral Regime MoE",
    "progressive_patch_mixer": "Progressive Patch Mixer",
    "spectral_patch_moe": "Spectral Patch MoE",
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


def load_temporal_rl_study():
    """Read only a complete, hash-verified temporal/RL publication.

    The publisher's separate --verify-only gate recomputes its full scientific
    evidence. This renderer verifies publication coverage, completion and the
    summary roster before displaying any of its numbers.
    """
    base = ROOT / TEMPORAL_RL_STUDY
    if not base.exists():
        return None
    if base.is_symlink() or not base.is_dir():
        raise ValueError("Temporal/RL publication must be a real directory")
    required = {
        "comparison.json", "comparison.png", "RESULTS.md", "publication_audit.json",
        "forecast_comparison.csv", "portfolio_2025.csv", "policy_seeds.csv",
        "episode_quality.csv", "official_aligned_portfolios.csv",
        "temporal/protocol.json", "temporal/result.json", "rl/protocol.json",
        "rl/mixer/result.json", "rl/moe/result.json", "official/canonical/result.json",
        "official/canonical/protocol.json", "official/matched_aligned/result.json",
        "official/canonical_figures/report.html",
        "publication_source/publish_temporal_rl_results.py",
    }
    manifest_path = base / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError("Temporal/RL publication is incomplete: missing manifest")
    manifest = read_json(TEMPORAL_RL_STUDY / "manifest.json")
    files = manifest.get("files", {})
    actual = {path.relative_to(base).as_posix() for path in base.rglob("*")
              if path.is_file() and path != manifest_path}
    if (manifest.get("schema_version") != 1 or not required.issubset(files)
            or set(files) != actual or manifest.get("file_count") != len(files)):
        raise ValueError("Temporal/RL publication file coverage is incomplete")
    total = 0
    for name, receipt in files.items():
        path = base / name
        if path.is_symlink() or not path.resolve().is_relative_to(base.resolve()):
            raise ValueError("Temporal/RL publication path escapes its study")
        size = path.stat().st_size
        if size != receipt["bytes"] or digest(path) != receipt["sha256"]:
            raise ValueError(f"Temporal/RL publication hash or size differs: {name}")
        total += size
    if total != manifest.get("total_bytes"):
        raise ValueError("Temporal/RL publication byte count differs")
    result = read_json(TEMPORAL_RL_STUDY / "comparison.json")
    audit = read_json(TEMPORAL_RL_STUDY / "publication_audit.json")
    counts = {"forecaster_fits": 40, "policy_fits": 10, "official_model_fits": 5}
    if (result.get("schema_version") != 1
            or result.get("status") != "complete_verified_publication"
            or audit.get("status") != "verified_before_copy"
            or audit.get("source_copies_byte_identical") is not True
            or audit.get("native_qlib_figures") != 13
            or any(record.get(key) != count for record in (result, audit)
                   for key, count in counts.items())):
        raise ValueError("Temporal/RL publication completion or fit counts differ")
    copied = audit.get("copied_source_files", {})
    if not copied or any(name not in files or files[name]["sha256"] != value
                         for name, value in copied.items()):
        raise ValueError("Temporal/RL copied-source audit differs from the manifest")
    publisher = "publication_source/publish_temporal_rl_results.py"
    if audit.get("publisher_sha256") != files[publisher]["sha256"]:
        raise ValueError("Temporal/RL publisher source hash differs")
    temporal = read_json(TEMPORAL_RL_STUDY / "temporal/protocol.json")
    allocation = read_json(TEMPORAL_RL_STUDY / "rl/protocol.json")
    if (result["temporal_protocol_sha256"] != temporal["identity_sha256"]
            or result["allocation_protocol_sha256"] != allocation["identity_sha256"]
            or allocation["forecast_protocol_sha256"] != temporal["identity_sha256"]
            or result["provider"] != temporal["provider"]
            or result["provider"] != allocation["provider"]):
        raise ValueError("Temporal/RL summary protocol or provider binding differs")
    years, models, seeds = ("2019", "2021", "2023", "2025"), ("mixer", "moe"), (7, 42, 101, 913, 2026)
    forecasts = result["forecast_rows"]
    expected = {(year, model) for year in years for model in (*models, "official_lightgbm")}
    if len(forecasts) != 12 or {(row["year"], row["model"]) for row in forecasts} != expected:
        raise ValueError("Temporal/RL forecast window/model roster differs")
    for row in forecasts:
        official = row["model"] == "official_lightgbm"
        if (row["forecaster_fits"] != (1 if official else 5)
                or row["features"] != (158 if official else 157)
                or not all(math.isfinite(row[key]) for key in ("ic", "rank_ic"))):
            raise ValueError("Temporal/RL forecast comparison contract differs")
    policies = result["policy_seed_rows"]
    if (len(policies) != 10
            or {(row["model"], row["seed"]) for row in policies}
            != {(model, seed) for model in models for seed in seeds}):
        raise ValueError("Temporal/RL policy seed roster differs")
    portfolios = result["portfolio_2025_rows"]
    expected = {("official_lightgbm", "official_topk_dropout")} | {
        (model, strategy) for model in models
        for strategy in ("official_topk_dropout", "initial_rank_prior", "rl_selected")}
    if (len(portfolios) != 7
            or {(row["model"], row["strategy"]) for row in portfolios} != expected):
        raise ValueError("Temporal/RL portfolio comparison roster differs")
    for model in models:
        policy_rows = [row for row in policies if row["model"] == model]
        rows = {row["strategy"]: row for row in portfolios if row["model"] == model}
        summary = result["allocation_model_summary"][model]
        mean = statistics.mean(row["net_return"] for row in policy_rows)
        if (summary["prior_selected"] != sum(row["selected_epoch"] == 0 for row in policy_rows)
                or summary["seeds_beating_topk"] != sum(
                    row["net_return"] > rows["official_topk_dropout"]["net_return"]
                    for row in policy_rows)
                or rows["rl_selected"]["policies"] != 5):
            raise ValueError("Temporal/RL policy summary counts differ")
        close(mean, rows["rl_selected"]["net_return"], "Temporal/RL policy mean return")
        close(mean - rows["official_topk_dropout"]["net_return"],
              summary["rl_minus_topk_mean_net_return"], "Temporal/RL versus TopkDropout")
    canonical = read_json(TEMPORAL_RL_STUDY / "official/canonical/result.json")
    if (canonical.get("status") != "COMPLETED"
            or canonical.get("scope") != "canonical_official_dates"
            or canonical != result["canonical"]["result"]
            or result["canonical"]["figure_count"] != 13):
        raise ValueError("Temporal/RL canonical official result differs")
    return {"base": TEMPORAL_RL_STUDY.as_posix(), "result": result,
            "manifest": manifest, "audit": audit}


def temporal_rl_highlights(study, prefix=""):
    """Keep current evidence prominent without duplicating its detailed tables."""
    if study is None:
        return []
    data, base = study["result"], prefix + study["base"]
    means = {model: statistics.mean(row["rank_ic"] for row in data["forecast_rows"]
                                     if row["model"] == model)
             for model in ("mixer", "moe", "official_lightgbm")}
    portfolios = {(row["model"], row["strategy"]): row for row in data["portfolio_2025_rows"]}
    returns = {model: {strategy: portfolios[model, strategy]["net_return"]
                       for strategy in ("official_topk_dropout", "rl_selected")}
               for model in ("mixer", "moe")}
    official = portfolios["official_lightgbm", "official_topk_dropout"]
    prior = data["allocation_model_summary"]
    canonical = data["canonical"]
    cr = canonical["result"]
    return [
        "**Latest temporal and RL comparison:** Completed and verified **40 forecaster fits, "
        "five official LightGBM controls and ten portfolio-policy fits**. Across the four "
        "60-session test windows in 2019/2021/2023/2025, mean test Rank IC was "
        f"**{means['mixer']:.6f} for Mixer**, **{means['moe']:.6f} for compact MoE**, "
        f"and **{means['official_lightgbm']:.6f} for matched official LightGBM**. "
        "MIRA averages five seed forecasts before scoring; each official control is one fit. "
        "These are retrospective tests of the frozen B1 recipes, with 157 MIRA factors "
        "versus official Alpha158's 158; they do not replace the registered B1 selection.",
        f"**Same-period portfolios ({data['portfolio_2025_start']}–{data['portfolio_2025_end']}; "
        f"{data['portfolio_2025_days']} trading days):** Mixer with TopkDropout returned "
        f"{100 * returns['mixer']['official_topk_dropout']:+.3f}% after costs; its RL procedure "
        f"averaged {100 * returns['mixer']['rl_selected']:+.3f}%. MoE with TopkDropout returned "
        f"{100 * returns['moe']['official_topk_dropout']:+.3f}%; its RL procedure averaged "
        f"{100 * returns['moe']['rl_selected']:+.3f}%. Official LightGBM/TopkDropout returned "
        f"{100 * official['net_return']:+.3f}%, versus CSI300 "
        f"{100 * official['benchmark_return']:+.3f}%. RL averages all five policy runs on "
        "the same market path. Validation retained the untrained epoch-zero allocator for "
        f"{prior['mixer']['prior_selected']}/5 Mixer seeds and {prior['moe']['prior_selected']}/5 MoE seeds; "
        "those cases are not learned improvements. No automatic strategy replacement follows.",
        "**Direct canonical Qlib baseline, separate dates:** The original "
        f"{canonical['prediction_start']}–{canonical['prediction_end']} LightGBM/Alpha158/TopkDropout "
        f"run achieved Rank IC {cr['official_metrics']['Rank IC']:.6f}, "
        f"{100 * cr['cumulative_portfolio_net_return']:+.3f}% compounded net return and "
        f"{100 * cr['cumulative_benchmark_return']:+.3f}% for CSI300 over "
        f"{cr['backtest_days']} days. It uses the pinned official recipe on our frozen provider "
        "and belongs to a different training/test period from the comparison above. "
        f"[Full per-window and portfolio tables]({base}/RESULTS.md) · "
        f"[Comparison chart]({base}/comparison.png) · "
        f"[Native Qlib charts]({base}/official/canonical_figures/report.html) · "
        f"[Protocol and provenance]({prefix}docs/official-qlib-baseline.md).",
    ]


def temporal_rl_source_hashes(study):
    if study is None:
        return {}
    base = study["base"]
    return {f"{base}/manifest.json": digest(ROOT / base / "manifest.json"),
            **{f"{base}/{name}": receipt["sha256"]
               for name, receipt in study["manifest"]["files"].items()}}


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


def load_balanced_study():
    """Include B1 only from a complete, audited publication with reproducible means."""
    base = ROOT / BALANCED_STUDY
    if not (base / "result.json").exists():
        return None
    manifest = read_json(BALANCED_STUDY / "manifest.json")
    required = {"result.json", "protocol.json", "screening.csv", "confirmation.csv",
                "summary_manifest.json", "archive_index.json", "publication_audit.json"}
    actual_files = {p.relative_to(base).as_posix() for p in base.rglob("*")
                    if p.is_file() and p != base / "manifest.json"}
    if not required.issubset(manifest) or set(manifest) != actual_files:
        raise ValueError("B1 publication file coverage is incomplete")
    for name, receipt in manifest.items():
        path = (base / name).resolve()
        if not path.is_relative_to(base.resolve()):
            raise ValueError("B1 publication path escapes its study")
        if path.stat().st_size != receipt["bytes"] or digest(path) != receipt["sha256"]:
            raise ValueError(f"B1 publication hash or size differs: {name}")
    result = read_json(BALANCED_STUDY / "result.json")
    protocol = read_json(BALANCED_STUDY / "protocol.json")
    audit = read_json(BALANCED_STUDY / "publication_audit.json")
    archive_index = read_json(BALANCED_STUDY / "archive_index.json")
    groups = set(BALANCED_FAMILIES + BALANCED_REFERENCES)
    fit_counts = {"screening": 40, "confirmation": 80, "total": 120}
    identity = protocol["identity_sha256"]
    design = {key: value for key, value in protocol.items() if key != "identity_sha256"}
    computed_identity = hashlib.sha256(
        json.dumps(design, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if computed_identity != identity:
        raise ValueError("B1 protocol identity does not reproduce")
    if (result["status"] != "complete_independently_verified_validation_only"
            or audit["status"] != "passed" or result["test_evaluated"] is not False
            or protocol["test_evaluated"] is not False or audit["test_evaluated"] is not False
            or any(item["fit_counts"] != fit_counts for item in (result, audit, archive_index))
            or any(item["protocol_sha256"] != identity for item in (result, audit, archive_index))):
        raise ValueError("B1 completion, scope or protocol audit differs")
    checks = ("all_group_manifests_verified", "all_numerical_checkpoints_verified",
              "all_validation_metrics_recomputed", "common_validation_rosters_verified",
              "archive_contents_read_back")
    if not all(audit[key] is True for key in checks):
        raise ValueError("B1 publication verification is incomplete")
    if (set(archive_index["groups"]) != groups
            or set(result["group_manifests"]) != groups
            or {row["group"] for row in result["audits"]} != groups
            or len(result["audits"]) != 8 or audit["group_audits"] != result["audits"]):
        raise ValueError("B1 group coverage differs")
    for row in result["audits"]:
        screened = 8 if row["group"] in BALANCED_FAMILIES else 0
        if (row["status"] != "passed" or row["protocol_sha256"] != identity
                or row["screening_fits"] != screened or row["confirmation_fits"] != 10
                or row["checkpoints_verified"] != screened + 10
                or row["test_evaluated"] is not False):
            raise ValueError("B1 group audit differs from the registered fit budget")
        archive = archive_index["groups"][row["group"]]
        if (manifest[archive["archive"]] != {"bytes": archive["bytes"], "sha256": archive["sha256"]}
                or archive["group_manifest_sha256"] != result["group_manifests"][row["group"]]):
            raise ValueError("B1 archive index differs from its retained group")
    config = protocol["config"]
    if (config["release"] != "2026-11-26" or config["screen_epochs"] != 6
            or config["confirmation_epochs"] != 12 or config["screen_seed"] != 42
            or config["confirmation_seeds"] != [7, 42, 101, 913, 2026]
            or config["validation_folds"] != 2):
        raise ValueError("B1 registered data or confirmation budget differs")
    folds = {fold["id"] for fold in protocol["folds"]}
    tables = {}
    for phase, count in (("screening", 40), ("confirmation", 80)):
        with (base / f"{phase}.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        identities = {(row["candidate"], row["fold"], int(row["seed"])) for row in rows}
        if len(rows) != count or len(identities) != count:
            raise ValueError(f"B1 {phase} fit count or identities differ")
        for row in rows:
            if row["candidate"] != f"{row['group']}/{row['recipe']}":
                raise ValueError("B1 fit candidate differs from its group/recipe")
            if not all(math.isfinite(float(row[key])) for key in ("rank_ic", "rmse")):
                raise ValueError("B1 nonfinite validation score")
        tables[phase] = rows

    def summarize(rows, candidate):
        fits = [row for row in rows if row["candidate"] == candidate]
        params = {int(row["parameter_count"]) for row in fits}
        if len(params) != 1:
            raise ValueError("B1 parameter counts differ within a candidate")
        return {"candidate": candidate,
                "mean_validation_rank_ic": statistics.mean(float(row["rank_ic"]) for row in fits),
                "std_across_fold_seeds": statistics.pstdev(float(row["rank_ic"]) for row in fits),
                "mean_validation_rmse": statistics.mean(float(row["rmse"]) for row in fits),
                "parameter_count": params.pop(), "fits": len(fits)}

    def order(row):
        return (-row["mean_validation_rank_ic"], row["parameter_count"], row["candidate"])

    selected = {}
    for group in BALANCED_FAMILIES + BALANCED_REFERENCES:
        resolved = protocol["resolved_candidates"][group]
        if group in BALANCED_FAMILIES:
            screen = [row for row in tables["screening"] if row["group"] == group]
            expected = {(f"{group}/{recipe}", fold, 42) for recipe in resolved for fold in folds}
            if {(row["candidate"], row["fold"], int(row["seed"])) for row in screen} != expected:
                raise ValueError("B1 common-grid screening roster differs")
            selected[group] = min((summarize(screen, f"{group}/{recipe}") for recipe in resolved),
                                  key=order)["candidate"]
        else:
            if set(resolved) != {group}:
                raise ValueError("B1 protected recipe identity differs")
            selected[group] = f"{group}/{group}"
    expected = {(candidate, fold, seed) for candidate in selected.values() for fold in folds
                for seed in config["confirmation_seeds"]}
    if {(row["candidate"], row["fold"], int(row["seed"]))
            for row in tables["confirmation"]} != expected:
        raise ValueError("B1 confirmation shortlist or seed/fold roster differs")
    computed = sorted((summarize(tables["confirmation"], candidate)
                       for candidate in selected.values()), key=order)
    if len(result["confirmation"]) != len(computed):
        raise ValueError("B1 confirmation ranking length differs")
    for claimed, actual in zip(result["confirmation"], computed, strict=True):
        for key in ("candidate", "parameter_count", "fits"):
            if claimed[key] != actual[key]:
                raise ValueError("B1 confirmation ranking identities differ")
        for key in ("mean_validation_rank_ic", "std_across_fold_seeds", "mean_validation_rmse"):
            close(actual[key], claimed[key], f"B1 {key}")
    matched = [row for row in result["confirmation"]
               if row["candidate"].split("/")[0] in BALANCED_FAMILIES]
    if (result["matched_family_confirmation"] != matched
            or result["selected"] != computed[0]["candidate"]
            or result["matched_family_selected"] != matched[0]["candidate"]):
        raise ValueError("B1 common-grid or overall selection does not reproduce")
    return {"key": "B1", "base": BALANCED_STUDY.as_posix(), "result": result,
            "protocol": protocol, "manifest": manifest, "fits": tables["confirmation"],
            "screening": tables["screening"]}


def balanced_model_name(candidate):
    group = candidate.split("/")[0]
    return {
        "multiscale_residual_mixer": "MIRA Mixer (ours)",
        "regime_linear_moe": "MIRA Regime Linear MoE (ours)",
        "spectral_regime_moe": "Spectral Regime MoE ([M²FMoE-inspired](https://arxiv.org/abs/2601.08631))",
        "progressive_patch_mixer": "Progressive Patch Mixer ([SEMixer-inspired](https://arxiv.org/abs/2602.16220))",
        "spectral_patch_moe": "Spectral Patch MoE (M²FMoE + SEMixer-inspired)",
        "reference_initial_mixer": "MIRA Mixer (protected H1 recipe)",
        "reference_stage2_moe": "MIRA Regime Linear MoE (protected H2 recipe)",
        "reference_spectral_patch_trial3": "Spectral Patch MoE (protected H3 #3 recipe)",
    }[group]


def balanced_records(study):
    if study is None:
        return []
    records = []
    for row in study["result"]["confirmation"]:
        candidate = row["candidate"]
        group, recipe = candidate.split("/")
        records.append({
            "experiment": "B1", "candidate": candidate, "group": group, "recipe": recipe,
            "comparison_group": "common_grid" if group in BALANCED_FAMILIES else "protected_reference",
            "model": balanced_model_name(candidate),
            "architecture": study["protocol"]["resolved_candidates"][group][recipe]["architecture"],
            "parameters": row["parameter_count"], "fits": row["fits"],
            "validation_rank_ic": row["mean_validation_rank_ic"],
            "validation_rank_ic_sd": row["std_across_fold_seeds"],
            "validation_rmse": row["mean_validation_rmse"],
            "selected": candidate == study["result"]["selected"],
            "matched_family_selected": candidate == study["result"]["matched_family_selected"],
            "test": None, "source": f"{study['base']}/result.json",
        })
    return records


def balanced_fold_means(study, candidate):
    return {fold["id"]: statistics.mean(float(row["rank_ic"]) for row in study["fits"]
                                        if row["candidate"] == candidate and row["fold"] == fold["id"])
            for fold in study["protocol"]["folds"]}


def balanced_comparison(study, prefix=""):
    result = study["result"]
    matched = result["matched_family_confirmation"][0]
    runner_up = result["matched_family_confirmation"][1]
    protected = next(row for row in result["confirmation"]
                     if row["candidate"].split("/")[0] in BALANCED_REFERENCES)
    difference = matched["mean_validation_rank_ic"] - protected["mean_validation_rank_ic"]
    margin = matched["mean_validation_rank_ic"] - runner_up["mean_validation_rank_ic"]
    winner_folds = balanced_fold_means(study, matched["candidate"])
    runner_up_folds = balanced_fold_means(study, runner_up["candidate"])
    fold_differences = [winner_folds[fold] - runner_up_folds[fold] for fold in winner_folds]
    fold_note = ("Their mean ordering reversed between folds. "
                 if min(fold_differences) < 0 < max(fold_differences) else "")
    return (
        "**B1 balanced family comparison (1d; validation only):** "
        f"The common-grid winner was {balanced_model_name(matched['candidate'])} "
        f"at {matched['mean_validation_rank_ic']:.6f} Rank IC, "
        f"{margin:+.6f} above {balanced_model_name(runner_up['candidate'])}. "
        f"{fold_note}The best protected recipe was "
        f"{balanced_model_name(protected['candidate'])} at {protected['mean_validation_rank_ic']:.6f}; "
        f"the difference (common-grid minus protected) was {difference:+.6f}. "
        "All 120 fits were verified. Equal new search budgets apply to the five common-grid families; "
        "protected recipes retain their earlier search history. These reused validation folds are "
        "not fresh market evidence. No B1 test or portfolio result was evaluated. "
        f"[Design and scope]({prefix}docs/balanced-family-validation.md) · "
        f"[All recipes and retained evidence]({prefix}{study['base']}/RESULTS.md)."
    )


def balanced_details(study):
    rows = []
    for row in balanced_records(study):
        group = "Common grid" if row["comparison_group"] == "common_grid" else "Protected reference"
        folds = balanced_fold_means(study, row["candidate"])
        rows.append((group, row["model"], row["recipe"], f"{row['parameters']:,}",
                     f"{row['validation_rank_ic']:.6f} ± {row['validation_rank_ic_sd']:.6f}",
                     *(number(value) for value in folds.values()),
                     number(row["validation_rmse"]), row["fits"]))
    return "\n\n".join([
        "## B1 — balanced family validation",
        balanced_comparison(study, "../"),
        markdown_table(["Comparison", "Model / origin", "Selected recipe", "Parameters",
                        "Validation Rank IC, mean ± SD", "Fold 0 Rank IC", "Fold 1 Rank IC",
                        "Validation RMSE", "Fits"], rows, range(3, 9)),
        "Each confirmed candidate completed two folds × five seeds × twelve epochs. "
        "The common grid screened four recipes per family on both folds at six epochs with seed 42. "
        "Parameter counts and computation differ between architectures. Fold/seed SD describes "
        "dispersion on shared dates, not a confidence interval. Family selection compares complete "
        "recipes; only the selected recipe per family received five-seed confirmation, so these "
        "results do not isolate a general optimizer or loss advantage. The protected H3 trial-3 recipe "
        "is newly confirmed in B1; its earlier H3 row retains its screen-only identity. "
        "Checkpoint hashes and numerical scores were verified; prediction inference was not replayed.",
    ])


def sources(study, prefix="../"):
    base = prefix + study["base"]
    fit_file = "validation_fits.csv" if study["base"] == PART4.as_posix() else "confirmation.csv"
    links = [("Result", "result.json"), ("Protocol", "protocol.json"),
             ("Selection lock", "selection_lock.json"), ("Validation fits", fit_file),
             ("Manifest", "manifest.json")]
    return " · ".join(f"[{label}]({base}/{file})" for label, file in links)


def hpo_name(study, candidate):
    if candidate == "zero_return":
        return "Zero-return forecast"
    config = study["shortlist"]["candidates"][candidate]
    name = ARCHITECTURES.get(config["architecture"], config["architecture"])
    references = {"reference_stage2_moe": "H2 recipe", "reference_initial_mixer": "H1 recipe"}
    if candidate in references:
        suffix = references[candidate]
        if candidate == study["result"]["selected"]:
            suffix += "; selected"
        return f"{name} ({suffix})"
    suffix = "selected" if candidate == study["result"]["selected"] else "control"
    if candidate not in {study["result"]["selected"], "incumbent"}:
        suffix = candidate
    return f"{name} ({suffix})"


def cited_model(name, architecture, prefix="../"):
    """Cite papers directly, while identifying local designs honestly."""
    label, url = MODEL_REFERENCES.get(
        architecture, ("MIRA design", "docs/model-provenance.md#mira-mixer-and-moe-designs")
    )
    if not url.startswith("https://"):
        url = prefix + url
    return f"{name} [{label}]({url})"


def unified_records(part4, hpos):
    """Retain experiment and selection identity instead of ranking across studies."""
    import numpy as np

    records = []
    for study in hpos:
        result = study["result"]
        for rank in result["validation_ranking"]:
            candidate = rank["candidate"]
            config = study["shortlist"]["candidates"][candidate]
            records.append({
                "experiment": study["key"], "candidate": candidate,
                "model": hpo_name(study, candidate), "architecture": config["architecture"],
                "parameters": rank["parameter_count"],
                "validation_rank_ic": rank["mean_validation_rank_ic"],
                "validation_rank_ic_sd": rank["std_across_fold_seeds"],
                "validation_rmse": rank["mean_validation_rmse"],
                "selected": candidate == result["selected"],
                "test": result["test"].get(candidate),
                "source": f"{study['base']}/result.json",
            })
        records.append({
            "experiment": study["key"], "candidate": "zero_return",
            "model": "Zero return", "architecture": None, "parameters": 0,
            "validation_rank_ic": None, "validation_rank_ic_sd": None,
            "validation_rmse": None, "selected": False,
            "test": result["test"]["zero_return"], "source": f"{study['base']}/result.json",
        })
    result = part4["result"]
    for rank in result["validation_ranking"]:
        arm = rank["arm"]
        records.append({
            "experiment": "P4", "candidate": arm, "model": NAMES[arm],
            "architecture": "transformer" if arm == "transformer" else "mira_part4",
            "parameters": rank["parameter_count"],
            "validation_rank_ic": rank["mean_validation_rank_ic"],
            "validation_rank_ic_sd": rank["std_fold_seed_rank_ic"],
            "validation_rmse": rank["mean_validation_rmse"],
            "selected": arm == result["selected"], "test": result["test"][arm],
            "source": f"{part4['base']}/result.json",
        })
    selected = result["test"][result["selected"]]
    zero_source = f"{part4['base']}/evaluation/{result['selected']}_predictions.csv.gz"
    with gzip.open(ROOT / zero_source, "rt", encoding="utf-8", newline="") as handle:
        labels = [float(row["label_return_1d"]) for row in csv.DictReader(handle)
                  if row["label_return_1d"] and math.isfinite(float(row["label_return_1d"]))]
    if len(labels) != selected["evaluated_count"]:
        raise ValueError("Part 4 zero baseline coverage changed")
    # Match the frozen scorer's float32 label reduction; decimal CSV parsing alone
    # otherwise changes the reduction precision, although not the displayed result.
    zero_labels = np.asarray(labels, dtype=np.float32)
    close(float(np.sqrt(np.mean(zero_labels ** 2))),
          selected["zero_return_rmse"], "Part 4 zero-return RMSE")
    records.append({
        "experiment": "P4", "candidate": "zero_return", "model": "Zero return",
        "architecture": None, "parameters": 0, "validation_rank_ic": None,
        "validation_rank_ic_sd": None, "validation_rmse": None, "selected": False,
        "test": {"ic": None, "rank_ic": None, "rmse": selected["zero_return_rmse"],
                 "mae": float(np.mean(np.abs(zero_labels))),
                 "zero_return_rmse": selected["zero_return_rmse"]},
        "source": zero_source,
    })
    return records


def unified_table(part4, hpos, *, prefix="../"):
    rows = []
    for record in unified_records(part4, hpos):
        test = record["test"] or {}
        name = record["model"]
        if record["selected"]:
            name = f"**{name}†**"
        if record["architecture"]:
            name = cited_model(name, record["architecture"], prefix)
        validation = (f"{record['validation_rank_ic']:.6f} ± {record['validation_rank_ic_sd']:.6f}"
                      if record["validation_rank_ic"] is not None else "—")
        common = (f"[{record['experiment']}]({prefix}{record['source']})", name,
                  f"{record['parameters']:,}", validation, number(record["validation_rmse"]))
        gain = ("Reference" if record["candidate"] == "zero_return" else
                f"{rmse_gain(test):+.3f}%" if test else "—")
        metrics = (number(test.get("ic")), number(test.get("rank_ic")),
                   number(test.get("rmse")), number(test.get("mae")), gain)
        rows.append((*common, *metrics))
    headers = ["Experiment", "Model / source", "Parameters", "Validation Rank IC, mean ± SD ↑",
               "Validation RMSE ↓", "Test IC ↑", "Test Rank IC ↑", "Test RMSE ↓", "Test MAE ↓",
               "RMSE gain vs zero ↑"]
    return markdown_table(headers, rows, range(2, len(headers)))


def unified_notes(prefix="../"):
    return (
        "† Validation-selected within its experiment. Rows are grouped by experiment and retain "
        "validation order so the common metrics remain tied to their training and data "
        "protocols. **— means undefined or not evaluated, never zero.** HPO finalists without "
        "test evaluation retain their validation metrics. SD is the population variation across "
        "fold/seed fits, not a confidence interval. Parameters are counted per seed model; "
        "test predictions average the final-fold seeds listed in the experiment key. "
        "IC and Rank IC are mean daily cross-sectional "
        "Pearson and Spearman correlations. RMSE/MAE are in fractional-return units. RMSE gain is "
        "`100 × (1 − model RMSE / that experiment's zero-return RMSE)`; positive means lower error. "
        "Citations identify paper-derived mechanisms; [model provenance]"
        f"({prefix}docs/model-provenance.md) distinguishes local MIRA designs, adaptations and "
        "official pretrained models."
    )


def reference_comparison_text(study):
    comparisons = study["result"].get("reference_comparisons", {})
    if not comparisons:
        return []
    text = ["Retrained recipe references use this experiment's confirmation budget. "]
    for candidate, interval in comparisons.items():
        text.append(
            f"Selected minus {hpo_name(study, candidate)}: "
            f"**{interval['mean_difference']:+.6f}** test Rank IC, exploratory 95% interval "
            f"**[{interval['lower_95']:+.6f}, {interval['upper_95']:+.6f}]**. "
        )
    text.append("These paired intervals are unadjusted for repeated searches and historical reuse.")
    return ["".join(text)]


def research2026_outcome(study):
    if study["key"] != "H3":
        return []
    result = study["result"]
    ranks = {row["candidate"]: row for row in result["validation_ranking"]}
    references = set(study["config"].get("reference_candidates", {}))
    new_candidates = [row for row in result["validation_ranking"]
                      if row["candidate"] not in references | {"incumbent"}]
    selected = result["selected"]
    rank = ranks[selected]
    validation = (f"**No 2026 hybrid upgrade was confirmed in H3.** Validation selected "
                  f"**{hpo_name(study, selected)}**, with mean Rank IC "
                  f"**{rank['mean_validation_rank_ic']:.6f} ± {rank['std_across_fold_seeds']:.6f}**. "
                  "The two confirmed new candidates were Progressive Patch Mixers: ")
    validation += "; ".join(
        f"`{row['candidate']}` at **{row['mean_validation_rank_ic']:.6f}**"
        for row in new_candidates)
    validation += (
        ". Both ranked below the retrained original Mixer and Stage 2 MoE references. "
        "No spectral-family candidate advanced to confirmation in this bounded search. "
        "The new finalists have validation evidence only; their historical test cells remain —.")
    leader = max((candidate for candidate, metrics in result["test"].items()
                  if metrics["rank_ic"] is not None), key=lambda candidate: result["test"][candidate]["rank_ic"])
    testing = (f"**Validation selection and the historical test leader differ.** The selected "
               f"Mixer's test Rank IC is **{result['test'][selected]['rank_ic']:.6f}**; "
               f"**{hpo_name(study, leader)}** has the highest observed test Rank IC "
               f"(**{result['test'][leader]['rank_ic']:.6f}**) among the evaluated H3 forecasts. "
               "The locked selection remains the Mixer. The MoE's stronger historical forecasts "
               "describe this reused interval and do not trigger reselection. "
               "H3's MoE and Transformer repeat the H2 recipes on the same market dates; their "
               "reproduced metrics do not add an independent evaluation period.")
    return [validation, testing]


def load_backtests(hpos):
    studies = {study["key"]: study for study in hpos}
    backtests = []
    for key, base in BACKTESTS:
        if not (ROOT / base).exists():
            continue
        if key not in studies:
            raise ValueError(f"Backtest has no verified forecast study: {key}")
        verify_manifest(base)
        result, protocol = read_json(base / "result.json"), read_json(base / "protocol.json")
        study = studies[key]
        if result["status"] != "completed" or result["selected"] != study["result"]["selected"]:
            raise ValueError(f"Backtest selection or completion changed: {base}")
        if digest(ROOT / base / "protocol.json") != result["protocol_sha256"]:
            raise ValueError(f"Backtest protocol hash changed: {base}")
        if protocol["source_study_identity_sha256"] != study["protocol"]["identity_sha256"]:
            raise ValueError(f"Backtest references a different study: {base}")
        if protocol["selection_lock_sha256"] != study["result"]["selection_lock_sha256"]:
            raise ValueError(f"Backtest references a different selection lock: {base}")
        for name, record in protocol["input_files"].items():
            source = ROOT / study["base"] / name
            if source.stat().st_size != record["bytes"] or digest(source) != record["sha256"]:
                raise ValueError(f"Backtest forecast input changed: {source}")
        for candidate, value in result["candidates"].items():
            if value["forecast_metrics"] != study["result"]["test"].get(candidate):
                raise ValueError(f"Backtest forecast metrics changed: {key}/{candidate}")
            if value["account_audit"]["status"] != "passed":
                raise ValueError(f"Backtest account reconciliation did not pass: {key}/{candidate}")
        backtests.append({"key": key, "base": base.as_posix(), "result": result,
                          "protocol": protocol, "study": study})
    return backtests


def backtest_section(backtests, prefix="../", level="##"):
    if not backtests:
        return []
    rows, links = [], []
    for backtest in backtests:
        base, study = prefix + backtest["base"], backtest["study"]
        for candidate, value in backtest["result"]["candidates"].items():
            portfolio = value["portfolio"]
            name = f"[{hpo_name(study, candidate)}]({base}/{candidate}/qlib/report.html)"
            if value["validation_selected"]:
                name = f"**{name}†**"
            rows.append((f"[{backtest['key']}]({base}/result.json)", name,
                         f"{portfolio['portfolio_start']}–{portfolio['portfolio_end']}",
                         f"{100 * portfolio['gross_cumulative_return']:+.3f}%",
                         f"{100 * portfolio['net_cumulative_return']:+.3f}%",
                         f"{100 * portfolio['benchmark_cumulative_return']:+.3f}%",
                         f"{100 * portfolio['net_minus_benchmark_total_return']:+.3f} pp",
                         f"{100 * portfolio['compounded_net_max_drawdown']:.3f}%",
                         f"{100 * portfolio['mean_daily_turnover']:.3f}%"))
        selected = backtest["result"]["selected"]
        links.append(f"**{backtest['key']}**: [Selected-model interactive Qlib report]"
                     f"({base}/{selected}/qlib/report.html) · [All portfolios and figures]"
                     f"({base}/README.md) · [Execution protocol]({base}/protocol.json) · "
                     f"[Manifest]({base}/manifest.json)")
        order_audit = Path("reports/backtests/stage2_transactions_20261201/result.json")
        if backtest["key"] == "H2" and (ROOT / order_audit).exists():
            links[-1] += f" · [Native order and fee reconciliation]({prefix}{order_audit.as_posix()})"
    latest = backtests[0]
    selected = latest["result"]["selected"]
    value = latest["result"]["candidates"][selected]
    portfolio = value["portfolio"]
    leader = max(latest["result"]["candidates"], key=lambda candidate:
                 latest["result"]["candidates"][candidate]["portfolio"]["net_cumulative_return"])
    outcome = (f"The {latest['key']} validation-selected forecast has **{100 * portfolio['net_cumulative_return']:+.3f}% "
               f"net return** over {portfolio['portfolio_days']} portfolio days and "
               f"**{100 * portfolio['net_minus_benchmark_total_return']:+.3f} percentage points** "
               "relative to CSI300. ")
    if portfolio["net_cumulative_return"] < 0:
        outcome += "**It lost money over this historical interval.** "
    if leader != selected:
        leader_portfolio = latest["result"]["candidates"][leader]["portfolio"]
        outcome += (f"The highest observed net return in {latest['key']} belongs to "
                    f"**{hpo_name(latest['study'], leader)}** at "
                    f"**{100 * leader_portfolio['net_cumulative_return']:+.3f}%**. ")
    outcome += "Selection remains the locked validation choice; portfolio returns do not rerank candidates."
    sections = [f"{level} Historical portfolio backtests and native Qlib charts", outcome,
        markdown_table(["Experiment", "Forecast", "Portfolio dates", "Gross return", "Net return",
                        "CSI300 return", "Net − CSI300", "Net max drawdown", "Mean daily turnover"],
                       rows, range(3, 9)),
        "† Validation-selected. The table compounds daily returns and includes initial capital in "
        "drawdown. Turnover counts both buys and sells and includes the initial purchases. "
        "Shared execution: Qlib Top50/Drop5, risk setting 0.95 (realized exposure varies), "
        "RMB100 million starting "
        "account, next-close execution, 5/15 basis-point entry/exit fees, RMB5 minimum fee, "
        "100-share lots, the 9.5% price-limit proxy and blocked suspensions. Final holdings are "
        "marked to market. Native account reconciliation passed for each reported portfolio.",
        "**Qlib's native portfolio figures accumulate daily returns additively.** Their risk "
        "analysis uses 238 sessions per year in this installation. The table above uses compounded "
        "returns, so the chart's endpoint follows a different return convention. Score-quintile "
        "returns are forecast-label diagnostics before costs. See the "
        f"[backtest guide]({prefix}docs/hpo-qlib-backtest.md) for definitions and reproduction.",
        *links,
        f"![Native Qlib portfolio diagnostics for the {latest['key']} validation-selected model]"
        f"({prefix}{latest['base']}/{selected}/qlib/portfolio.png)",
        *([f"![Native Qlib portfolio diagnostics for the {latest['key']} historical return leader; "
           f"the validation selection is unchanged]({prefix}{latest['base']}/{leader}/qlib/portfolio.png)"]
          if leader != selected else []),
        "These short, previously inspected simulations do not establish prospective profitability. "
        "The execution model has no liquidity or market-impact component; adjusted prices and "
        "historical membership are not certified point-in-time snapshots. Source-gap holdings "
        "audits and the complete native chart provenance are retained with each portfolio."]
    return sections


def hpo_details(study):
    result, config = study["result"], study["config"]
    selected = result["test"][result["selected"]]
    interval = result["rank_ic_difference_block_bootstrap"]
    budget = (f"{config['n_trials']} trials; {config['max_epochs']}-epoch screening; "
              f"{config['confirmation_epochs']}-epoch confirmation, "
              f"{config['validation_folds']} folds × {len(config['confirmation_seeds'])} seeds. "
              f"{len(study['fits'])} confirmation fits. "
              f"Trial outcomes: {study['shortlist']['trial_states'].get('COMPLETE', 0)} complete, "
              f"{study['shortlist']['trial_states'].get('PRUNED', 0)} pruned.")
    cfg = result["best_config"]
    architecture_notes = {
        "regime_linear_moe": "3 linear experts; configured depth counts hidden gate layers",
        "multiscale_residual_mixer": "Configured depth counts unique Mixer blocks",
        "transformer": "Configured depth counts temporal Transformer encoder layers",
        "spectral_regime_moe": "Local frequency/wavelet views and regime-conditioned experts; see model provenance",
        "progressive_patch_mixer": "Local patch interaction and progressive temporal mixing; see model provenance",
        "spectral_patch_moe": "Local combination of spectral experts and progressive patch mixing; see model provenance",
    }
    recipe = markdown_table(["Selected recipe", "Value"], [
        ("Candidate / architecture", f"`{result['selected']}` / `{cfg['architecture']}`"),
        ("Width / configured depth / lookback", f"{cfg['d_model']} / {cfg['num_layers']} / {cfg['sequence_length']}"),
        ("Active architecture", architecture_notes.get(cfg["architecture"], cfg["architecture"])),
        ("Optimizer / loss", f"`{cfg['optimizer']}` / `{cfg['loss']}`"),
        ("AdamW or RAdam learning rate", f"{cfg['lr']:.10f}"),
        *(([("Muon learning rate", f"{cfg['muon_lr']:.10f}")]) if cfg["optimizer"] == "muon" else []),
        ("Optimizer betas / Huber delta (standardized target)",
         f"({cfg['beta1']}, {cfg['beta2']}) / {cfg['huber_delta']:.8f}"),
        ("Batch size / dropout / weight decay", f"{cfg['batch_size']} / {cfg['dropout']:.4g} / {cfg['weight_decay']:.8g}"),
        ("Schedule / gradient clipping", f"`{cfg['schedule']}` / {cfg['grad_clip']}"),
        *[(f"Architecture: {key}", f"`{value}`")
          for key, value in sorted(cfg.get("architecture_kwargs", {}).items())],
    ])
    return "\n\n".join([
        f"## {study['key']}: {study['title']}", budget,
        *research2026_outcome(study),
        f"Test: **{period(result)}**, {selected['rank_ic_days']} sessions; "
        f"{selected['evaluated_count']:,} observed labels from {selected['prediction_count']:,} forecasts "
        f"({selected['unavailable_label_count']} unavailable labels). "
        f"Test forecasts average the {len(config['confirmation_seeds'])} final-fold seeds. "
        "One-day targets use the original two-session boundary purge and sample batching. "
        "The Transformer shares confirmation epochs, folds and seeds. Candidate batch sizes "
        "and optimization settings can differ, so this is not an optimizer-step-matched ablation.",
        "All candidate validation results and available historical test metrics appear in the "
        "[unified one-day table](#unified-one-day-results). Validation selects the candidate and "
        "checkpoint. Test-evaluated learned candidates: " + ", ".join(
            f"`{candidate}`" for candidate in result["test"] if candidate != "zero_return") + ". "
        "The shared dates and overlapping training periods mean fold/seed fits are not "
        "independent market samples.",
        f"Selected minus Transformer paired daily Rank IC: **{interval['mean_difference']:+.6f}**, "
        f"exploratory 95% interval **[{interval['lower_95']:+.6f}, {interval['upper_95']:+.6f}]** "
        f"({interval['days']} dates, {interval['block_sessions']}-session circular blocks, "
        f"{interval['draws']:,} draws, seed {interval['seed']}). "
        "This interval does not account for prior historical reuse or repeated searches.",
        *reference_comparison_text(study),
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
        rows.append((f"**{study['key']}** · [{study['title']}]({prefix}{study['base']}/MODEL_CARD.md)",
                     f"{cfg['n_trials']} trials; {len(study['fits'])} confirmation fits",
                     f"{cfg['confirmation_epochs']} epochs · {len(cfg['confirmation_seeds'])} seeds",
                     period(result), hpo_name(study, result["selected"])))
    cfg, result = part4["protocol"]["config"], part4["result"]
    rows.append((f"**P4** · [Part 4 matched ablations]({prefix}docs/part4-full-results.md)",
                 f"9 variants; {result['total_fits']} fits", f"{cfg['epochs']} epochs · {len(cfg['seeds'])} seeds",
                 period(result), NAMES[result["selected"]]))
    return markdown_table(["Experiment key / study", "Search / confirmation", "Per-fit confirmation budget",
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
        "The 10-day target needs an 11-session purge and moves the final signal date back to "
        "11 November; its final labels are observed by 26 November. "
        f"Validation averages ten individual fold/seed fits. Test averages the {len(cfg['seeds'])} "
        "final-fold seed forecasts in raw-return units.",
        "The nine variants and their shared zero-return baseline appear under **P4** in the "
        "[unified one-day table](#unified-one-day-results). The figure below displays the same "
        "validation variation, historical ranking and error metrics for the matched ablation.",
        "![Part 4 validation variation, test ranking and error against zero](assets/results/part4-scorecard.svg)",
        f"**Selection and descriptive leaders differ.** Validation selected **{NAMES[result['selected']]}**. "
        f"The highest observed test Rank IC is **{NAMES[rank_leader]}** "
        f"({result['test'][rank_leader]['rank_ic']:.6f}); the lowest RMSE is **{NAMES[rmse_leader]}** "
        f"({result['test'][rmse_leader]['rmse']:.6f}, {rmse_gain(result['test'][rmse_leader]):.3f}% "
        "better than zero). The historical test leaders do not replace the locked validation selection.",
    ]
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


def render_overview(part4, hpos, audit, comparison, backtests=(), balanced=None, temporal_rl=None):
    paragraphs = [
        "# MIRA — verified research results",
        "**Multiscale Investment Research Architecture**",
        "One table brings together the same one-day forecasting metrics from the completed HPO "
        "and full Part 4 experiments, including all confirmation candidates and matched ablations. Every numerical "
        "table is generated from saved evidence. All studies use the verified "
        "26 November 2026 chenditc Qlib snapshot and historical CSI300 membership; their "
        "training budgets, test dates and batching contracts differ.",
        *(["## Latest temporal generalization and RL selection",
           *temporal_rl_highlights(temporal_rl, "../")] if temporal_rl is not None else []),
        "## Experiment key and budgets", study_index(part4, hpos),
        "The experiment column preserves the data and training contract behind each row. "
        "Part 4 uses an earlier test interval to observe the 10-day target. HPO studies can share test "
        "dates while differing in searches, confirmation epochs and ensemble sizes. The "
        "combined table supports inspection across experiments; causal architecture or "
        "optimizer comparisons require matched rows within an experiment.",
        "All test intervals were previously inspected in related research. These are "
        "exploratory forecasting results; they do not establish prospective generalization "
        "or cost-adjusted portfolio profitability.",
        "## Unified one-day results", unified_table(part4, hpos), unified_notes(),
    ]
    paragraphs += [hpo_details(study) for study in hpos]
    if balanced is not None:
        paragraphs.append(balanced_details(balanced))
    if comparison:
        paragraphs.append(cross_study_text(comparison))
    paragraphs += backtest_section(backtests)
    paragraphs.append(render_part4_details(part4, audit))
    recovered_panel = ROOT / "docs/panel-five-day-recovered.md"
    if recovered_panel.is_file():
        paragraphs.append(recovered_panel.read_text(encoding="utf-8").strip())
    matched_controls = ROOT / "docs/matched-controls-verified.md"
    if matched_controls.is_file():
        paragraphs.append(matched_controls.read_text(encoding="utf-8").strip())
    paragraphs.append("[All 24 H3 screening trials and family outcomes](2026-hybrid-results.md) · [Independent MIRA-R validation-only optimization](mira-r-validation-search.md)")
    paragraphs += [
        "## Reproduce the report",
        "```bash\npython scripts/render_results_overview.py\n```",
        "The script verifies SHA-256 and file sizes against each frozen study manifest, "
        "checks the selection lock and recomputes validation mean/SD/RMSE from fit records "
        "before rendering. It does not modify evidence or rerun training. "
        "[Machine-readable report data](assets/results/overview-data.json) contains exact "
        "reported results and source-file hashes. Figure error bars are explicitly labeled "
        "as fold/seed SD or paired bootstrap intervals; the two quantities are different. "
        "Pass `--refresh-figures` to redraw the unchanged Part 4 figures with the installed "
        "Matplotlib version; existing figure assets are otherwise preserved.",
        "Full model/data verification remains available through the original "
        "[Part 4 verifier](part4-full-results.md#interpretation-and-evidence) and "
        "[HPO evidence workflow](hyperparameter-search.md). The next research decision "
        "should be based on new chronological validation evidence, with the configuration "
        "locked before a fresh final evaluation. The broader [Stage 3 architecture search proposal]"
        "(architecture-search-stage3.md) records further comparisons; only evidence-backed experiments "
        "listed above are included in the result table.",
    ]
    return "\n\n".join(paragraphs) + "\n"


def render_readme_results(part4, hpos, comparison, backtests=(), balanced=None, temporal_rl=None):
    """Compact landing-page scorecard; detailed reports preserve all experiments."""
    studies = {study["key"]: study for study in hpos}
    h3, h2, h1 = (studies[key]["result"] for key in ("H3", "H2", "H1"))
    trials = read_json(Path(studies["H3"]["base"]) / "trials.json")["trials"]
    panel = read_json(Path("reports/panel-five-day/recovered-46643405097.json"))
    matched = read_json(Path("reports/matched-controls/audit-46731189252.json"))
    opt = read_json(Path("reports/mira-r-validation/audit-46649158561.json"))
    if matched["status"] != "passed" or opt["status"] != "complete_independently_audited_validation_only":
        raise ValueError("Compact scorecard requires the independent audits")
    if panel["validation"]["verified_fits"] != 42:
        raise ValueError("Panel fit roster is incomplete")
    rows = []

    def add(study, name, params, screen, valid, ic, rank_ic, rmse):
        rows.append((study, name, "—" if params is None else f"{params:,}",
                     *(number(v) for v in (screen, valid, ic, rank_ic, rmse))))

    def hpo_row(study, result, key, name, screen=None):
        rank = next(row for row in result["validation_ranking"] if row["candidate"] == key)
        metrics = result["test"].get(key, {})
        add(study, name, rank["parameter_count"], screen, rank["mean_validation_rank_ic"],
            metrics.get("ic"), metrics.get("rank_ic"), metrics.get("rmse"))

    hpo_row("H2/H3 · 1d", h2, h2["selected"], "MIRA Regime Linear MoE (ours; H2 selected)")
    hpo_row("H3 · 1d", h3, h3["selected"], "MIRA Mixer (ours; H3 selected)")
    hpo_row("H1 · 1d", h1, h1["selected"], "MIRA Mixer (ours; H1 selected)")
    hpo_row("H2/H3 · 1d", h3, "incumbent", "Transformer control")
    for n in (15, 16):
        trial = next(t for t in trials if t["number"] == n)
        name = f"Progressive Patch Mixer #{n} ([SEMixer-inspired](https://arxiv.org/abs/2602.16220))"
        hpo_row("H3 · 1d", h3, f"trial-{n:04d}", name, trial["value"])
    for architecture, name in (("spectral_regime_moe", "Spectral Regime MoE"),
                               ("spectral_patch_moe", "Spectral Patch MoE")):
        best = max((t for t in trials if t["state"] == "COMPLETE"
                    and t["attributes"]["config"]["architecture"] == architecture),
                   key=lambda t: (t["value"], -t["number"]))
        origin = "[M²FMoE-inspired](https://arxiv.org/abs/2601.08631)"
        if architecture == "spectral_patch_moe":
            origin = "[M²FMoE + SEMixer-inspired](docs/model-provenance.md#2026-research-hybrids)"
        add("H3 · 1d", f"{name} #{best['number']} ({origin})", best["attributes"]["parameter_count"],
            best["value"], None, None, None, None)
    b1_records = balanced_records(balanced)
    for comparison_group, label in (("common_grid", "B1 grid · 1d"),
                                     ("protected_reference", "B1 protected · 1d")):
        for record in b1_records:
            if record["comparison_group"] == comparison_group:
                add(label, record["model"], record["parameters"], None,
                    record["validation_rank_ic"], None, None, None)
    one = matched["one_day"]
    ridge = next(x for x in one["validation"]["ridge"]
                 if x["alpha"] == one["validation"]["ridge_selected_alpha"])
    for key, label, val in (("lightgbm", "LightGBM", one["validation"]["lightgbm"]["rank_ic"]),
                            ("ridge", "Ridge", ridge["rank_ic"]), ("zero_return", "Zero return", None)):
        metrics = one["test_metrics"][key]
        add("H2 control · 1d", label, 0 if key == "zero_return" else None, None, val,
            metrics.get("ic"), metrics.get("rank_ic"), metrics.get("rmse"))
    stockmamba = "[StockMamba-inspired](https://doi.org/10.3390/math14111859)"
    names = {
        "mira_r": "MIRA-R (ours; selected)",
        "mixer": "MIRA Multiscale Residual Mixer (ours)",
        "moe": "MIRA Regime Linear MoE (ours)",
        "static_gate": "Static market gate (local control)",
        "linear": "Multiscale linear (local control)",
        "stockmamba_inspired_rank": f"{stockmamba} · rank",
        "stockmamba_inspired_mse": f"{stockmamba} · MSE",
    }
    for row in panel["rows"]:
        add("Panel · 5d", names[row["model"]], row["parameters"], None,
            row["validation_rank_ic"], row["ic"], row["rank_ic"], row["rmse"])
    add("Panel · 5d", "Zero return", 0, None, None, None, None, panel["test"]["zero_return_rmse"])
    winner = next(row for row in opt["confirmation"] if row["model"] == opt["selected"])
    add("R-search · 5d", "MIRA-R (ours; validation-selected)", winner["parameters"], None,
        winner["rank_ic"], None, None, None)
    table = markdown_table(["Study / horizon", "Model / origin", "Params", "Screen Rank IC",
                            "Validation Rank IC", "Test IC", "Test Rank IC", "Test RMSE"],
                           rows, range(2, 8))
    h3_valid = {row["candidate"]: row["mean_validation_rank_ic"]
                for row in h3["validation_ranking"]}
    panel_models = {row["model"]: row for row in panel["rows"]}
    mira_r = panel_models["mira_r"]
    stock_rank = panel_models["stockmamba_inspired_rank"]
    portfolio = next(run["result"] for run in backtests if run["key"] == "H3")
    pp = portfolio["candidates"][portfolio["selected"]]["portfolio"]
    mo = portfolio["candidates"]["reference_stage2_moe"]["portfolio"]
    spectral_scope = (
        "The spectral families were unconfirmed within H3; B1 reports their subsequent confirmation. "
        if balanced is not None else "The spectral families await confirmation. "
    )
    paragraphs = [
        "## Current verified results",
        "<!-- Generated by scripts/render_results_overview.py. -->",
        "All results use the frozen 26 November 2026 chenditc snapshot and historical CSI300 "
        "membership. MIRA retains 157 factors; the direct official Qlib controls use 158. "
        "One-day and five-day targets differ; rows are not a global ranking."
        if temporal_rl is not None else
        "All results use the frozen 26 November 2026 chenditc snapshot and historical CSI300 membership (157 factors). One-day and five-day targets differ; rows are not a global ranking.",
        *temporal_rl_highlights(temporal_rl),
        "<a id=\"unified-one-day-results\"></a>",
        table,
        "**Screen** = single-seed, latest-fold completed H3 trial. **Validation** = mean across registered confirmation fits unless marked H2 control (one final fold). **—** means not evaluated, undefined or not applicable, never zero. H2 and H3 reproduced the same MoE/Transformer metrics on the same dates; these are shown once. H3's new hybrid finalists did not win validation, so their test scores were never evaluated.",
        "**Our models vs 2026 paper-inspired models (1d):** In H3's two-fold, five-seed confirmation, "
        f"MIRA Mixer scored {h3_valid['reference_initial_mixer']:.6f} validation Rank IC versus "
        f"{h3_valid['trial-0015']:.6f} and {h3_valid['trial-0016']:.6f} for the SEMixer-inspired "
        f"patch finalists; the MIRA MoE reference scored {h3_valid['reference_stage2_moe']:.6f}. "
        f"Mixer's lead over the best confirmed patch variant was "
        f"{h3_valid['reference_initial_mixer'] - h3_valid['trial-0015']:+.6f}. "
        "These are descriptive averages for local adaptations. " + spectral_scope
        + "This experiment does not establish superiority to the original papers' models.",
        "H3 ran 24 trials (11 complete, 13 pruned): Spectral Regime MoE 1/3 completed, Progressive Patch Mixer 4/9, Spectral Patch MoE 5/11, Transformer 1/1. Only patch trials 15 and 16 advanced to two-fold, five-seed confirmation. [All 24 trials, paper sources and exact recipes](docs/2026-hybrid-results.md).",
        *([balanced_comparison(balanced)] if balanced is not None else []),
        "**Our models vs StockMamba-inspired models (5d):** Across the 42 recovered and audited fits, "
        f"MIRA-R won validation ({mira_r['validation_rank_ic']:.6f} versus "
        f"{stock_rank['validation_rank_ic']:.6f} for StockMamba-inspired rank), but its historical "
        f"test Rank IC was lower ({mira_r['rank_ic']:.6f} versus {stock_rank['rank_ic']:.6f}). "
        f"MIRA Mixer and MoE had test Rank IC of {panel_models['mixer']['rank_ic']:.6f} and "
        f"{panel_models['moe']['rank_ic']:.6f}; none of the seven learned arms beat zero-return RMSE. "
        "This was a recovered run. The separate 74-fit R-search retained the original MIRA-R recipe "
        "on validation only. [Matched panel and external paper scope](docs/stockmamba-panel-benchmark.md) "
        "· [Panel audit](docs/panel-five-day-recovered.md) "
        "· [R-search and all 12 challengers](docs/mira-r-validation-search.md).",
        f"**Native Qlib backtest (one-day, 41 portfolio days):** H3 selected Mixer net return {pp['net_cumulative_return'] * 100:.3f}%; H2 MoE recipe {mo['net_cumulative_return'] * 100:.3f}%; CSI300 {pp['benchmark_cumulative_return'] * 100:.3f}%. Both models lost money. [Mixer report](reports/backtests/research2026_20261201/reference_initial_mixer/qlib/report.html) · [MoE report](reports/backtests/research2026_20261201/reference_stage2_moe/qlib/report.html) · [Costs and execution](docs/hpo-qlib-backtest.md).",
        "**More evidence:** [All verified metrics and uncertainty](docs/results-overview.md) · [Balanced family protocol](docs/balanced-family-validation.md) · [90-fit Part 4 ablations and 1/5/10-day heads](docs/part4-full-results.md) · [Matched controls and paired intervals](docs/matched-controls-verified.md) · [Historical benchmarks](docs/research-history.md) · [Recovery and longer-history evidence gap](docs/research-recovery-status.md). The 240-session HPO is log-only and excluded from verified scores; Inkling market results are not established. Reused historical tests do not establish prospective performance or profitability.",
        "<!-- End generated results. -->",
    ]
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
    parser.add_argument("--refresh-figures", action="store_true", help="Redraw existing Part 4 figure assets")
    args = parser.parse_args()
    part4 = load_study(PART4, part4=True)
    audit = read_json(TRAINING_AUDIT)
    comparison = read_cross_study()
    if audit["status"] != "passed":
        raise ValueError("The independent Part 4 training audit did not pass")
    hpos = []
    for key, title, base in HPO_STUDIES:
        if not (ROOT / base).exists():
            continue
        study = load_study(base)
        if read_json(base / "audit.json")["status"] != "passed":
            raise ValueError(f"HPO numerical audit did not pass: {base}")
        study.update(key=key, title=title, config=read_json(base / "search_config.json"),
                     shortlist=read_json(base / "shortlist.json"))
        hpos.append(study)
    backtests = load_backtests(hpos)
    balanced = load_balanced_study()
    temporal_rl = load_temporal_rl_study()
    output = ROOT / "docs/assets/results"
    output.mkdir(parents=True, exist_ok=True)
    (ROOT / "docs/results-overview.md").write_text(
        render_overview(part4, hpos, audit, comparison, backtests, balanced, temporal_rl),
        encoding="utf-8")
    figure_names = [f"{stem}.{suffix}" for stem in ("part4-scorecard", "part4-ablation-intervals")
                    for suffix in ("svg", "png")]
    if args.refresh_figures or any(not (output / name).exists() for name in figure_names):
        render_figures(part4, output)
    provenance = {}
    for study in [part4, *hpos]:
        base = Path(study["base"])
        for name in ("result.json", "protocol.json", "manifest.json", "selection_lock.json"):
            provenance[(base / name).as_posix()] = digest(ROOT / base / name)
    provenance[TRAINING_AUDIT.as_posix()] = digest(ROOT / TRAINING_AUDIT)
    if comparison:
        provenance[CROSS_STUDY.as_posix()] = digest(ROOT / CROSS_STUDY)
    records = unified_records(part4, hpos)
    records.extend(balanced_records(balanced))
    for record in records:
        provenance[record["source"]] = digest(ROOT / record["source"])
    for backtest in backtests:
        for name in ("result.json", "protocol.json", "manifest.json"):
            path = Path(backtest["base"]) / name
            provenance[path.as_posix()] = digest(ROOT / path)
    if balanced is not None:
        provenance[f"{balanced['base']}/manifest.json"] = digest(ROOT / BALANCED_STUDY / "manifest.json")
        for name, receipt in balanced["manifest"].items():
            provenance[f"{balanced['base']}/{name}"] = receipt["sha256"]
    provenance.update(temporal_rl_source_hashes(temporal_rl))
    data = {"schema_version": 2, "kind": "mira.results_overview.v2",
            "rmse_gain_definition": "100 * (1 - model_rmse / horizon_zero_return_rmse)",
            "source_sha256": provenance,
            "unified_one_day_results": records,
            "backtests": [{"key": run["key"], "base": run["base"], "result": run["result"]}
                          for run in backtests],
            "studies": [{"base": study["base"], "result": study["result"]} for study in [*hpos, part4]],
            "part4_training_audit": audit, "hpo_cross_study_comparison": comparison}
    if balanced is not None:
        data["balanced_family_validation"] = {
            "experiment": "B1", "base": balanced["base"], "result": balanced["result"],
            "protocol_sha256": balanced["protocol"]["identity_sha256"],
        }
        data["studies"].append({"base": balanced["base"], "result": balanced["result"]})
    if temporal_rl is not None:
        data["temporal_rl_comparison"] = {
            "base": temporal_rl["base"], "result": temporal_rl["result"],
            "publication_audit": temporal_rl["audit"],
        }
    (output / "overview-data.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not args.no_readme:
        path = ROOT / "README.md"
        readme = path.read_text(encoding="utf-8")
        start, end = readme.index("## Current verified results"), readme.index("## Documentation")
        path.write_text(readme[:start] + render_readme_results(
            part4, hpos, comparison, backtests, balanced, temporal_rl) + readme[end:],
            encoding="utf-8")
    print(f"Rendered {len(hpos)} HPO studies, all {len(part4['result']['test'])} Part 4 variants "
          f"and {len(backtests)} native Qlib backtest studies.")
    print("Checked frozen manifests, locked selection, validation aggregates and parameter counts.")
    if balanced is not None:
        print("Included B1: 40 screening fits, 80 confirmation fits, 8 validation-only result rows.")
    if temporal_rl is not None:
        print("Included temporal/RL publication: 40 forecaster fits, 5 official controls and 10 policy fits.")


if __name__ == "__main__":
    main()
