"""Verify and publish the complete temporal/official-Qlib/RL comparison.

Publication requires all 40 forecaster fits, ten policy fits, the canonical
official run, four matched controls and their aligned portfolio replays.
No incomplete run is converted into a result table. Source evidence is copied
byte for byte; derived tables and the comparison figure are generated here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import run_temporal_generalization as temporal

from financial_ts.hpo import _digest, _score
from financial_ts.rl_data import net_portfolio_summary
from financial_ts.rl_portfolio import RLConfig, RLPortfolioPolicy

ROOT = Path(__file__).resolve().parents[1]
YEARS = ("2019", "2021", "2023", "2025")
MODELS = ("mixer", "moe")
SEEDS = (7, 42, 101, 913, 2026)
EXCLUDED_PARTS = {"mlruns", "runtime", "interrupted", "cache", ".cache",
                  "__pycache__", ".pytest_cache", ".ruff_cache"}
NATIVE_METRICS = ("net_return", "net_excess_return", "maximum_drawdown", "information_ratio",
                  "mean_daily_turnover", "total_cost_ratio", "mean_exposure", "mean_holdings")


class IncompleteEvidence(ValueError):
    """A declared study has not supplied its complete verified roster."""


@dataclass(frozen=True)
class Inputs:
    temporal: Path
    rl: Path
    official: Path
    published: bool = False

    @property
    def canonical(self):
        return self.official / ("canonical" if self.published else "canonical_20261204")

    @property
    def figures(self):
        return self.official / ("canonical_figures" if self.published
                                else "canonical_20261204_figures")

    @property
    def aligned(self):
        return self.official / "matched_aligned"


def read(path):
    path = Path(path)
    if not path.is_file():
        raise IncompleteEvidence(f"Required completed evidence is missing: {path}")
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def checked_path(root, relative):
    root = Path(root).resolve()
    path = root / relative
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError(f"Evidence path escapes its root or is a symlink: {relative}")
    if not path.is_file():
        raise IncompleteEvidence(f"Manifested evidence is missing: {path}")
    return path


def verify_manifest(root, files):
    if not isinstance(files, dict) or not files:
        raise ValueError(f"Empty or invalid artifact manifest: {root}")
    for name, value in files.items():
        path = checked_path(root, name)
        expected = value["sha256"] if isinstance(value, dict) else value
        if sha(path) != expected:
            raise ValueError(f"Artifact SHA256 mismatch: {path}")
        if isinstance(value, dict) and path.stat().st_size != value["bytes"]:
            raise ValueError(f"Artifact size mismatch: {path}")
    return len(files)


def compare_number(actual, expected, context, *, atol=1e-7, rtol=1e-7):
    if actual is None or expected is None:
        if actual is not None or expected is not None:
            raise ValueError(f"Defined/undefined result differs: {context}")
    elif not np.isclose(actual, expected, atol=atol, rtol=rtol, equal_nan=False):
        raise ValueError(f"Recomputed result differs: {context}: {actual} versus {expected}")


def verify_regenerated_comparison(actual, expected, context="comparison"):
    """Preserve exact structure while allowing float64 reduction roundoff.

    BLAS/CPU dispatch can change a recomputed Pearson IC's final bits. This
    numerical check is separate from the exact source and publication hashes;
    strings, integer counts, booleans, field rosters and list order stay exact.
    """
    if isinstance(expected, float):
        if (not isinstance(actual, float) or not np.isfinite(actual)
                or not np.isfinite(expected)):
            raise ValueError(f"Recomputed comparison has an invalid float: {context}")
        compare_number(actual, expected, context, atol=1e-12, rtol=1e-12)
        return
    if type(actual) is not type(expected):
        raise ValueError(f"Recomputed comparison type differs: {context}")
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"Recomputed comparison fields differ: {context}")
        for key in expected:
            verify_regenerated_comparison(actual[key], expected[key], f"{context}.{key}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"Recomputed comparison list length differs: {context}")
        for index, (value, recorded) in enumerate(zip(actual, expected, strict=True)):
            verify_regenerated_comparison(value, recorded, f"{context}[{index}]")
    elif actual != expected:
        raise ValueError(f"Recomputed comparison value differs: {context}")


def verify_protocol(root):
    protocol = read(root / "protocol.json")
    design = {k: v for k, v in protocol.items() if k not in {"identity_sha256", "registered_at_utc"}}
    if _digest(design) != protocol["identity_sha256"]:
        raise ValueError(f"Protocol digest mismatch: {root}")
    verify_manifest(root / "source", protocol["source_sha256"])
    return protocol


def forecast_frame(prediction_path, label_path=None):
    arguments = {"parse_dates": ["datetime"], "dtype": {"instrument": str},
                 "float_precision": "round_trip"}
    frame = pd.read_csv(prediction_path, **arguments).set_index(["datetime", "instrument"])
    if label_path is not None:
        labels = pd.read_csv(label_path, **arguments).set_index(["datetime", "instrument"])
        if not frame.index.equals(labels.index) or list(labels.columns) != ["LABEL0"]:
            raise ValueError("Official forecast and raw-label rosters differ")
        frame = frame.join(labels.rename(columns={"LABEL0": "label"}))
    if (not frame.index.is_unique or frame.empty or not np.isfinite(frame.score).all()
            or np.isinf(frame.label).any()):
        raise ValueError("Forecast evidence contains empty, duplicate or nonfinite data")
    return frame.sort_index()


def frame_digest(frame):
    digest = hashlib.sha256()
    digest.update(repr(list(frame.columns)).encode())
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def verify_forecast_cohort(reference, candidate):
    """Require the same observed endpoints and raw-label availability for a comparison.

    The native Qlib and MIRA label exporters use different float formats, so
    permit their measured sub-1e-8 return-unit conversion error without
    accepting a different target or dropping endpoints from either arm.
    """
    if (not reference.index.equals(candidate.index)
            or not reference.label.isna().equals(candidate.label.isna())):
        raise ValueError("Matched forecast stock/date or missing-label rosters differ")
    if not np.allclose(reference.label, candidate.label, rtol=0, atol=1e-8, equal_nan=True):
        raise ValueError("Matched forecast raw-return labels differ")


def verify_paired_comparisons(recorded, computed):
    """Check every retained interval against the saved, paired daily forecasts."""
    if (len(recorded) != len(computed)
            or [row["fold"] for row in recorded] != [row["fold"] for row in computed]):
        raise ValueError("Paired forecaster comparison fold roster differs")
    for actual, expected in zip(recorded, computed, strict=True):
        key = "mixer_minus_moe_daily_rank_ic"
        actual_interval, expected_interval = actual[key], expected[key]
        if set(actual_interval) != set(expected_interval):
            raise ValueError("Paired forecaster interval fields differ")
        for name, value in expected_interval.items():
            if isinstance(value, float):
                compare_number(actual_interval[name], value, f"paired {actual['fold']}/{name}",
                               atol=1e-12, rtol=1e-10)
            elif actual_interval[name] != value:
                raise ValueError(f"Paired forecaster interval {name} differs")


def _report(path):
    return pd.read_csv(path, index_col=0, parse_dates=True, float_precision="round_trip")


def verify_native(root, backtest, *, expected_identity=None, expected_bounds=None):
    completion = read(root / "complete.json")
    verify_manifest(root, completion["files"])
    identity = completion["identity"]
    if identity["backtest"] != backtest:
        raise ValueError(f"Portfolio execution contract differs: {root}")
    if expected_identity is not None:
        for key, expected in expected_identity.items():
            if identity.get(key) != expected:
                raise ValueError(f"Portfolio input identity differs for {key}: {root}")
    report, summary = _report(root / "portfolio_daily.csv"), read(root / "summary.json")
    computed = net_portfolio_summary(report, backtest["account"])
    for key, value in computed.items():
        if isinstance(value, str):
            if value != summary[key]:
                raise ValueError(f"Portfolio summary {key} differs: {root}")
        else:
            compare_number(value, summary[key], f"{root}/{key}", atol=1e-6, rtol=1e-8)
    if expected_bounds is not None and [summary["start"], summary["end"]] != expected_bounds:
        raise ValueError(f"Portfolio execution dates differ: {root}")
    exposure = _report(root / "exposure.csv")
    if not exposure.index.equals(report.index):
        raise ValueError(f"Exposure and portfolio dates differ: {root}")
    np.testing.assert_allclose(exposure.account, report.account, rtol=1e-10, atol=1e-5)
    compare_number(exposure.gross_exposure.mean(), summary["mean_exposure"], "mean exposure")
    compare_number(exposure.holdings.mean(), summary["mean_holdings"], "mean holdings")
    if summary["prediction_pre_shifted"] is not False:
        raise ValueError("A portfolio replay pre-shifted an already lagged Qlib signal")
    return summary, report, identity


def policy_digest(policy):
    digest = hashlib.sha256()
    for name, tensor in sorted(policy.actor.state_dict().items()):
        value = tensor.detach().cpu().numpy()
        digest.update(name.encode() + str(value.shape).encode() + value.tobytes())
    digest.update(policy.center.tobytes() + policy.scale.tobytes())
    return digest.hexdigest()


def verify_temporal(inputs):
    root = inputs.temporal
    protocol = verify_protocol(root)
    temporal.validate_config(protocol["config"])
    result = read(root / "result.json")
    if (result.get("status") != "complete_verified" or result.get("fits") != 40
            or result["protocol_sha256"] != protocol["identity_sha256"]
            or protocol["config"]["seeds"] != list(SEEDS)
            or tuple(f["id"] for f in protocol["folds"]) != YEARS):
        raise IncompleteEvidence("Temporal publication requires the complete registered 40-fit result")
    rows, comparisons, fits = [], [], 0
    for fold in protocol["folds"]:
        pair = {}
        for model in MODELS:
            audit = temporal.verify_cell(root, protocol, model, fold)
            cell = read(root / fold["id"] / model / "result.json")
            fits += audit["seed_fits"]
            seeds = cell["seed_test_metrics"]
            if [row["seed"] for row in seeds] != list(SEEDS):
                raise ValueError("Forecaster seed metrics do not match the declared roster")
            frame = forecast_frame(root / fold["id"] / model / "test_predictions.csv.gz")
            pair[model] = frame
            metrics, _, _ = _score(frame.score, frame.label)
            rows.append({
                "year": fold["id"], "model": model, "model_label": "MIRA " + model.title(),
                "features": 157, "parameters": audit["parameter_count"], "forecaster_fits": 5,
                "forecast_type": "equal-weight average of five saved seed predictions",
                "signal_start": fold["segments"]["test"][0], "signal_end": fold["segments"]["test"][1],
                "prediction_rows": metrics["prediction_count"],
                "missing_label_rows": metrics["unavailable_label_count"],
                "ic": float(metrics["ic"]), "rank_ic": float(metrics["rank_ic"]),
                "mean_seed_ic": float(np.mean([row["ic"] for row in seeds])),
                "seed_ic_sd": float(np.std([row["ic"] for row in seeds], ddof=1)),
                "mean_seed_rank_ic": float(np.mean([row["rank_ic"] for row in seeds])),
                "seed_rank_ic_sd": float(np.std([row["rank_ic"] for row in seeds], ddof=1)),
                "raw_return_rmse": float(metrics["rmse"]),
            })
        temporal.check_matching_frames([pair["mixer"], pair["moe"]])
        daily = {name: _score(frame.score, frame.label)[1] for name, frame in pair.items()}
        comparisons.append({
            "fold": fold["id"],
            "mixer_minus_moe_daily_rank_ic": temporal._paired_interval(
                daily["mixer"].rank_ic, daily["moe"].rank_ic),
        })
    if fits != 40:
        raise IncompleteEvidence(f"Expected 40 verified forecaster fits; found {fits}")
    verify_paired_comparisons(result["paired_comparisons"], comparisons)
    return protocol, result, rows


def verify_official_run(path, expected_provider, expected_scope):
    result, protocol = read(path / "result.json"), read(path / "protocol.json")
    files = read(path / "manifest.json")
    verify_manifest(path, files)
    if (result.get("status") != "COMPLETED" or result.get("scope") != expected_scope
            or not result.get("provider_unchanged") or result["provider"] != expected_provider
            or protocol["provider"] != expected_provider):
        raise IncompleteEvidence(f"Official run is incomplete or has a different provider: {path}")
    if not all(row["matches_pinned_release"]
               for row in protocol["environment"]["qlib_release_sources"].values()):
        raise ValueError("Official Qlib implementation hashes differ from the pinned release")
    frame = forecast_frame(path / "predictions.csv.gz", path / "labels.csv.gz")
    metrics, daily, _ = _score(frame.score, frame.label)
    for key, official in (("ic", "IC"), ("rank_ic", "Rank IC")):
        compare_number(metrics[key], result["official_metrics"][official], f"official {key}")
    recorded_daily = _report(path / "daily_signal_metrics.csv")
    if not daily.index.equals(recorded_daily.index):
        raise ValueError("Official daily signal metric dates differ")
    np.testing.assert_allclose(daily[["ic", "rank_ic"]], recorded_daily[["ic", "rank_ic"]],
                               rtol=1e-6, atol=1e-7, equal_nan=True)
    report = _report(path / "portfolio_daily.csv")
    native = net_portfolio_summary(report)
    compare_number(native["net_return"], result["cumulative_portfolio_net_return"], "official net return")
    compare_number(native["benchmark_return"], result["cumulative_benchmark_return"], "official benchmark")
    return result, protocol, frame, native


def verify_official(inputs, temporal_protocol):
    provider = temporal_protocol["provider"]
    canonical, canonical_protocol, frame, canonical_native = verify_official_run(
        inputs.canonical, provider, "canonical_official_dates")
    figures = read(inputs.figures / "manifest.json")
    receipt = read(inputs.figures / "input_receipt.json")
    if (figures.get("status") != "completed" or receipt.get("status") != "COMPLETED"
            or len(figures["charts"]) != 13 or figures["omissions"]
            or receipt["source_run_manifest_sha256"] != sha(inputs.canonical / "manifest.json")
            or receipt["figure_manifest_sha256"] != sha(inputs.figures / "manifest.json")
            or receipt["original_run_unchanged"] is not True):
        raise IncompleteEvidence("All 13 native Qlib figures must match the completed canonical run")
    verify_manifest(inputs.figures, figures["files"])
    for input_name, file_name in (("source_prediction_sha256", "predictions.csv.gz"),
                                 ("source_raw_label_sha256", "labels.csv.gz"),
                                 ("source_portfolio_sha256", "portfolio_daily.csv")):
        if receipt[input_name] != sha(inputs.canonical / file_name):
            raise ValueError("Qlib figures use a different source artifact")
    for filename in ("canonical_independent_audit.json", "matched_independent_audit.json"):
        if read(inputs.official / filename).get("status") != "PASS":
            raise IncompleteEvidence(f"Independent official-run audit has not passed: {filename}")
    rows = []
    for fold in temporal_protocol["folds"]:
        path = inputs.official / f"matched_{fold['id']}"
        result, protocol, forecasts, _ = verify_official_run(path, provider, "matched_chronological_dates")
        dates = forecasts.index.get_level_values("datetime").unique()
        expected = pd.DatetimeIndex([row["datetime"] for row in fold["test_signal_clock"]])
        if not dates.equals(expected) or protocol["chronology"]["canonical_boundary_notes"]:
            raise ValueError("Official matched control has different dates or unpurged boundaries")
        for model in MODELS:
            verify_forecast_cohort(forecast_frame(
                inputs.temporal / fold["id"] / model / "test_predictions.csv.gz"), forecasts)
        rows.append({
            "year": fold["id"], "model": "official_lightgbm", "model_label": "Official LightGBM",
            "features": 158, "parameters": None, "forecaster_fits": 1,
            "forecast_type": "one official LightGBM fit; normalized-label score",
            "signal_start": str(dates.min().date()), "signal_end": str(dates.max().date()),
            "prediction_rows": len(forecasts), "missing_label_rows": int(forecasts.label.isna().sum()),
            "ic": result["official_metrics"]["IC"], "rank_ic": result["official_metrics"]["Rank IC"],
            "mean_seed_ic": None, "seed_ic_sd": None, "mean_seed_rank_ic": None,
            "seed_rank_ic_sd": None, "raw_return_rmse": None,
        })
    return {
        "result": canonical, "protocol": canonical_protocol, "native_summary": canonical_native,
        "prediction_start": str(frame.index.get_level_values("datetime").min().date()),
        "prediction_end": str(frame.index.get_level_values("datetime").max().date()),
        "figure_count": len(figures["charts"]),
    }, rows


def verify_rl(inputs, temporal_protocol):
    protocol = verify_protocol(inputs.rl)
    config = protocol["config"]
    if (protocol["forecast_protocol_sha256"] != temporal_protocol["identity_sha256"]
            or protocol["forecast_protocol_file_sha256"] != sha(inputs.temporal / "protocol.json")
            or protocol["provider"] != temporal_protocol["provider"]
            or config["policy_seeds"] != list(SEEDS) or config["models"] != list(MODELS)
            or config["policy"]["epochs"] != 30
            or config["training_folds"] != ["2019", "2021"]
            or config["validation_folds"] != ["2023"] or config["test_fold"] != "2025"):
        raise ValueError("Allocation protocol differs from the registered chronology or roster")
    backtest = config["native_backtest"]
    fold = next(f for f in temporal_protocol["folds"] if f["id"] == "2025")
    bounds = [fold["test_signal_clock"][0]["execution_datetime"], fold["evaluation_data_end"]]
    aligned = read(inputs.aligned / "result.json")
    if aligned.get("status") != "completed" or [r["fold"] for r in aligned["controls"]] != list(YEARS):
        raise IncompleteEvidence("Require all four aligned official portfolio controls")
    official_2025 = None
    aligned_summaries = []
    for item in temporal_protocol["folds"]:
        cell = inputs.aligned / item["id"]
        expected_bounds = [item["test_signal_clock"][0]["execution_datetime"], item["evaluation_data_end"]]
        summary, report, _ = verify_native(cell, backtest,
            expected_identity={"model": f"official_lightgbm_{item['id']}", "policy_sha256": None,
                               "policy_seed": None,
                               "forecast_sha256": frame_digest(forecast_frame(
                                   inputs.official / f"matched_{item['id']}" / "predictions.csv.gz",
                                   inputs.official / f"matched_{item['id']}" / "labels.csv.gz"
                               )[["score"]])}, expected_bounds=expected_bounds)
        recorded = next(r for r in aligned["controls"] if r["fold"] == item["id"])
        for key in NATIVE_METRICS:
            compare_number(summary[key], recorded[key], f"aligned official {item['id']}/{key}")
        aligned_summaries.append({"year": item["id"], **summary})
        if item["id"] == "2025":
            official_2025 = summary
            common_benchmark = report.bench
    portfolio_rows = [{"model": "official_lightgbm", "strategy": "official_topk_dropout",
                       "label": "Official LightGBM / TopkDropout", "aggregation": "single official model",
                       "policies": 1, **{k: official_2025[k] for k in NATIVE_METRICS},
                       "benchmark_return": official_2025["benchmark_return"]}]
    policy_rows, model_results, episode_quality = [], {}, []
    for model in MODELS:
        root = inputs.rl / model
        completion, result = read(root / "complete.json"), read(root / "result.json")
        if (result.get("status") != "completed" or result.get("model") != model
                or result["protocol_sha256"] != protocol["identity_sha256"]
                or completion["protocol_sha256"] != protocol["identity_sha256"]):
            raise IncompleteEvidence(f"Require the completed five-policy allocation study: {model}")
        verify_manifest(root, completion["files"])
        lock = read(root / "selection_lock.json")
        if (lock["protocol_sha256"] != protocol["identity_sha256"] or lock["model"] != model
                or lock["seeds"] != list(SEEDS) or lock["test_opened_before_lock"] is not False
                or set(lock["policy_hashes"]) != {str(seed) for seed in SEEDS}):
            raise ValueError("Allocation checkpoint lock has an invalid roster or test-access flag")
        for year in YEARS:
            episode = root / "episodes" / year
            receipt = read(episode / "receipt.json")
            for key, filename in (("panel_sha256", "panel.csv.gz"),
                                  ("raw_market_sha256", "raw_market.csv.gz"),
                                  ("benchmark_sha256", "benchmark_close.csv")):
                if sha(episode / filename) != receipt[key]:
                    raise ValueError("Policy episode source hashes differ")
            source_provenance = read(inputs.temporal / year / model / "prediction_provenance.json")
            if receipt["forecast_provenance"] != source_provenance:
                raise ValueError("Policy episode is bound to different forecaster evidence")
            if receipt["signal_sessions"] != 60 or receipt["future_missingness_used_for_roster"]:
                raise ValueError("Policy episode length or future-universe filtering differs")
            episode_quality.append({"model": model, "year": year,
                                    **{k: receipt[k] for k in ("rows", "stale_signal_marks",
                                                              "stale_entry_marks", "stale_exit_marks",
                                                              "missing_causal_feature_cells_imputed_zero")}})
        common = {"protocol_sha256": protocol["identity_sha256"], "model": model,
                  "forecast_sha256": frame_digest(forecast_frame(
                      inputs.temporal / "2025" / model / "test_predictions.csv.gz"))}
        topk, report, topk_identity = verify_native(root / "native/topk_dropout", backtest,
            expected_identity={**common, "policy_seed": None, "policy_sha256": None}, expected_bounds=bounds)
        np.testing.assert_allclose(report.bench, common_benchmark, rtol=1e-12, atol=1e-12)
        initial = RLPortfolioPolicy.load(root / "policies/initial_rank_prior")
        prior, report, prior_identity = verify_native(root / "native/initial_rank_prior", backtest,
            expected_identity={**common, "policy_seed": SEEDS[0], "policy_sha256": policy_digest(initial)},
            expected_bounds=bounds)
        shared = {key: topk_identity[key] for key in ("forecast_sha256", "panel_sha256")}
        if any(prior_identity[key] != value for key, value in shared.items()):
            raise ValueError("Initial allocator and TopkDropout used different scores or market states")
        for strategy, label, summary in (("official_topk_dropout", "TopkDropout", topk),
                                         ("initial_rank_prior", "Untrained rank allocator", prior)):
            for key in NATIVE_METRICS:
                compare_number(summary[key], result[strategy if strategy == "initial_rank_prior"
                                                     else "topk_dropout"][key], f"{model}/{strategy}/{key}")
            portfolio_rows.append({"model": model, "strategy": strategy,
                "label": f"MIRA {model.title()} / {label}", "aggregation": "single fixed strategy",
                "policies": 1, **{k: summary[k] for k in NATIVE_METRICS},
                "benchmark_return": summary["benchmark_return"]})
        seed_rows = []
        for seed in SEEDS:
            policy_root = root / "policies" / f"seed-{seed}"
            verify_manifest(policy_root, lock["policy_hashes"][str(seed)])
            policy, fit = RLPortfolioPolicy.load(policy_root), read(policy_root / "fit.json")
            if (fit["protocol_sha256"] != protocol["identity_sha256"] or fit["seed"] != seed
                    or policy.seed != seed or policy.config != RLConfig(**config["policy"])
                    or fit["weights_sha256"] != sha(policy_root / "weights.npz")
                    or fit["policy_sha256"] != sha(policy_root / "policy.json")
                    or [h["epoch"] for h in fit["history"]] != list(range(31))):
                raise ValueError("Policy fit/checkpoint roster or full 30-epoch budget differs")
            best = max(fit["history"], key=lambda row: row["mean_validation_net_excess_return"])
            if (fit["selected_epoch"] != best["epoch"]
                    or policy.metadata["selected_epoch"] != best["epoch"]
                    or policy.metadata["normalizer_fit"] != "training episodes only"):
                raise ValueError("Policy was not selected by its earliest best validation checkpoint")
            compare_number(best["mean_validation_net_excess_return"], fit["validation_net_excess_return"],
                           "policy validation selection")
            summary, report, _ = verify_native(root / "native" / f"rl-seed-{seed}", backtest,
                expected_identity={**common, **shared, "policy_seed": seed,
                                   "policy_sha256": policy_digest(policy)}, expected_bounds=bounds)
            np.testing.assert_allclose(report.bench, common_benchmark, rtol=1e-12, atol=1e-12)
            recorded = next(row for row in result["rl_policies"] if row["seed"] == seed)
            for key in NATIVE_METRICS:
                compare_number(summary[key], recorded[key], f"{model}/seed-{seed}/{key}")
            approximate = read(root / "approximate_test" / f"seed-{seed}" / "summary.json")
            row = {"model": model, "seed": seed, "selected_epoch": fit["selected_epoch"],
                   "selected_untrained_prior": fit["selected_epoch"] == 0,
                   "policy_parameters": fit["policy_parameters"],
                   "validation_approximate_net_excess_return": fit["validation_net_excess_return"],
                   **{key: summary[key] for key in NATIVE_METRICS},
                   "approximate_test_net_return": approximate["net_cumulative_return"],
                   "native_minus_approximate_net_return": summary["net_return"]
                                                         - approximate["net_cumulative_return"]}
            seed_rows.append(row)
            policy_rows.append(row)
        seeds_frame = pd.DataFrame(seed_rows)
        means = {k: float(seeds_frame[k].mean()) if seeds_frame[k].notna().any() else None
                 for k in NATIVE_METRICS}
        stds = {k: float(seeds_frame[k].std(ddof=1)) if seeds_frame[k].notna().sum() > 1 else None
                for k in NATIVE_METRICS}
        for key in NATIVE_METRICS:
            compare_number(means[key], result["rl_mean"][key], f"{model}/RL mean/{key}")
            compare_number(stds[key], result["rl_seed_std"][key], f"{model}/RL SD/{key}")
        prior_count = int((seeds_frame.selected_epoch == 0).sum())
        if prior_count != result["selected_untrained_prior_count"]:
            raise ValueError("Number of selected untrained priors does not reproduce")
        beat_count = int((seeds_frame.net_return > topk["net_return"]).sum())
        if beat_count != result["seeds_beating_topk_net_return"]:
            raise ValueError("Number of seeds outperforming TopkDropout does not reproduce")
        portfolio_rows.append({"model": model, "strategy": "rl_selected",
            "label": f"MIRA {model.title()} / RL procedure", "aggregation": "mean of five policy runs",
            "policies": 5, **means, **{f"{key}_sd": value for key, value in stds.items()},
            "benchmark_return": topk["benchmark_return"], "selected_untrained_prior_count": prior_count})
        model_results[model] = {"prior_selected": prior_count, "seeds_beating_topk": beat_count,
                              "rl_minus_topk_mean_net_return": means["net_return"] - topk["net_return"],
                              "rl_minus_initial_mean_net_return": means["net_return"] - prior["net_return"]}
    if len(policy_rows) != 10:
        raise IncompleteEvidence("Require all ten registered policy runs")
    return {"protocol": protocol, "portfolio_rows": portfolio_rows, "policy_rows": policy_rows,
            "model_results": model_results, "aligned_official": aligned_summaries,
            "episode_quality": episode_quality, "test_bounds": bounds,
            "test_portfolio_days": official_2025["days"]}


def collect(inputs):
    temporal_protocol, temporal_result, forecast_rows = verify_temporal(inputs)
    canonical, official_rows = verify_official(inputs, temporal_protocol)
    allocation = verify_rl(inputs, temporal_protocol)
    forecast_rows += official_rows
    order = {model: i for i, model in enumerate((*MODELS, "official_lightgbm"))}
    forecast_rows.sort(key=lambda row: (row["year"], order[row["model"]]))
    return {
        "schema_version": 1, "status": "complete_verified_publication",
        "forecaster_fits": 40, "policy_fits": 10, "official_model_fits": 5,
        "temporal_protocol_sha256": temporal_protocol["identity_sha256"],
        "allocation_protocol_sha256": allocation["protocol"]["identity_sha256"],
        "provider": temporal_protocol["provider"],
        "forecast_rows": forecast_rows,
        "portfolio_2025_rows": allocation["portfolio_rows"],
        "policy_seed_rows": allocation["policy_rows"],
        "allocation_model_summary": allocation["model_results"],
        "policy_episode_quality": allocation["episode_quality"],
        "aligned_official_portfolios": allocation["aligned_official"],
        "portfolio_2025_start": allocation["test_bounds"][0],
        "portfolio_2025_end": allocation["test_bounds"][1],
        "portfolio_2025_days": allocation["test_portfolio_days"],
        "canonical": {"result": canonical["result"], "native_summary": canonical["native_summary"],
                      "prediction_start": canonical["prediction_start"],
                      "prediction_end": canonical["prediction_end"], "figure_count": 13},
        "paired_forecaster_comparisons": temporal_result["paired_comparisons"],
        "definitions": {
            "forecaster_ensemble": "Equal arithmetic average of five seed prediction scores, then daily IC/Rank IC.",
            "forecaster_seed_mean": "Arithmetic mean of the five separately measured seed metrics; distinct from ensemble IC.",
            "rl_aggregation": "Arithmetic mean and sample SD (ddof=1) across five independently trained policies; no test-selected seed.",
            "rl_seed_uncertainty": "All five policies face one shared 2025 market path. Seed SD is optimization variability, not five independent market tests or a confidence interval.",
            "net_excess_return": "Compounded portfolio return minus compounded benchmark return, in percentage points when printed.",
            "information_ratio": "Daily net excess return mean / sample SD, annualized with sqrt(252) for the aligned comparison.",
            "canonical_risk_metrics": "Official Qlib arithmetic risk statistics use 238 sessions; canonical cumulative returns are separately compounded.",
            "cost_ratio": "Sum of daily cost/account ratios; not cash fees divided by starting capital.",
            "scope": "Retrospective 2019/2021/2023/2025 research using recipes selected in 2026; no prospective or live-trading claim.",
        },
        "promotion": "No automatic replacement or test-based model/seed promotion.",
        "verification_scope": "Manifest hashes, source and protocol bindings, numerical checkpoint loading and selection, saved-forecast metrics and native account equations; full model/strategy inference is not rerun by this publisher.",
    }


def included(path, root):
    relative = path.relative_to(root)
    return (not set(relative.parts) & EXCLUDED_PARTS
            and not path.name.endswith((".lock", ".pyc", ".tmp", ".log")))


def copy_sources(inputs, destination):
    pairs = [(inputs.temporal, "temporal"), (inputs.rl, "rl"),
             (inputs.canonical, "official/canonical"), (inputs.figures, "official/canonical_figures"),
             (inputs.aligned, "official/matched_aligned")]
    pairs += [(inputs.official / f"matched_{year}", f"official/matched_{year}") for year in YEARS]
    copied = {}
    for source, prefix in pairs:
        for path in sorted(source.rglob("*")):
            if not included(path, source):
                continue
            if path.is_symlink():
                raise ValueError(f"Refuse symlink in published evidence: {path}")
            if not path.is_file():
                continue
            relative = Path(prefix) / path.relative_to(source)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            expected = sha(path)
            shutil.copyfile(path, target)
            if sha(target) != expected or sha(path) != expected:
                raise ValueError(f"Source changed during byte-identical publication: {path}")
            copied[relative.as_posix()] = expected
    for filename in ("canonical_independent_audit.json", "matched_independent_audit.json",
                     "matched_controls_summary.csv"):
        path = inputs.official / filename
        target = destination / "official" / filename
        expected = sha(path)
        shutil.copyfile(path, target)
        if sha(target) != expected:
            raise ValueError(f"Copied independent audit differs: {path}")
        copied[target.relative_to(destination).as_posix()] = expected
    return copied


def number(value, digits=6):
    return "—" if value is None else f"{value:.{digits}f}"


def pct(value, digits=3):
    return "—" if value is None else f"{100 * value:.{digits}f}%"


def mean_sd(row, key, *, percent=False):
    scale, suffix = (100, "%") if percent else (1, "")
    value = row.get(key)
    if value is None:
        return "—"
    text = f"{value * scale:.3f}"
    std = row.get(f"{key}_sd")
    if std is not None:
        text += f" ± {std * scale:.3f}"
    return text + suffix


def render_report(data):
    c = data["canonical"]
    cr = c["result"]
    lines = [
        "# MIRA temporal generalization, official Qlib controls and RL selection",
        "",
        "**Completed and verified: 40 forecaster fits, five official LightGBM controls, "
        "and ten portfolio-policy fits.** The two frozen B1 recipes were tested across four "
        "earlier windows. A separate stock-selection policy was trained on their prequential "
        "out-of-sample predictions and evaluated through Qlib's official exchange and executor.",
        "",
        "All results use the same frozen **26 November 2026 chenditc provider**. "
        "These are retrospective historical experiments: the Mixer/MoE recipes were selected "
        "in 2026. There is no automatic strategy replacement and no test-based seed selection.",
        "", "![Forecasting and portfolio comparison](comparison.png)",
        "", "## Forecasting across four time windows", "",
        "Each window has 120 training sessions, 20 validation sessions, two-session "
        "label purges and 60 test signal sessions. Each MIRA recipe runs 12 epochs for "
        "five seeds; validation alone selects each checkpoint before test access. "
        "The official LightGBM control uses its unchanged upstream predictive settings "
        "and the same date splits, with full Alpha158 (158 factors). MIRA retains its "
        "frozen 157-factor input contract.", "",
        "**Prediction IC/Rank IC** below are measured after averaging all five MIRA "
        "seed forecasts. **Seed mean Rank IC** averages the five individually measured "
        "metrics and is a different statistic. The official control is one fit, not a "
        "five-seed ensemble. Its normalized-label scores do not support direct raw-return "
        "RMSE comparison with MIRA.", "",
        "| Test year | Forecaster | Factors | Parameters | Prediction IC | Prediction Rank IC | Seed mean Rank IC ± SD |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in data["forecast_rows"]:
        seed = "—" if r["mean_seed_rank_ic"] is None else (
            f"{r['mean_seed_rank_ic']:.6f} ± {r['seed_rank_ic_sd']:.6f}")
        lines.append(f"| {r['year']} | {r['model_label']} | {r['features']} | "
                     f"{r['parameters'] if r['parameters'] is not None else '—'} | {r['ic']:.6f} | "
                     f"{r['rank_ic']:.6f} | {seed} |")
    lines += ["", "All three forecasters use identical stock/date rosters and missing-label masks "
              "within each window; the publisher verifies their raw-return labels agree within "
              "1e-8 return units, accommodating exporter precision. "
              "The complete [forecast table](forecast_comparison.csv), per-seed raw predictions "
              "and checkpoints are retained under [temporal evidence](temporal). "
              "Paired date-block intervals for Mixer minus MoE are retained in "
              "[the machine-readable comparison](comparison.json); they remain exploratory.",
              "", "## 2025 portfolio comparison on identical execution dates", "",
              f"All rows use **{data['portfolio_2025_start']} through {data['portfolio_2025_end']} "
              f"({data['portfolio_2025_days']} native portfolio days)**. Trading starts at the "
              "first next-close execution and continues through the last forecast's return maturity. "
              "Official TopkDropout uses 50 stocks and five replacements. For each MIRA model, "
              "TopkDropout, the untrained rank allocator and the RL procedure consume the same "
              "unchanged ensemble predictions.", "",
              "RL values are the **mean ± sample SD across all five policy seeds**. They describe "
              "five separate portfolio runs, not a portfolio that combines their holdings. "
              "All five policies face one shared 2025 market path: seed SD measures optimization "
              "variability, not five independent market tests or a confidence interval. "
              "An epoch-zero rank allocator remains eligible for validation selection; a selected "
              "epoch-zero policy is not credited as a learned improvement.", "",
              "| Forecaster / stock-selection strategy | Net return | Net excess return | Max drawdown | IR (252) |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for r in data["portfolio_2025_rows"]:
        lines.append(f"| {r['label']} | {mean_sd(r, 'net_return', percent=True)} | "
                     f"{mean_sd(r, 'net_excess_return', percent=True)} | "
                     f"{mean_sd(r, 'maximum_drawdown', percent=True)} | {mean_sd(r, 'information_ratio')} |")
    lines += ["", "Net excess return is compounded portfolio return minus compounded CSI300 return; "
              "the printed percentage difference is measured in percentage points. "
              "Drawdown uses compounded net NAV, including the initial account value.", "",
              "| Forecaster / stock-selection strategy | Mean daily turnover | Sum of daily cost ratios | Mean stock exposure | Mean holdings |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for r in data["portfolio_2025_rows"]:
        lines.append(f"| {r['label']} | {mean_sd(r, 'mean_daily_turnover', percent=True)} | "
                     f"{mean_sd(r, 'total_cost_ratio', percent=True)} | "
                     f"{mean_sd(r, 'mean_exposure', percent=True)} | {mean_sd(r, 'mean_holdings')} |")
    lines += ["", "Cost ratios sum daily fees divided by that day's account basis; they are not "
              "total cash fees divided by starting capital. The policy's 95% gross exposure "
              "and 2% stock limits constrain target weights. Actual holdings can drift between "
              "trades or when Qlib cannot execute an order.", ""]
    for model in MODELS:
        r = data["allocation_model_summary"][model]
        lines.append(f"- **{model.title()}:** {r['prior_selected']}/5 seeds selected the untrained "
                     f"epoch-zero prior; {r['seeds_beating_topk']}/5 exceeded TopkDropout's net "
                     f"test return. Mean RL minus TopkDropout was "
                     f"{100*r['rl_minus_topk_mean_net_return']:+.3f} percentage points; mean RL "
                     f"minus the untrained allocator was {100*r['rl_minus_initial_mean_net_return']:+.3f} points.")
    lines += ["", "These are descriptive comparisons from a short historical test, not a promotion "
              "rule or proof that RL generalizes. The untrained allocator comparison separates "
              "policy learning from changing the stock-selection/rebalancing rule itself. "
              "[Portfolio metrics](portfolio_2025.csv) · [Individual policy results](policy_seeds.csv)",
              "", "## Policy training and checkpoint evidence", "",
              "The small self-critical REINFORCE policy trains for **30 epochs** on two separate "
              "60-session episodes (2019 and 2021; 120 decisions per epoch), resetting portfolio "
              "state between years. The 60-session 2023 episode selects each policy checkpoint. "
              "All five checkpoints lock before loading the 60-signal 2025 test episode. "
              "State normalization uses training episodes only. Stock forecasts are genuinely "
              "out of sample with respect to both forecaster fitting and checkpoint selection.", "",
              "| Forecaster | Policy seed | Selected epoch | Approx. validation excess | Native test net | Approx. test net | Native minus approximate |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in data["policy_seed_rows"]:
        lines.append(f"| {r['model'].title()} | {r['seed']} | {r['selected_epoch']} | "
                     f"{pct(r['validation_approximate_net_excess_return'])} | {pct(r['net_return'])} | "
                     f"{pct(r['approximate_test_net_return'])} | "
                     f"{100*r['native_minus_approximate_net_return']:+.3f} pp |")
    lines += ["", "The training/validation simulator is approximate: fractional shares and percentage "
              "fees do not reproduce the native exchange's lot rounding, minimum commissions, "
              "price limits and fills. Delayed-close rewards use raw prices rather than normalized "
              "forecast labels. Missing marks are carried forward for valuation and counted in "
              "[episode diagnostics](episode_quality.csv); future availability is not used to filter "
              "the stock roster. These simulator differences are why native test and approximate "
              "test returns are both retained.", "",
              "Reported held-out portfolio outcomes come from the official Qlib exchange and "
              "SimulatorExecutor: RMB 100 million initial account, close execution, 100-share lots, "
              "0.05% buy commission, 0.15% sell commission, RMB 5 minimum commission and 9.5% "
              "price-limit threshold. Market impact and additional slippage are not modeled.",
              "", "## Direct canonical official Qlib run", "",
              "This separate long-period run executes the pinned upstream LightGBM–Alpha158–"
              "TopkDropout workflow with its original 2008–2014 training, 2015–2016 validation "
              "and 2017–2020 test recipe. Only provider/storage and resource settings change. "
              "The installed model, handler, strategy and executor sources match official Qlib "
              "0.9.7. It uses our frozen provider, so it does not claim identical data to Qlib's "
              "published benchmark and is not globally ranked against the short-window rows.", "",
              "| Actual portfolio dates | Days | IC | Rank IC | Net compounded return | CSI300 compounded return | Official excess IR (238) |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
              f"| {c['prediction_start']}–{c['prediction_end']} | {cr['backtest_days']} | "
              f"{cr['official_metrics']['IC']:.6f} | {cr['official_metrics']['Rank IC']:.6f} | "
              f"{pct(cr['cumulative_portfolio_net_return'])} | {pct(cr['cumulative_benchmark_return'])} | "
              f"{cr['official_metrics']['1day.excess_return_with_cost.information_ratio']:.3f} |",
              "", "The canonical upstream split has no two-session purge; its label-boundary overlaps "
              "are disclosed in the saved protocol and preserved to keep the requested direct recipe. "
              "The original backtest starts with a cash-only day and does not execute its final "
              "prediction after the requested end date. The matched comparison above separately "
              "uses purged splits and the complete execution horizon.", "",
              "All **13 native Qlib figures** are retained as PNG, Plotly JSON and a standalone "
              "[interactive report](official/canonical_figures/report.html). Native Qlib plots "
              "sum daily returns and its risk statistics annualize with 238 sessions. "
              "The cumulative-return tables here compound daily returns; the aligned comparison "
              "uses 252 sessions for IR. Do not mix those conventions.",
              "", "## Verification and retained evidence", "",
              "Publication checks every source protocol and required completion record, all "
              "declared artifact hashes, checkpoint identities and full seed/epoch rosters. "
              "It recomputes forecast metrics and five-seed averages, verifies validation-only "
              "checkpoint selection, and recalculates native net returns, drawdown and account "
              "reconciliation from the saved reports. The publisher does not rerun all neural "
              "inference or policy decisions.", "",
              "Original evidence is copied byte for byte: complete numerical checkpoints, "
              "predictions and labels, policy histories, episode panels and raw market inputs, "
              "native reports/holdings and official Qlib artifacts. Runtime caches, MLflow "
              "working directories, locks and interrupted attempts are excluded. The source "
              "manifests remain unchanged. A separate [publication manifest](manifest.json) "
              "covers the copied evidence and generated report files.", "",
              "- [Temporal protocol](temporal/protocol.json) and [40-fit aggregate](temporal/result.json)",
              "- [Allocation protocol](rl/protocol.json), [Mixer results](rl/mixer/result.json) and [MoE results](rl/moe/result.json)",
              "- [Aligned official controls](official/matched_aligned/result.json)",
              "- [Canonical independent audit](official/canonical_independent_audit.json) and [matched-control independent audit](official/matched_independent_audit.json)",
              "- [Machine-readable comparison](comparison.json), [copy audit](publication_audit.json) and [publisher source](publication_source/publish_temporal_rl_results.py)",
              ""]
    return "\n".join(lines)


def comparison_figure(data, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"mixer": "#2563eb", "moe": "#0d9488", "official_lightgbm": "#64748b"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.8), gridspec_kw={"width_ratios": [1.05, 1.25]})
    fig.patch.set_facecolor("white")
    x = np.arange(len(YEARS))
    width = .23
    for offset, model in enumerate((*MODELS, "official_lightgbm")):
        rows = [r for r in data["forecast_rows"] if r["model"] == model]
        label = "Official LightGBM" if model == "official_lightgbm" else "MIRA " + model.title()
        axes[0].bar(x + (offset - 1) * width, [r["rank_ic"] for r in rows], width,
                    label=label, color=colors[model])
    axes[0].axhline(0, color="#64748b", linewidth=.8)
    axes[0].set_xticks(x, YEARS)
    axes[0].set_ylabel("Mean daily test Rank IC")
    axes[0].set_title("Forecast transfer across four windows", loc="left", fontsize=12, pad=16)
    axes[0].legend(frameon=False, fontsize=9, loc="best")
    rows = data["portfolio_2025_rows"]
    y = np.arange(len(rows))
    labels = [r["label"].replace("MIRA ", "").replace(" / ", " · ") for r in rows]
    values = [100 * r["net_excess_return"] for r in rows]
    errors = [100 * (r.get("net_excess_return_sd") or 0) for r in rows]
    axes[1].barh(y, values, xerr=errors, color=[colors[r["model"]] for r in rows],
                 capsize=3, error_kw={"linewidth": 1.1, "ecolor": "#111827"})
    axes[1].set_yticks(y, labels, fontsize=9)
    axes[1].invert_yaxis()
    axes[1].axvline(0, color="#64748b", linewidth=.8)
    axes[1].set_xlabel("2025 net excess return (percentage points)")
    axes[1].set_title("Native Qlib portfolio replay", loc="left", fontsize=12, pad=16)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y" if ax is axes[0] else "x", color="#e2e8f0", linewidth=.6)
        ax.set_axisbelow(True)
    fig.suptitle("MIRA · frozen recipes and RL stock selection", x=.04, y=.98, ha="left",
                 fontsize=17, fontweight="bold", color="#0f172a")
    fig.text(.04, .045, "MIRA forecasts average five predictor seeds. RL bars average five policy runs; "
             "whiskers show sample SD.\nHistorical windows were evaluated using recipes selected in 2026. "
             "The separate canonical 2017–2020 result is not ranked here.", fontsize=9, color="#475569")
    fig.subplots_adjust(left=.07, right=.98, bottom=.20, top=.84, wspace=.55)
    fig.savefig(path, dpi=180, facecolor="white", metadata={"Software": "MIRA comparison publisher"})
    plt.close(fig)


def write_derived(destination, data):
    save(destination / "comparison.json", data)
    for filename, rows in (("forecast_comparison.csv", data["forecast_rows"]),
                           ("portfolio_2025.csv", data["portfolio_2025_rows"]),
                           ("policy_seeds.csv", data["policy_seed_rows"]),
                           ("episode_quality.csv", data["policy_episode_quality"]),
                           ("official_aligned_portfolios.csv", data["aligned_official_portfolios"])):
        pd.DataFrame(rows).to_csv(destination / filename, index=False, float_format="%.12g")
    (destination / "RESULTS.md").write_text(render_report(data))
    comparison_figure(data, destination / "comparison.png")


def verify_publication(destination):
    manifest = read(destination / "manifest.json")
    files = manifest["files"]
    count = verify_manifest(destination, files)
    # Nested original manifests are included; exclude only this outer manifest.
    actual = {p.relative_to(destination).as_posix() for p in destination.rglob("*")
              if p.is_file() and p != destination / "manifest.json"}
    if actual != set(files):
        raise ValueError("Publication contains missing or unexpected files")
    audit = read(destination / "publication_audit.json")
    verify_manifest(destination, audit["copied_source_files"])
    data = collect(Inputs(destination / "temporal", destination / "rl", destination / "official", True))
    verify_regenerated_comparison(data, read(destination / "comparison.json"))
    if (destination / "RESULTS.md").read_text() != render_report(data):
        raise ValueError("Published Markdown report does not regenerate")
    for filename, key in (("forecast_comparison.csv", "forecast_rows"),
                          ("portfolio_2025.csv", "portfolio_2025_rows"),
                          ("policy_seeds.csv", "policy_seed_rows"),
                          ("episode_quality.csv", "policy_episode_quality"),
                          ("official_aligned_portfolios.csv", "aligned_official_portfolios")):
        if (destination / filename).read_text() != pd.DataFrame(data[key]).to_csv(index=False, float_format="%.12g"):
            raise ValueError(f"Published table does not regenerate: {filename}")
    return {"status": "verified", "files": count, "copied_files": len(audit["copied_source_files"]),
            "forecaster_fits": 40, "policy_fits": 10, "official_model_fits": 5}


def publish(inputs, destination):
    destination = destination.resolve()
    for source in (inputs.temporal, inputs.rl, inputs.official):
        source = source.resolve()
        if destination == source or destination.is_relative_to(source) or source.is_relative_to(destination):
            raise ValueError("Publication output must be separate from every source directory")
    if destination.exists():
        raise FileExistsError(f"Publication destination already exists; use --verify-only: {destination}")
    # All completion and integrity checks precede the first destination write.
    data = collect(inputs)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}-publish-", dir=destination.parent))
    try:
        copied = copy_sources(inputs, stage)
        source_dir = stage / "publication_source"
        source_dir.mkdir()
        shutil.copyfile(Path(__file__), source_dir / Path(__file__).name)
        write_derived(stage, data)
        save(stage / "publication_audit.json", {
            "status": "verified_before_copy", "source_copies_byte_identical": True,
            "copied_source_files": copied, "forecaster_fits": 40, "policy_fits": 10,
            "official_model_fits": 5, "native_qlib_figures": 13,
            "publisher_sha256": sha(Path(__file__)),
            "excluded": sorted(EXCLUDED_PARTS) + ["*.lock", "*.pyc", "*.tmp", "*.log"],
            "verification_scope": data["verification_scope"],
        })
        files = {p.relative_to(stage).as_posix(): {"sha256": sha(p), "bytes": p.stat().st_size}
                 for p in sorted(stage.rglob("*")) if p.is_file()}
        save(stage / "manifest.json", {"schema_version": 1, "files": files,
                                        "file_count": len(files),
                                        "total_bytes": sum(v["bytes"] for v in files.values())})
        result = verify_publication(stage)
        stage.rename(destination)
        return {**result, "output": str(destination)}
    except BaseException:
        shutil.rmtree(stage)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temporal", type=Path, default=Path("runs/temporal_generalization_20261204"))
    parser.add_argument("--rl", type=Path, default=Path("runs/rl_portfolio_20261204"))
    parser.add_argument("--official", type=Path, default=Path("runs/official_qlib"))
    parser.add_argument("--output", type=Path, default=Path("reports/temporal_rl/20261204"))
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.verify_only:
            result = verify_publication(args.output.resolve())
        else:
            inputs = Inputs(*(p.resolve() for p in (args.temporal, args.rl, args.official)))
            if args.check_inputs:
                data = collect(inputs)
                result = {"status": "all_inputs_complete_verified", "forecaster_fits": data["forecaster_fits"],
                          "policy_fits": data["policy_fits"]}
            else:
                result = publish(inputs, args.output)
    except IncompleteEvidence as exc:
        parser.exit(2, f"Cannot publish incomplete research: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
