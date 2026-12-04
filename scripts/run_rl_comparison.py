"""Train allocation policies on earlier OOS forecasts and replay them in Qlib.

The forecaster and policy stages have separate chronological partitions. Test
prices/features are loaded only after all five policies for that model lock.
The same unchanged score Series feeds official TopkDropout and the RL adapter.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import run_temporal_generalization as temporal
import torch
from filelock import FileLock

from financial_ts.hpo import _digest, _now, _save_json
from financial_ts.rl_data import FEATURE_COLUMNS, build_episode_panel, net_portfolio_summary
from financial_ts.rl_portfolio import (
    PortfolioEpisode,
    QlibRLWeightStrategy,
    RLConfig,
    RLPortfolioPolicy,
    fit_rl_portfolio,
    simulate_episode,
)
from financial_ts.workflow import _provider_fingerprint, _read_calendar

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/rl_portfolio_comparison.json"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def register(provider, forecast_root, output, config_path):
    config = read(config_path)
    RLConfig(**config["policy"])
    if (config["training_folds"] != ["2019", "2021"]
            or config["validation_folds"] != ["2023"] or config["test_fold"] != "2025"
            or config["models"] != ["mixer", "moe"]
            or config["policy_seeds"] != [7, 42, 101, 913, 2026]):
        raise ValueError("The frozen allocation-study roster or chronology differs")
    forecast = read(forecast_root / "protocol.json")
    forecast_design = {k: v for k, v in forecast.items()
                       if k not in {"identity_sha256", "registered_at_utc"}}
    if _digest(forecast_design) != forecast["identity_sha256"]:
        raise ValueError("Forecaster protocol digest does not reproduce")
    actual = _provider_fingerprint(provider)
    if actual != forecast["provider"]:
        raise ValueError("Policy prices must come from the forecasters' exact frozen provider")
    sources = [Path(__file__).resolve(), config_path.resolve(),
               ROOT / "src/financial_ts/rl_portfolio.py", ROOT / "src/financial_ts/rl_data.py",
               ROOT / "scripts/run_temporal_generalization.py",
               ROOT / "src/financial_ts/hpo.py", ROOT / "src/financial_ts/workflow.py"]
    design = {
        "schema_version": 1, "config": config,
        "forecast_protocol_sha256": forecast["identity_sha256"],
        "forecast_protocol_file_sha256": sha(forecast_root / "protocol.json"),
        "provider": actual,
        "source_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in sources},
        "packages": {p: importlib.metadata.version(p) for p in ("pyqlib", "torch", "numpy", "pandas")},
        "state_columns": list(FEATURE_COLUMNS),
        "action": "Learned stock basket and cash level; fully funded long-only target weights",
        "reward_source": "Raw last-observed delayed-close prices; never normalized learning labels",
        "test_access": "All five policies lock before the 2025 panel is loaded by this runner",
    }
    identity = _digest(design)
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".registration.lock")):
        path = output / "protocol.json"
        if path.exists():
            protocol = read(path)
            if protocol["identity_sha256"] != identity:
                raise ValueError("Existing allocation output has a different protocol")
            return protocol
        for source in sources:
            destination = output / "source" / source.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        protocol = {**design, "identity_sha256": identity, "registered_at_utc": _now()}
        _save_json(path, protocol)
        return protocol


def init_qlib(provider, output):
    import qlib

    qlib.init(provider_uri=str(provider), region="cn", kernels=1, joblib_backend="threading",
              expression_cache=None, dataset_cache=None,
              exp_manager={"class": "MLflowExpManager", "module_path": "qlib.workflow.expm",
                           "kwargs": {"uri": (output / "mlruns").as_uri(), "default_exp_name": "rl_portfolio"}})


def prepare_episode(provider, forecast_root, output, model, fold):
    """Authenticate one OOS score source, then build its causal market observations."""
    from qlib.data import D

    forecast_protocol = read(forecast_root / "protocol.json")
    fold_config = next(f for f in forecast_protocol["folds"] if f["id"] == fold)
    temporal.verify_cell(forecast_root, forecast_protocol, model, fold_config)
    source = forecast_root / fold / model
    provenance = read(source / "prediction_provenance.json")
    frame = temporal.read_predictions(source / "test_predictions.csv.gz")
    if not provenance["test_predictions_eligible_for_policy_stage"]:
        raise ValueError("Forecast source was not released for out-of-sample policy use")
    calendar = _read_calendar(provider)
    dates = frame.index.get_level_values("datetime").unique()
    first, last = calendar.get_indexer([dates.min(), dates.max()])
    symbols = sorted(frame.index.get_level_values("instrument").unique())
    raw = D.features(symbols, ["$close", "$volume"], start_time=calendar[first - 64],
                     end_time=calendar[last + 2], freq="day")
    raw.columns = ["close", "volume"]
    raw = raw.reorder_levels(["datetime", "instrument"]).sort_index()
    panel, receipt = build_episode_panel(frame, raw, calendar)
    benchmark = D.features(["SH000300"], ["$close"], start_time=calendar[first],
                           end_time=calendar[last + 2], freq="day").droplevel("instrument").iloc[:, 0]
    benchmark = benchmark.reindex(calendar[first:last + 3])
    if not np.isfinite(benchmark).all() or (benchmark <= 0).any():
        raise ValueError("Complete finite benchmark closes are required")
    benchmark_return = benchmark.shift(-2) / benchmark.shift(-1) - 1
    panel["benchmark_return"] = panel.index.get_level_values("datetime").map(benchmark_return)
    destination = output / "episodes" / fold
    destination.mkdir(parents=True, exist_ok=True)
    panel.to_csv(destination / "panel.csv.gz", compression={"method": "gzip", "mtime": 0})
    raw.to_csv(destination / "raw_market.csv.gz", compression={"method": "gzip", "mtime": 0})
    benchmark.to_csv(destination / "benchmark_close.csv")
    receipt.update({"forecast_provenance": provenance,
                    "raw_market_sha256": sha(destination / "raw_market.csv.gz"),
                    "panel_sha256": sha(destination / "panel.csv.gz"),
                    "benchmark_sha256": sha(destination / "benchmark_close.csv")})
    _save_json(destination / "receipt.json", receipt)
    episode = PortfolioEpisode(f"{model}-{fold}", panel, {
        "score_source": "prequential_oos",
        "latest_forecaster_label_date": provenance["selection_label_available_through"],
        "source": str(source.relative_to(forecast_root) / "prediction_provenance.json"),
        "prediction_sha256": provenance["test_predictions_sha256"],
        "panel_sha256": receipt["panel_sha256"],
        "forecast_protocol_sha256": forecast_protocol["identity_sha256"],
    })
    return episode, frame


def frame_digest(frame):
    digest = hashlib.sha256()
    digest.update(repr(list(frame.columns)).encode())
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def native_identity(policy, episode, forecasts, config, protocol_sha256, model):
    policy_digest = None
    if policy is not None:
        digest = hashlib.sha256()
        for name, tensor in sorted(policy.actor.state_dict().items()):
            value = tensor.detach().cpu().numpy()
            digest.update(name.encode() + str(value.shape).encode() + value.tobytes())
        digest.update(policy.center.tobytes() + policy.scale.tobytes())
        policy_digest = digest.hexdigest()
    return {"protocol_sha256": protocol_sha256, "model": model,
            "policy_seed": policy.seed if policy else None, "policy_sha256": policy_digest,
            "forecast_sha256": frame_digest(forecasts),
            "panel_sha256": frame_digest(episode.panel), "backtest": config,
            "start": str(episode.panel.entry_date.min().date()),
            "end": str(episode.last_exit.date())}


def verify_native(output, expected_identity):
    completion = read(output / "complete.json")
    if completion["identity"] != expected_identity:
        raise ValueError("Native replay input identity differs")
    actual_files = {p.relative_to(output).as_posix(): sha(p) for p in output.rglob("*")
                    if p.is_file() and p.name != "complete.json"}
    if actual_files != completion["files"]:
        raise ValueError("Native replay completion hashes differ")
    report = pd.read_csv(output / "portfolio_daily.csv", index_col=0, parse_dates=True)
    summary = read(output / "summary.json")
    computed = net_portfolio_summary(report, expected_identity["backtest"]["account"])
    for key, value in computed.items():
        if isinstance(value, (float, int)):
            if not np.isclose(value, summary[key], rtol=1e-8, atol=1e-6):
                raise ValueError(f"Native replay summary does not reproduce: {key}")
        elif value != summary[key]:
            raise ValueError(f"Native replay summary differs: {key}")
    return summary


def native_replay(policy, episode, forecasts, output, config, protocol_sha256, model):
    """All reported investment performance comes from this official Qlib replay."""
    from qlib.backtest import backtest
    from qlib.contrib.strategy import TopkDropoutStrategy

    identity = native_identity(policy, episode, forecasts, config, protocol_sha256, model)
    if (output / "complete.json").exists():
        return verify_native(output, identity)
    if output.exists():
        interrupted = output.parent / "interrupted" / f"{output.name}-{time.time_ns()}"
        interrupted.parent.mkdir(parents=True, exist_ok=True)
        output.rename(interrupted)
    output.mkdir(parents=True, exist_ok=False)
    start = episode.panel.entry_date.min()
    end = episode.last_exit
    scores = forecasts.score.copy()
    if policy is None:
        strategy = TopkDropoutStrategy(signal=scores, topk=config["topk"],
                                       n_drop=config["n_drop"], risk_degree=config["risk_degree"])
        strategy_name = "official_topk_dropout"
    else:
        strategy = QlibRLWeightStrategy(policy=policy, feature_panel=episode.panel,
                                        signal=scores, risk_degree=config["risk_degree"])
        strategy_name = "mira_rl_selection"
    portfolios, _ = backtest(
        executor={"class": "SimulatorExecutor", "module_path": "qlib.backtest.executor",
                  "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True}},
        strategy=strategy, start_time=start, end_time=end,
        account=config["account"], benchmark=config["benchmark"],
        exchange_kwargs=config["exchange_kwargs"],
    )
    report, positions = portfolios["1day"]
    report.to_csv(output / "portfolio_daily.csv")
    holdings, exposures = [], []
    for date, position in sorted(positions.items()):
        weights = position.get_stock_weight_dict(only_stock=False)
        exposures.append({"datetime": date, "cash": position.get_cash(),
                          "account": position.calculate_value(), "holdings": len(weights),
                          "gross_exposure": sum(weights.values())})
        holdings.extend({"datetime": date, "instrument": symbol, "weight": weight,
                         "amount": position.get_stock_amount(symbol),
                         "price": position.get_stock_price(symbol)} for symbol, weight in sorted(weights.items()))
    exposure = pd.DataFrame(exposures).set_index("datetime")
    exposure.to_csv(output / "exposure.csv")
    pd.DataFrame(holdings).to_csv(output / "holdings.csv.gz", index=False, compression="gzip")
    if not np.allclose(exposure.account, report.account, rtol=1e-10, atol=1e-5):
        raise ValueError("Native holdings NAV does not reconcile with the account report")
    summary = net_portfolio_summary(report, config["account"])
    summary.update({"strategy": strategy_name, "mean_exposure": float(exposure.gross_exposure.mean()),
                    "mean_holdings": float(exposure.holdings.mean()),
                    "forecast_rows": len(scores), "prediction_pre_shifted": False,
                    "execution": "Official Qlib SimulatorExecutor/exchange, daily close; CN lots, "
                                 "commissions and price limits; no market impact or extra slippage"})
    _save_json(output / "summary.json", summary)
    _save_json(output / "complete.json", {
        "identity": identity,
        "files": {p.relative_to(output).as_posix(): sha(p) for p in output.rglob("*") if p.is_file()},
    })
    return verify_native(output, identity)


def verify_completed(output, expected_protocol, expected_model):
    completion = read(output / "complete.json")
    result = read(output / "result.json")
    if (completion["protocol_sha256"] != expected_protocol
            or result["protocol_sha256"] != expected_protocol or result["model"] != expected_model):
        raise ValueError("Completed allocation study identity differs")
    for name, expected in completion["files"].items():
        path = (output / name).resolve()
        if not path.is_relative_to(output.resolve()) or sha(path) != expected:
            raise ValueError("Allocation evidence hash mismatch")
    return result


def run_model(provider, forecast_root, output, protocol, model):
    config = protocol["config"]
    root = output / model
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".run.lock"), timeout=0):
        if (root / "complete.json").exists():
            return verify_completed(root, protocol["identity_sha256"], model)
        started = time.monotonic()
        torch.set_num_threads(config["num_threads"])
        init_qlib(provider, root)
        training = [prepare_episode(provider, forecast_root, root, model, fold)[0]
                    for fold in config["training_folds"]]
        validation = [prepare_episode(provider, forecast_root, root, model, fold)[0]
                      for fold in config["validation_folds"]]
        policies, fits = [], []
        lock_path = root / "selection_lock.json"
        for seed in config["policy_seeds"]:
            destination = root / "policies" / f"seed-{seed}"
            fit_path = destination / "fit.json"
            if fit_path.exists():
                fit = read(fit_path)
                policy = RLPortfolioPolicy.load(destination)
                if fit["protocol_sha256"] != protocol["identity_sha256"] or fit["seed"] != seed:
                    raise ValueError("Saved policy identity differs")
                if (policy.seed != seed or policy.config != RLConfig(**config["policy"])
                        or fit["policy_sha256"] != sha(destination / "policy.json")
                        or fit["weights_sha256"] != sha(destination / "weights.npz")
                        or policy.metadata["selected_epoch"] != fit["selected_epoch"]
                        or policy.metadata["selection_metric"] != fit["validation_net_excess_return"]):
                    raise ValueError("Saved policy differs from its authenticated fit")
                best = max(fit["history"], key=lambda row: row["mean_validation_net_excess_return"])
                if best["epoch"] != fit["selected_epoch"]:
                    raise ValueError("Saved policy is not the first maximum validation checkpoint")
            else:
                if lock_path.exists():
                    raise ValueError("Cannot train a policy after final test access")
                learned = fit_rl_portfolio(training, validation, RLConfig(**config["policy"]), seed=seed)
                policy = learned.policy
                policy.save(destination)
                fit = {"seed": seed, "protocol_sha256": protocol["identity_sha256"],
                       "selected_epoch": learned.selected_epoch,
                       "validation_net_excess_return": learned.selection_metric,
                       "policy_sha256": sha(destination / "policy.json"),
                       "weights_sha256": sha(destination / "weights.npz"),
                       "policy_parameters": sum(p.numel() for p in policy.actor.parameters()),
                       "history": learned.history, "fitted_at_utc": _now()}
                _save_json(fit_path, fit)
            policies.append(policy)
            fits.append(fit)
            print(json.dumps({"phase": "policy_fitted", "model": model, "seed": seed,
                              "selected_epoch": fit["selected_epoch"],
                              "validation_net_excess_return": fit["validation_net_excess_return"]}), flush=True)
        lock = {"protocol_sha256": protocol["identity_sha256"], "model": model,
                "seeds": config["policy_seeds"],
                "policy_hashes": {str(seed): {name: sha(root / "policies" / f"seed-{seed}" / name)
                                              for name in ("policy.json", "weights.npz", "fit.json")}
                                  for seed in config["policy_seeds"]},
                "test_opened_before_lock": False}
        if lock_path.exists():
            if read(lock_path) != lock:
                raise ValueError("Frozen policy selection changed")
        else:
            _save_json(lock_path, lock)
        del training, validation
        gc.collect()
        # This is the first operation in this runner that reads final test states or rewards.
        episode, forecasts = prepare_episode(provider, forecast_root, root, model, config["test_fold"])
        topk_path = root / "native" / "topk_dropout"
        topk = native_replay(None, episode, forecasts, topk_path, config["native_backtest"],
                             protocol["identity_sha256"], model)
        initial = RLPortfolioPolicy(RLConfig(**config["policy"]), policies[0].center,
                                    policies[0].scale, config["policy_seeds"][0])
        initial.save(root / "policies" / "initial_rank_prior")
        initial_result = native_replay(initial, episode, forecasts, root / "native" / "initial_rank_prior",
                                        config["native_backtest"], protocol["identity_sha256"], model)
        results = []
        for seed, policy, fit in zip(config["policy_seeds"], policies, fits, strict=True):
            destination = root / "native" / f"rl-seed-{seed}"
            native = native_replay(policy, episode, forecasts, destination, config["native_backtest"],
                                   protocol["identity_sha256"], model)
            with torch.no_grad():
                approximate = simulate_episode(policy, episode)
            approximate_dir = root / "approximate_test" / f"seed-{seed}"
            approximate_dir.mkdir(parents=True, exist_ok=True)
            approximate.ledger.to_csv(approximate_dir / "ledger.csv", index=False)
            _save_json(approximate_dir / "summary.json", approximate.summary)
            results.append({"seed": seed, "selected_epoch": fit["selected_epoch"], **native})
        frame = pd.DataFrame(results)
        metrics = ["net_return", "net_excess_return", "maximum_drawdown", "information_ratio",
                   "mean_daily_turnover", "total_cost_ratio", "mean_exposure", "mean_holdings"]
        result = {"status": "completed", "model": model,
                  "protocol_sha256": protocol["identity_sha256"],
                  "topk_dropout": topk, "initial_rank_prior": initial_result, "rl_policies": results,
                  "rl_mean": {k: float(frame[k].mean()) if frame[k].notna().any() else None for k in metrics},
                  "rl_seed_std": {k: float(frame[k].std(ddof=1)) if frame[k].notna().sum() > 1 else None for k in metrics},
                  "rl_minus_topk_mean_net_return": float(frame.net_return.mean() - topk["net_return"]),
                  "seeds_beating_topk_net_return": int((frame.net_return > topk["net_return"]).sum()),
                  "selected_untrained_prior_count": int(sum(f["selected_epoch"] == 0 for f in fits)),
                  "elapsed_seconds": time.monotonic() - started, "finished_at_utc": _now(),
                  "scope": config["scope"], "promotion": "No automatic strategy replacement"}
        _save_json(root / "result.json", result)
        files = {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*"))
                 if p.is_file() and not set(p.relative_to(root).parts) & {"mlruns", "interrupted"}
                 and p.name not in {"complete.json", ".run.lock"}}
        _save_json(root / "complete.json", {"files": files, "protocol_sha256": protocol["identity_sha256"]})
        return verify_completed(root, protocol["identity_sha256"], model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", type=Path, required=True)
    parser.add_argument("--forecasts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model", choices=["mixer", "moe"])
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    provider, forecasts, output = (p.expanduser().resolve() for p in (args.provider, args.forecasts, args.output))
    if output == provider or output == forecasts or provider in output.parents or forecasts in output.parents:
        raise ValueError("Portfolio results require a separate output directory")
    protocol = register(provider, forecasts, output, args.config)
    if args.register_only:
        print(json.dumps({"status": "registered", "identity": protocol["identity_sha256"]}))
        return
    for model in protocol["config"]["models"]:
        if args.model is None or args.model == model:
            print(json.dumps(run_model(provider, forecasts, output, protocol, model), indent=2))


if __name__ == "__main__":
    main()
