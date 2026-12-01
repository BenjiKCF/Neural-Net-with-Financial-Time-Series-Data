#!/usr/bin/env python3
"""Backtest validation-selected HPO forecasts with native Qlib reports.

The execution recipe is fixed before replay. Prediction/label files are copied
unchanged from completed research evidence; market prices come from the exact
registered provider. This adapter never selects a model using portfolio returns.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from financial_ts.cn_portfolio import replay_cn_portfolio
from financial_ts.hpo import _score
from financial_ts.qlib_visuals import export_qlib_figures
from financial_ts.workflow import LABEL, _provider_fingerprint, _save_json

BACKTEST = {
    "enabled": True,
    "topk": 50,
    "n_drop": 5,
    "risk_degree": 0.95,
    "account": 100_000_000,
    "benchmark": "SH000300",
    "open_cost": 0.0005,
    "close_cost": 0.0015,
    "min_cost": 5.0,
    "limit_threshold": 0.095,
    "trade_unit": 100,
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def predictions(path):
    frame = pd.read_csv(
        path,
        parse_dates=["datetime"],
        dtype={"instrument": str},
        keep_default_na=False,
        na_values={"score": ["", "NaN", "nan"], "label": ["", "NaN", "nan"]},
        float_precision="round_trip",
    ).set_index(["datetime", "instrument"])
    if not {"score", "label"}.issubset(frame) or not frame.index.is_unique or frame.empty:
        raise ValueError("Forecasts require unique datetime/instrument endpoints, score and label")
    if not np.isfinite(frame.score).all() or np.isinf(frame.label).any():
        raise ValueError("Scores must be finite; labels may be missing but not infinite")
    return frame


def load_study(study, additional_references=()):
    """Validate selection and every used input before constructing a portfolio."""
    study = Path(study).resolve()
    protocol = read_json(study / "protocol.json")
    result = read_json(study / "result.json")
    lock = read_json(study / "selection_lock.json")
    if result.get("status") != "completed":
        raise ValueError("Backtest requires a completed forecast experiment")
    if protocol.get("label") != LABEL:
        raise ValueError("This next-close replay requires the declared one-session Qlib label")
    if lock.get("test_used_for_selection") is not False:
        raise ValueError("The model must have been selected on validation before test evaluation")
    if lock.get("selected") != result.get("selected"):
        raise ValueError("Selected model differs from the frozen selection lock")
    if lock.get("protocol_sha256") != protocol.get("identity_sha256"):
        raise ValueError("Selection lock and protocol identities differ")
    if result.get("selection_lock_sha256") != sha256(study / "selection_lock.json"):
        raise ValueError("Selection-lock contents differ from the completed result")
    if result.get("test_period") != protocol["folds"][-1]["segments"]["test"]:
        raise ValueError("Forecast period differs from the registered final fold")
    candidates = list(dict.fromkeys([result["selected"], "incumbent", *additional_references]))
    if any(
        candidate not in result["test"] or candidate not in lock["candidates"]
        for candidate in candidates
    ):
        raise ValueError("Every requested candidate needs an already evaluated locked forecast")
    source_files = [
        study / name for name in ("protocol.json", "result.json", "selection_lock.json")
    ]
    frames, paths = {}, {}
    for candidate in candidates:
        if not candidate or Path(candidate).name != candidate or candidate in {".", ".."}:
            raise ValueError("Candidate names must be safe relative directory names")
        path = study / f"test-{candidate}.csv.gz"
        if not path.is_file():
            path = study / f"test-{candidate}.csv"
        frame = predictions(path)
        observed, _, _ = _score(frame.score, frame.label)
        expected = result["test"][candidate]
        for key in ("rank_ic", "ic", "rmse", "mae", "evaluated_count", "prediction_count"):
            if not np.isclose(observed[key], expected[key], rtol=2e-7, atol=2e-9):
                raise ValueError(f"Retained forecast does not reproduce {candidate}.{key}")
        if frames:
            reference = next(iter(frames.values()))
            if not frame.index.equals(reference.index) or not np.array_equal(
                frame.label.to_numpy(), reference.label.to_numpy(), equal_nan=True
            ):
                raise ValueError(
                    "Portfolio controls must use identical forecast endpoints and labels"
                )
        frames[candidate], paths[candidate] = frame, path
        source_files.append(path)
    manifest_path = study / "manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        for path in source_files:
            record = manifest["files"][path.name]
            if record["sha256"] != sha256(path) or record["bytes"] != path.stat().st_size:
                raise ValueError(f"Retained study input differs from manifest: {path.name}")
        source_files.append(manifest_path)
    return {
        "protocol": protocol,
        "result": result,
        "lock": lock,
        "candidates": candidates,
        "frames": frames,
        "paths": paths,
        "input_files": {
            path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
            for path in source_files
        },
    }


def prepare_replay_source(study_data, candidate, destination):
    """Adapt HPO metadata to the existing native replay contract, preserving scores."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    path = study_data["paths"][candidate]
    suffix = ".csv.gz" if path.suffix == ".gz" else ".csv"
    shutil.copyfile(path, destination / f"predictions{suffix}")
    if sha256(path) != sha256(destination / f"predictions{suffix}"):
        raise ValueError("Forecast copy changed bytes")
    protocol, result = study_data["protocol"], study_data["result"]
    config = {
        "region": "cn",
        "instruments": "csi300",
        "segments": protocol["folds"][-1]["segments"],
        "backtest": BACKTEST,
    }
    run = {
        "status": "forecasts_completed",
        "operation": "Adapter of retained HPO evidence for native Qlib portfolio replay",
        "provider": protocol["provider"],
        "source_study_identity_sha256": protocol["identity_sha256"],
        "source_study_name": protocol["config"]["name"],
        "candidate": candidate,
        "validation_selected": candidate == result["selected"],
        "forecast_source_sha256": sha256(path),
        "selection_lock_sha256": result["selection_lock_sha256"],
        "forecast_rows_with_missing_labels_are_retained_for_trading": True,
    }
    _save_json(destination / "resolved_config.json", config)
    _save_json(destination / "run.json", run)
    _save_json(destination / "metrics.json", {"test": result["test"][candidate]})
    return destination


def compounded_drawdown(returns):
    """Negative peak-to-trough drawdown, including the initial unit NAV."""
    returns = np.asarray(returns, dtype=float)
    if returns.ndim != 1 or not len(returns) or not np.isfinite(returns).all():
        raise ValueError("Returns must be a nonempty finite daily series")
    if (returns <= -1).any():
        raise ValueError("Compounded drawdown requires positive NAV")
    wealth = np.r_[1.0, np.cumprod(1.0 + returns)]
    return float((wealth / np.maximum.accumulate(wealth) - 1.0).min())


def summarize_portfolio(report, metrics):
    net = report["return"] - report["cost"]
    portfolio = metrics["portfolio"]
    return portfolio | {
        "portfolio_start": str(report.index.min().date()),
        "portfolio_end": str(report.index.max().date()),
        "portfolio_days": len(report),
        "net_minus_benchmark_total_return": (
            portfolio["net_cumulative_return"] - portfolio["benchmark_cumulative_return"]
        ),
        "compounded_net_max_drawdown": compounded_drawdown(net),
        "compounded_benchmark_max_drawdown": compounded_drawdown(report["bench"]),
        "mean_daily_turnover": float(report.turnover.mean()),
        "sum_daily_turnover": float(report.turnover.sum()),
        "positive_net_days": int((net > 0).sum()),
        "total_return_convention": "Compounded daily returns; difference is percentage-point difference, not a compounded daily excess series",
    }


def reconcile_accounts(report, position_path):
    """Check compounded net returns against native cash/holdings/account records."""
    with gzip.open(position_path, "rt", encoding="utf-8") as stream:
        rows = json.load(stream)["positions"]
    dates = pd.DatetimeIndex([row["datetime"] for row in rows])
    if not dates.equals(report.index):
        raise ValueError("Native holdings and portfolio dates differ")
    accounts = np.asarray([row["account"] for row in rows], dtype=float)
    valued = np.asarray(
        [
            row["cash"] + sum(stock["amount"] * stock["price"] for stock in row["holdings"])
            for row in rows
        ]
    )
    compounded = BACKTEST["account"] * (1 + report["return"] - report["cost"]).cumprod().to_numpy()
    if not np.allclose(accounts, valued, rtol=2e-10, atol=1e-5):
        raise ValueError("Native holdings plus cash do not reconcile to account values")
    if not np.allclose(accounts, compounded, rtol=2e-10, atol=1e-5):
        raise ValueError(
            "Compounded net portfolio returns do not reconcile to native account values"
        )
    return {
        "status": "passed",
        "days": len(rows),
        "initial_account": BACKTEST["account"],
        "final_account": float(accounts[-1]),
        "final_cash": rows[-1]["cash"],
        "final_holdings": len(rows[-1]["holdings"]),
        "max_holdings_cash_account_error": float(np.max(np.abs(accounts - valued))),
        "max_compounded_account_error": float(np.max(np.abs(accounts - compounded))),
        "interpretation": "Numerical reconciliation of Qlib simulation accounts; not brokerage settlement or liquidity validation.",
    }


def report_markdown(receipt):
    lines = [
        "# MIRA — native Qlib backtest of locked research forecasts",
        "",
        f"Validation-selected candidate: **{receipt['selected']}**. The portfolio recipe was fixed before replay; portfolio returns do not change model selection.",
        "",
        "| Forecast | Gross total return | Net total return | CSI300 total return | Net minus CSI300 | Compounded net max drawdown | Mean daily turnover |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for candidate, result in receipt["candidates"].items():
        p = result["portfolio"]
        lines.append(
            f"| {candidate}{' (validation-selected)' if candidate == receipt['selected'] else ' (control)'} "
            f"| {p['gross_cumulative_return']:.3%} | {p['net_cumulative_return']:.3%} "
            f"| {p['benchmark_cumulative_return']:.3%} | {100 * p['net_minus_benchmark_total_return']:+.3f} pp "
            f"| {p['compounded_net_max_drawdown']:.3%} | {p['mean_daily_turnover']:.3%} |"
        )
    lines += [
        "",
        "Top50/Drop5; 95% target exposure; RMB100 million initial simulated account; next-close execution; 5bps entry/15bps exit; RMB5 minimum fee; 100-share lots; the existing 9.5% price-limit proxy; suspensions blocked. CSI300 (`SH000300`) is the benchmark. Prices and benchmark observations come from the exact registered provider, never from labels. Final positions are marked to market, without forced liquidation.",
        "",
        "The table compounds daily returns and includes initial NAV in drawdown. Native Qlib figures instead accumulate daily returns additively, and its risk reports use 238 sessions/year. The plots are labeled accordingly. Forecast quintile returns are label diagnostics before costs, not executed long-short strategies.",
        "",
        "This is a short, previously inspected historical simulation. No liquidity/market-impact model is included; historical membership and adjusted prices are not certified point-in-time snapshots. Inspect each source-gap holdings audit for actual terminated-series exposure. The result does not establish prospective profitability.",
        "",
        "## Native figures and retained evidence",
        "",
    ]
    for candidate, result in receipt["candidates"].items():
        lines += [
            f"### {candidate}",
            "",
            f"[Offline interactive Qlib report]({candidate}/qlib/report.html) · [Chart provenance]({candidate}/qlib/manifest.json) · [Daily portfolio]({candidate}/backtest/portfolio.csv) · [Native risk]({candidate}/backtest/native_risk.csv) · [Positions]({candidate}/backtest/positions.json.gz) · [Account reconciliation]({candidate}/account_audit.json) · [Replay receipt]({candidate}/backtest/replay_manifest.json) · [Source-gap holdings]({candidate}/backtest/source_gap_holdings.json)",
            "",
        ]
        if result["charts"]["export_png"]:
            lines += [f"![Native Qlib portfolio report]({candidate}/qlib/portfolio.png)", ""]
    lines += [
        "[Protocol](protocol.json) · [Numerical comparison](result.json) · [File manifest](manifest.json)",
        "",
        "Qlib sources: [backtest and strategy documentation](https://qlib.readthedocs.io/en/latest/component/strategy.html), [native analysis/report documentation](https://qlib.readthedocs.io/en/latest/component/report.html).",
        "",
    ]
    return "\n".join(lines)


def run(study, provider, output, *, additional_references=(), export_png=True):
    study, provider, output = (Path(p).expanduser().resolve() for p in (study, provider, output))
    if (
        output == study
        or output == provider
        or output in study.parents
        or study in output.parents
        or provider in output.parents
    ):
        raise ValueError("Output must be separate from source evidence and provider")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output must be new or empty; completed evidence is not overwritten")
    data = load_study(study, additional_references)
    fingerprint = _provider_fingerprint(provider)
    if fingerprint != data["protocol"]["provider"]:
        raise ValueError("Provider differs from the exact forecast source fingerprint")
    protocol = {
        "schema_version": 1,
        "operation": "Backtest previously validation-selected HPO forecasts with native Qlib",
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_study_name": data["protocol"]["config"]["name"],
        "source_study_identity_sha256": data["protocol"]["identity_sha256"],
        "selected": data["result"]["selected"],
        "candidates": data["candidates"],
        "selection_lock_sha256": data["result"]["selection_lock_sha256"],
        "test_period": data["result"]["test_period"],
        "provider": fingerprint,
        "provider_release": data["protocol"]["config"]["release"],
        "execution_recipe": BACKTEST,
        "input_files": data["input_files"],
        "source": {"script_sha256": sha256(__file__), "python": platform.python_version()},
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("pyqlib", "pandas", "numpy", "plotly")
        },
        "interpretation": "Fixed post-selection historical simulation. No portfolio-return-based selection; no profitability or prospective claim.",
    }
    output.mkdir(parents=True, exist_ok=True)
    _save_json(output / "protocol.json", protocol)
    receipt = {
        "schema_version": 1,
        "status": "running",
        "selected": data["result"]["selected"],
        "protocol_sha256": sha256(output / "protocol.json"),
        "candidates": {},
    }
    for candidate in data["candidates"]:
        folder = output / candidate
        source = prepare_replay_source(data, candidate, folder / "forecast")
        replay_cn_portfolio(source, provider, folder / "backtest")
        report = pd.read_csv(folder / "backtest" / "portfolio.csv", index_col=0, parse_dates=True)
        metrics = read_json(folder / "backtest" / "metrics.json")
        account_audit = reconcile_accounts(report, folder / "backtest" / "positions.json.gz")
        _save_json(folder / "account_audit.json", account_audit)
        config = data["lock"]["candidates"][candidate]
        charts = export_qlib_figures(
            data["frames"][candidate],
            report,
            folder / "qlib",
            model_name=f"MIRA {candidate} ({config['architecture']})",
            dataset_label=f"chenditc {protocol['provider_release']} · CSI300 · fixed Top50/Drop5",
            export_png=export_png,
        )
        receipt["candidates"][candidate] = {
            "architecture": config["architecture"],
            "validation_selected": candidate == receipt["selected"],
            "forecast_metrics": data["result"]["test"][candidate],
            "portfolio": summarize_portfolio(report, metrics),
            "account_audit": account_audit,
            "charts": {
                "count": len(charts["charts"]),
                "export_png": export_png,
                "omissions": charts["omissions"],
            },
            "source_gap_holdings": read_json(folder / "backtest" / "source_gap_holdings.json"),
        }
    receipt["status"] = "completed"
    receipt["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    _save_json(output / "result.json", receipt)
    (output / "README.md").write_text(report_markdown(receipt), encoding="utf-8")
    _save_json(
        output / "manifest.json",
        {
            "schema_version": 1,
            "files": {
                path.relative_to(output).as_posix(): {
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
                for path in sorted(output.rglob("*"))
                if path.is_file()
            },
        },
    )
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--provider", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--additional-reference", action="append", default=[])
    parser.add_argument("--no-png", action="store_true")
    args = parser.parse_args()
    result = run(
        args.study,
        args.provider,
        args.output,
        additional_references=args.additional_reference,
        export_png=not args.no_png,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "selected": result["selected"],
                "candidates": list(result["candidates"]),
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
