#!/usr/bin/env python3
"""Retain actual simulated order results from an identical native Qlib replay.

This supplements completed HPO backtests without changing their frozen files.
It observes native SimulatorExecutor results, then requires exact holdings and
prices, audits account roundoff, and reconciles order values, fees and cash flows.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from financial_ts.cn_portfolio import replay_cn_portfolio
from financial_ts.workflow import _save_json


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare_replays(original_path, replay_path):
    """Require exact holdings/prices; permit only account-sum float roundoff."""
    original = pd.read_csv(
        original_path / "portfolio.csv",
        index_col="datetime",
        parse_dates=True,
        float_precision="round_trip",
    )
    replay = pd.read_csv(
        replay_path / "portfolio.csv",
        index_col="datetime",
        parse_dates=True,
        float_precision="round_trip",
    )
    pd.testing.assert_index_equal(original.index, replay.index, exact=True)
    pd.testing.assert_index_equal(original.columns, replay.columns, exact=True)
    errors = {}
    for column in original:
        atol = 2e-14 if column in {"return", "turnover", "cost", "bench"} else 1e-6
        if not np.allclose(original[column], replay[column], rtol=2e-14, atol=atol):
            raise ValueError(f"Native replay differs beyond floating-point tolerance: {column}")
        errors[column] = float((original[column] - replay[column]).abs().max())
    with gzip.open(original_path / "positions.json.gz", "rt") as source:
        positions_a = json.load(source)["positions"]
    with gzip.open(replay_path / "positions.json.gz", "rt") as source:
        positions_b = json.load(source)["positions"]
    for a, b in zip(positions_a, positions_b, strict=True):

        def holdings(position):
            return [
                (h["instrument"], h["amount"], h["price"], h["count_day"])
                for h in position["holdings"]
            ]

        if a["datetime"] != b["datetime"] or holdings(a) != holdings(b):
            raise ValueError("Native replay's daily holdings/quantities/prices differ")
    return replay, {
        "daily_holdings_quantities_prices_and_durations": "exactly identical",
        "portfolio_values": "Match within floating-point accumulation tolerance",
        "tolerance": {"relative": 2e-14, "absolute_ratios": 2e-14, "absolute_currency": 1e-6},
        "max_absolute_report_difference": errors,
    }


def order_record(order, value, cost, price, sequence):
    """Snapshot native return values; quantities/prices are Qlib-adjusted."""
    return {
        "sequence": sequence,
        "datetime": str(pd.Timestamp(order.start_time).date()),
        "instrument": order.stock_id,
        "side": "buy" if int(order.direction) == 1 else "sell",
        "requested_adjusted_amount": float(order.amount),
        "filled_adjusted_amount": float(order.deal_amount),
        "adjustment_factor": float(order.factor) if order.factor is not None else None,
        "adjusted_deal_price": float(price) if np.isfinite(price) else None,
        "trade_value": float(value),
        "cost": float(cost),
        "cash_flow": float(-order.sign * value - cost),
        "filled": bool(order.deal_amount > 0 and value > 0),
    }


@contextmanager
def capture_orders():
    """Observe the original executor after execution without changing its result."""
    from qlib.backtest.executor import SimulatorExecutor

    native = SimulatorExecutor._collect_data
    records = []

    def observed(executor, trade_decision, level=0):
        result = native(executor, trade_decision, level=level)
        executions, _ = result
        for order, value, cost, price in executions:
            records.append(order_record(order, value, cost, price, len(records)))
        return result

    with patch.object(SimulatorExecutor, "_collect_data", observed):
        yield records


def reconcile_orders(report, records, initial_account):
    """Reconcile captured execution totals to native daily accounting."""
    if not records:
        raise ValueError("Native replay produced no orders to audit")
    ledger = pd.DataFrame(records)
    ledger["datetime"] = pd.to_datetime(ledger["datetime"])
    if not ledger["datetime"].isin(report.index).all():
        raise ValueError("Captured order date lies outside the portfolio report")
    daily = ledger.groupby("datetime")[["trade_value", "cost", "cash_flow"]].sum()
    daily = daily.reindex(report.index, fill_value=0.0)
    targets = {
        "trade_value": report["total_turnover"].diff().fillna(report["total_turnover"].iloc[0]),
        "cost": report["total_cost"].diff().fillna(report["total_cost"].iloc[0]),
        "cash_flow": report["cash"].diff().fillna(report["cash"].iloc[0] - initial_account),
    }
    errors = {}
    for key, target in targets.items():
        if not np.allclose(daily[key], target, rtol=2e-10, atol=1e-5):
            raise ValueError(f"Captured orders do not reconcile native daily {key}")
        errors[key] = float((daily[key] - target).abs().max())
        daily[f"native_{key}"] = target
        daily[f"{key}_error"] = daily[key] - target
    filled = ledger.loc[ledger.filled]
    return (
        ledger,
        daily,
        {
            "status": "passed",
            "sessions": len(report),
            "submitted_orders": len(ledger),
            "filled_orders": len(filled),
            "unfilled_orders": int((~ledger.filled).sum()),
            "buy_value": float(filled.loc[filled.side == "buy", "trade_value"].sum()),
            "sell_value": float(filled.loc[filled.side == "sell", "trade_value"].sum()),
            "transaction_fees": float(ledger.cost.sum()),
            "max_daily_reconciliation_error": errors,
            "interpretation": "Actual native Qlib simulator order results, not brokerage fills. "
            "The strategy may filter unavailable stocks before order submission. "
            "Amounts and deal prices are Qlib-adjusted units.",
        },
    )


def run(backtest, provider, output):
    backtest, provider, output = (
        Path(p).expanduser().resolve() for p in (backtest, provider, output)
    )
    if output == backtest or backtest in output.parents or output in backtest.parents:
        raise ValueError("Transaction audit must be separate from the frozen backtest")
    if output == provider or provider in output.parents or output in provider.parents:
        raise ValueError("Transaction audit must be separate from the provider")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Transaction audit requires a new or empty output directory")
    result = read_json(backtest / "result.json")
    if result.get("status") != "completed":
        raise ValueError("Transaction audit requires a completed backtest")
    candidates = list(result["candidates"])
    if not candidates or any(Path(c).name != c or c in {".", ".."} for c in candidates):
        raise ValueError("Backtest candidates must be safe relative directory names")
    files = [backtest / "protocol.json", backtest / "result.json"]
    for candidate in candidates:
        files.extend(p for p in (backtest / candidate / "forecast").iterdir() if p.is_file())
        files.extend(
            backtest / candidate / "backtest" / name
            for name in ["portfolio.csv", "positions.json.gz"]
        )
    manifest = read_json(backtest / "manifest.json")
    for path in files:
        name = str(path.relative_to(backtest))
        expected = manifest["files"][name]
        if sha256(path) != expected["sha256"] or path.stat().st_size != expected["bytes"]:
            raise ValueError(f"Frozen backtest input has changed: {name}")
    output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "schema_version": 1,
        "operation": "Native Qlib order-result capture with exact holdings/price replay and account roundoff audit",
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "backtest_protocol_sha256": sha256(backtest / "protocol.json"),
        "backtest_result_sha256": sha256(backtest / "result.json"),
        "source_backtest": str(backtest),
        "selected": result["selected"],
        "candidates": candidates,
        "execution_recipe": "Unchanged retained forecast/resolved_config.json for each candidate",
        "capture_method": "Observe SimulatorExecutor._collect_data return tuples after native execution",
        "audit_script_sha256": sha256(__file__),
        "inputs": {str(p.relative_to(backtest)): sha256(p) for p in files},
    }
    _save_json(output / "protocol.json", protocol)
    shutil.copyfile(__file__, output / "audit_source.py")
    audit = {"status": "running", "selected": result["selected"], "candidates": {}}
    for candidate in candidates:
        destination = output / candidate
        destination.mkdir()
        with capture_orders() as records:
            replay_cn_portfolio(backtest / candidate / "forecast", provider, destination / "replay")
        replay, reproduction = compare_replays(
            backtest / candidate / "backtest", destination / "replay"
        )
        config = read_json(backtest / candidate / "forecast" / "resolved_config.json")
        ledger, daily, summary = reconcile_orders(replay, records, config["backtest"]["account"])
        ledger.to_csv(destination / "orders.csv", index=False, float_format="%.17g")
        daily.to_csv(destination / "daily_reconciliation.csv", float_format="%.17g")
        summary["portfolio_reproduction"] = reproduction
        _save_json(destination / "audit.json", summary)
        audit["candidates"][candidate] = summary
    audit["status"] = "completed"
    audit["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    _save_json(output / "result.json", audit)
    _save_json(
        output / "manifest.json",
        {
            "schema_version": 1,
            "files": {
                str(path.relative_to(output)): {
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
                for path in sorted(output.rglob("*"))
                if path.is_file()
            },
        },
    )
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backtest", required=True, type=Path)
    parser.add_argument("--provider", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.backtest, args.provider, args.output), indent=2))


if __name__ == "__main__":
    main()
