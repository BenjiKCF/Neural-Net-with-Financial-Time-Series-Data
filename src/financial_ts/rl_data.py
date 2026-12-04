"""Causal observations and separately timed raw returns for allocation research.

Inputs are saved out-of-sample forecasts and provider prices. No model learning
label, test metric, or future-validity mask is used to form an observation or
choose its stock roster. Missing realized prices are valued at the last known
close; these stale marks are counted and remain a simulator limitation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = (
    "score", "score_rank", "momentum_5", "momentum_20", "volatility_20", "log_volume"
)


def build_episode_panel(
    predictions: pd.DataFrame,
    market: pd.DataFrame,
    calendar: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, dict]:
    """Build states at close t and rewards from closes t+1 to t+2.

    ``market`` must contain close/volume for every forecast instrument across
    at least 64 preceding observed sessions and through the final exit date.
    Each missing close is forward-filled chronologically within its stock for
    valuation only. No backfill, future-row exclusion, or fitted normalization
    is performed here. The policy fits its own scaler on training states only.
    """
    expected = ["datetime", "instrument"]
    if list(predictions.index.names) != expected or list(market.index.names) != expected:
        raise ValueError("Require (datetime, instrument) indexed forecasts and market prices")
    if predictions.empty or not predictions.index.is_unique or not market.index.is_unique:
        raise ValueError("Forecast/market rosters must be nonempty and unique")
    if "score" not in predictions or not np.isfinite(predictions.score).all():
        raise ValueError("Forecast scores must be finite")
    if not {"close", "volume"}.issubset(market.columns):
        raise ValueError("Raw close and volume are required")
    calendar = pd.DatetimeIndex(calendar)
    if not calendar.is_unique or not calendar.is_monotonic_increasing or calendar.hasnans:
        raise ValueError("Observed-session calendar must be sorted, finite and unique")
    dates = pd.DatetimeIndex(predictions.index.get_level_values("datetime").unique()).sort_values()
    loc = calendar.get_indexer(dates)
    if (loc < 64).any() or loc[-1] + 2 >= len(calendar):
        raise ValueError("Require 64 preceding observed sessions and two realized exit sessions")
    if not np.array_equal(loc, np.arange(loc[0], loc[-1] + 1)):
        raise ValueError("Each episode must comprise contiguous observed signal sessions")
    symbols = sorted(predictions.index.get_level_values("instrument").unique())
    history = calendar[loc[0] - 64:loc[-1] + 3]
    raw_close = market.close.unstack("instrument").reindex(index=history, columns=symbols)
    raw_volume = market.volume.unstack("instrument").reindex(index=history, columns=symbols)
    if np.isinf(raw_close.to_numpy()).any() or (raw_close <= 0).any().any():
        raise ValueError("Observed closes must be positive and finite or missing")
    close = raw_close.ffill()
    returns = close.pct_change(fill_method=None)
    frames = {
        "momentum_5": close / close.shift(5) - 1,
        "momentum_20": close / close.shift(20) - 1,
        "volatility_20": returns.rolling(20, min_periods=2).std(ddof=0),
        "log_volume": np.log1p(raw_volume.where(raw_volume >= 0)),
        "raw_return": close.shift(-2) / close.shift(-1) - 1,
        "entry_price": close.shift(-1),
        "exit_price": close.shift(-2),
        "signal_price": close,
        "stale_signal_mark": raw_close.isna(),
        "stale_entry_mark": raw_close.shift(-1).isna(),
        "stale_exit_mark": raw_close.shift(-2).isna(),
    }
    panel = predictions[["score"]].sort_index().copy()
    for name, frame in frames.items():
        frame.index.name, frame.columns.name = "datetime", "instrument"
        stacked = frame.stack(future_stack=True)
        panel[name] = stacked.reindex(panel.index)
    if not np.isfinite(panel[["signal_price", "raw_return"]].to_numpy()).all():
        raise ValueError("A forecast stock has no causal mark or fully valued reward interval")
    panel["score_rank"] = panel.groupby(level="datetime").score.rank(pct=True, method="average")
    feature_names = ["momentum_5", "momentum_20", "volatility_20", "log_volume"]
    feature_values = panel[feature_names].replace([np.inf, -np.inf], np.nan)
    panel["missing_causal_features"] = feature_values.isna().sum(axis=1)
    panel[feature_names] = feature_values.fillna(0.0)
    entry = dict(zip(dates, calendar[loc + 1]))
    exit_dates = dict(zip(dates, calendar[loc + 2]))
    panel["entry_date"] = panel.index.get_level_values("datetime").map(entry)
    panel["exit_date"] = panel.index.get_level_values("datetime").map(exit_dates)
    label_check = None
    if "label" in predictions:
        known = predictions.label.reindex(panel.index)
        compare = np.isfinite(known) & ~panel.stale_entry_mark & ~panel.stale_exit_mark
        error = np.abs(known[compare] - panel.loc[compare, "raw_return"])
        label_check = {"rows": int(compare.sum()), "max_absolute_error": float(error.max()) if len(error) else None}
        # Qlib expressions operate on provider float32 values; allow their
        # arithmetic rounding but reject normalized labels or a timing shift.
        if len(error) and error.max() > 2e-6:
            raise ValueError("Saved learning labels disagree with raw delayed-close returns")
    receipt = {
        "signal_start": dates[0].date().isoformat(),
        "signal_end": dates[-1].date().isoformat(),
        "signal_sessions": len(dates), "rows": len(panel), "instruments": len(symbols),
        "feature_information": "Observed through signal close t only; no fitted preprocessing",
        "reward": "Last-observed close[t+2] / last-observed close[t+1] - 1",
        "future_missingness_used_for_roster": False,
        "missing_causal_feature_cells_imputed_zero": int(panel.missing_causal_features.sum()),
        "stale_signal_marks": int(panel.stale_signal_mark.sum()),
        "stale_entry_marks": int(panel.stale_entry_mark.sum()),
        "stale_exit_marks": int(panel.stale_exit_mark.sum()),
        "raw_label_cross_check": label_check,
    }
    return panel, receipt


def net_portfolio_summary(report: pd.DataFrame, initial_account: float = 100_000_000) -> dict:
    """Compute returns/drawdown using the native account's net daily returns."""
    values = report[["return", "cost", "bench", "turnover"]]
    if values.empty or not np.isfinite(values.to_numpy()).all():
        raise ValueError("Native portfolio report must be nonempty and finite")
    net = values["return"] - values["cost"]
    if (net <= -1).any() or (values.bench <= -1).any():
        raise ValueError("Positive compounded portfolio and benchmark NAV are required")
    wealth = np.r_[1.0, (1 + net).cumprod().to_numpy()]
    excess = net - values.bench
    std = float(excess.std(ddof=1))
    result = {
        "days": len(report), "start": str(report.index.min().date()),
        "end": str(report.index.max().date()),
        "net_return": float(wealth[-1] - 1),
        "benchmark_return": float((1 + values.bench).prod() - 1),
        "net_excess_return": float(wealth[-1] - (1 + values.bench).prod()),
        "maximum_drawdown": float(np.min(wealth / np.maximum.accumulate(wealth) - 1)),
        "information_ratio": float(excess.mean() / std * np.sqrt(252)) if std > 0 else None,
        "mean_daily_turnover": float(values.turnover.mean()),
        "total_cost_ratio": float(values.cost.sum()),
        "net_final_account": float(initial_account * wealth[-1]),
    }
    if "account" in report:
        account_error = np.abs(initial_account * wealth[1:] - report.account.to_numpy())
        if not np.allclose(initial_account * wealth[1:], report.account, rtol=1e-9, atol=1e-5):
            raise ValueError("Native account does not reconcile with compounded net returns")
        result["maximum_account_reconciliation_error"] = float(account_error.max())
    return result
