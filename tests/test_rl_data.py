"""Chronology and reward-accounting checks independent of the allocation learner."""

import numpy as np
import pandas as pd
import pytest

from financial_ts.rl_data import FEATURE_COLUMNS, build_episode_panel, net_portfolio_summary


def market_fixture():
    calendar = pd.bdate_range("2018-01-01", periods=100)
    index = pd.MultiIndex.from_product([calendar, ["A", "B"]], names=["datetime", "instrument"])
    market = pd.DataFrame({"close": np.repeat(np.arange(100) + 100.0, 2), "volume": 1000.0}, index=index)
    prediction_index = pd.MultiIndex.from_product([calendar[70:75], ["A", "B"]], names=index.names)
    predictions = pd.DataFrame({"score": np.tile([0.1, 0.2], 5)}, index=prediction_index)
    return predictions, market, calendar


def test_future_prices_change_rewards_but_never_prior_observations():
    pred, market, calendar = market_fixture()
    panel, _ = build_episode_panel(pred, market, calendar)
    changed = market.copy()
    changed.loc[(slice(calendar[72], None), slice(None)), "close"] *= 5
    changed.loc[(slice(calendar[71], None), slice(None)), "volume"] *= 20
    altered, _ = build_episode_panel(pred, changed, calendar)
    pd.testing.assert_frame_equal(panel.loc[calendar[70], list(FEATURE_COLUMNS)], altered.loc[calendar[70], list(FEATURE_COLUMNS)])
    assert panel.loc[(calendar[70], "A"), "entry_date"] == calendar[71]
    assert panel.loc[(calendar[70], "A"), "exit_date"] == calendar[72]
    assert panel.loc[(calendar[70], "A"), "raw_return"] == pytest.approx(172 / 171 - 1)
    assert altered.loc[(calendar[70], "A"), "raw_return"] == pytest.approx(5 * 172 / 171 - 1)


def test_future_missingness_does_not_change_candidate_roster():
    pred, market, calendar = market_fixture()
    market.loc[(calendar[72], "A"), "close"] = np.nan
    panel, receipt = build_episode_panel(pred, market, calendar)
    assert panel.index.equals(pred.index)
    assert panel.loc[(calendar[70], "A"), "raw_return"] == 0
    assert receipt["stale_exit_marks"] == 1
    assert receipt["future_missingness_used_for_roster"] is False


def test_learning_label_cannot_silently_replace_financial_reward():
    pred, market, calendar = market_fixture()
    pred["label"] = 2.0
    with pytest.raises(ValueError, match="raw delayed-close"):
        build_episode_panel(pred, market, calendar)


def test_episode_gaps_are_explicit_resets_not_consecutive_days():
    pred, market, calendar = market_fixture()
    pred = pred.drop(calendar[72], level="datetime")
    with pytest.raises(ValueError, match="contiguous"):
        build_episode_panel(pred, market, calendar)


def test_first_day_loss_is_included_in_drawdown_and_account_reconciliation():
    report = pd.DataFrame({"return": [-.1, .05], "cost": [.01, .01], "bench": [0., .01], "turnover": [.5, .1]}, index=pd.bdate_range("2025-01-01", periods=2))
    report["account"] = 100 * (1 + report["return"] - report.cost).cumprod()
    summary = net_portfolio_summary(report, initial_account=100)
    assert summary["maximum_drawdown"] == pytest.approx(-.11)
    assert summary["net_return"] == pytest.approx(.89 * 1.04 - 1)
    report.loc[report.index[1], "account"] += 2
    with pytest.raises(ValueError, match="reconcile"):
        net_portfolio_summary(report, initial_account=100)
