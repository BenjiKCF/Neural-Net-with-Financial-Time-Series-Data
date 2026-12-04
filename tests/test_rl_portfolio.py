"""Economic/timing tests for the research policy, not profit claims."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from financial_ts.rl_portfolio import (
    FEATURE_COLUMNS,
    PortfolioEpisode,
    QlibRLWeightStrategy,
    RLConfig,
    RLPortfolioPolicy,
    fit_rl_portfolio,
    self_financing_rebalance,
    simulate_episode,
)


def episode(start="2020-01-01", periods=8, name="train", n_stocks=6):
    dates = pd.bdate_range(start, periods=periods + 2)
    symbols = [f"S{i}" for i in range(n_stocks)]
    rows = []
    for i, date in enumerate(dates[:-2]):
        for j, symbol in enumerate(symbols):
            rows.append({"datetime": date, "instrument": symbol,
                         "score": (j + 1) / n_stocks / 100,
                         "score_rank": (j + 1) / n_stocks,
                         "momentum_5": -j / 10, "momentum_20": j / 20,
                         "volatility_20": 0.01 + j / 1000, "log_volume": 10 + j,
                         "raw_return": 0.04 if j < 2 else -0.04,
                         "entry_date": dates[i + 1], "exit_date": dates[i + 2],
                         "benchmark_return": 0.001})
    frame = pd.DataFrame(rows).set_index(["datetime", "instrument"])
    return PortfolioEpisode(name, frame, {"score_source": "prequential_oos",
                            "latest_forecaster_label_date": str(dates[0] - pd.Timedelta(days=3)),
                            "source": "synthetic-test-only"})


def policy(config=None):
    return RLPortfolioPolicy(config or RLConfig(max_positions=2),
                             np.zeros(len(FEATURE_COLUMNS)), np.ones(len(FEATURE_COLUMNS)), 42)


def test_costs_are_self_financing_and_target_weights_remain_postfee_weights():
    fraction, buy, sell = self_financing_rebalance({}, {"A": 0.95}, 0.01, 0.02)
    assert fraction == pytest.approx(1 / 1.0095)
    assert buy == pytest.approx(0.95 / 1.0095)
    assert sell == 0
    assert fraction + 0.01 * buy == pytest.approx(1)
    assert (1 - fraction) + 0.95 * fraction + 0.05 * fraction == pytest.approx(1)
    fraction, buy, sell = self_financing_rebalance({"A": 0.95}, {}, 0.01, 0.02)
    assert fraction == pytest.approx(1 - 0.95 * 0.02)
    assert buy == 0
    assert sell == pytest.approx(0.95)


def test_unaffordable_or_short_targets_are_rejected():
    with pytest.raises(ValueError, match="fully funded"):
        self_financing_rebalance({}, {"A": 1.1}, 0.01, 0.01)
    with pytest.raises(ValueError, match="long-only"):
        self_financing_rebalance({}, {"A": -0.1}, 0.01, 0.01)


def test_policy_observes_no_forward_return_or_execution_time_drift(monkeypatch):
    original = episode()
    modified = episode()
    # Modify a return unknown to decisions on its signal date and the next date.
    first_date = modified.first_signal
    modified.panel.loc[(first_date, "S5"), "raw_return"] = 4.0
    model = policy()
    observed = []
    original_action = model._action

    def capture(features, current_weights, **kwargs):
        observed.append(dict(current_weights))
        return original_action(features, current_weights, **kwargs)

    monkeypatch.setattr(model, "_action", capture)
    base = simulate_episode(model, original)
    original_observations = observed.copy()
    observed.clear()
    changed = simulate_episode(model, modified)
    # The model observes features and committed holdings, never the reward column
    # or the future drift used only by the execution cost calculation.
    pd.testing.assert_frame_equal(base.weights, changed.weights)
    assert observed == original_observations
    assert base.ledger.iloc[0].net_return != changed.ledger.iloc[0].net_return
    assert base.ledger.iloc[1].cost_fraction != changed.ledger.iloc[1].cost_fraction


def test_only_past_features_change_appropriate_actions():
    item = episode()
    model = policy()
    before = simulate_episode(model, item)
    last = item.panel.index.get_level_values("datetime").max()
    item.panel.loc[(last, "S0"), "score_rank"] = 100
    after = simulate_episode(model, item)
    pd.testing.assert_frame_equal(before.weights.loc[before.weights.datetime < last],
                                  after.weights.loc[after.weights.datetime < last])
    assert "S0" in set(after.weights.loc[after.weights.datetime == last, "instrument"])


def test_cap_cash_and_available_universe_are_respected():
    item = episode(n_stocks=6)
    first = item.panel.xs(item.first_signal, level="datetime")
    model = policy(RLConfig(max_positions=3, max_weight=0.02, max_gross=0.95))
    targets = model.target_weights(first)
    assert len(targets) == 3
    assert sum(targets.values()) == pytest.approx(0.06)
    assert max(targets.values()) <= 0.02
    # A learned zero-exposure action really produces cash, without forced stocks.
    with torch.no_grad():
        model.actor.exposure[-1].bias.copy_(torch.tensor([10.0, 0.0, 0.0]))
    assert model.target_weights(first) == {}
    result = simulate_episode(model, item)
    np.testing.assert_array_equal(result.ledger.net_return, np.zeros(len(result.ledger)))


def test_missing_rewards_cannot_remove_candidates_or_pass_silently():
    item = episode()
    item.panel.loc[(item.first_signal, "S5"), "raw_return"] = np.nan
    with pytest.raises(ValueError, match="Missing raw returns"):
        simulate_episode(policy(), item)
    result = simulate_episode(policy(RLConfig(max_positions=2, missing_return="zero_mark")), item)
    assert result.summary["missing_reward_candidates"] == 1
    assert result.summary["held_missing_reward"] == 1
    assert "S5" in set(result.weights.loc[result.weights.datetime == item.first_signal, "instrument"])


def test_episode_provenance_rejects_in_sample_scores_or_unavailable_labels():
    item = episode()
    with pytest.raises(ValueError, match="out-of-sample"):
        PortfolioEpisode("bad", item.panel, {**item.provenance, "score_source": "in_sample"})
    with pytest.raises(ValueError, match="available before"):
        PortfolioEpisode("bad", item.panel, {**item.provenance,
                         "latest_forecaster_label_date": str(item.first_signal)})


def test_calendar_gaps_require_separate_episodes():
    item = episode()
    dates = item.panel.index.get_level_values("datetime").unique()
    missing = item.panel.loc[item.panel.index.get_level_values("datetime") != dates[3]]
    with pytest.raises(ValueError, match="consecutive"):
        PortfolioEpisode("gapped", missing, item.provenance)


def test_training_must_precede_validation_and_uses_train_only_normalization():
    train, valid = episode(), episode("2021-01-01", name="valid")
    valid.panel["log_volume"] += 1000
    fit = fit_rl_portfolio([train], [valid], RLConfig(epochs=1, max_positions=2))
    assert fit.policy.center[-1] == pytest.approx(train.panel.log_volume.mean())
    with pytest.raises(ValueError, match="before validation"):
        fit_rl_portfolio([valid], [train], RLConfig(epochs=1))
    duplicate = episode("2020-01-02", name="overlap")
    with pytest.raises(ValueError, match="overlap"):
        fit_rl_portfolio([train, duplicate], [valid], RLConfig(epochs=1))


def test_policy_gradient_learns_from_raw_rewards_and_retains_initial_control():
    train = episode(periods=24)
    valid = episode("2021-01-01", periods=8, name="valid")
    config = RLConfig(epochs=30, learning_rate=0.03, hidden_size=8, max_positions=2,
                      max_weight=0.475, gamma=0.9)
    fit = fit_rl_portfolio([train], [valid], config, seed=42)
    assert len(fit.history) == config.epochs + 1
    initial = fit.history[0]["mean_validation_net_excess_return"]
    assert fit.selection_metric > initial + 0.05
    assert fit.selected_epoch > 0
    assert fit.policy.metadata["initial_policy_selected"] is False
    assert fit.selection_metric == max(r["mean_validation_net_excess_return"] for r in fit.history)


def test_episode_resets_and_numeric_checkpoint_replay(tmp_path):
    item = episode()
    model = policy()
    first = simulate_episode(model, item)
    second = simulate_episode(model, item)
    pd.testing.assert_frame_equal(first.ledger, second.ledger)
    model.save(tmp_path)
    recovered = RLPortfolioPolicy.load(tmp_path)
    replay = simulate_episode(recovered, item)
    pd.testing.assert_frame_equal(first.ledger, replay.ledger)
    pd.testing.assert_frame_equal(first.weights, replay.weights)
    assert not list(tmp_path.glob("*.pkl"))
    with (tmp_path / "weights.npz").open("ab") as out:
        out.write(b"tamper")
    with pytest.raises(ValueError, match="hash"):
        RLPortfolioPolicy.load(tmp_path)


def test_native_qlib_adapter_preserves_one_signal_lag_and_does_not_double_apply_gross():
    item = episode()
    model = policy(RLConfig(max_positions=2, max_weight=0.475))
    signal = item.panel.score
    adapter = QlibRLWeightStrategy(policy=model, feature_panel=item.panel, signal=signal)
    date = item.first_signal
    adapter.level_infra = SimpleNamespace(get=lambda key: SimpleNamespace(
        get_trade_step=lambda: 0,
        get_step_time=lambda step, shift: (date, date + pd.Timedelta(hours=23)),
    ))
    current = SimpleNamespace(get_stock_weight_dict=lambda only_stock=False: {})
    frame = item.panel.xs(date, level="datetime")
    expected = model.target_weights(frame)
    targets = adapter.generate_target_weight_position(frame.score, current, None, None)
    assert sum(targets.values()) == pytest.approx(1.0)
    assert {s: w * 0.95 for s, w in targets.items()} == pytest.approx(expected)
    assert set(adapter.feature_panel.columns) == set(FEATURE_COLUMNS)
    with pytest.raises(ValueError, match="risk_degree"):
        QlibRLWeightStrategy(policy=model, feature_panel=item.panel, signal=signal, risk_degree=1.0)
