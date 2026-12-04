"""Causal, cost-aware policy-gradient stock selection for research.

The training simulator is a fractional-share, next-close approximation. The
official Qlib exchange remains the authority for out-of-sample portfolio P&L.
Signal t chooses an action before the return from close t to close t+1 is
revealed; it trades at close t+1 and earns close[t+2]/close[t+1]-1. In particular,
future price drift never enters the policy's holdings observation.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

FEATURE_COLUMNS = (
    "score", "score_rank", "momentum_5", "momentum_20", "volatility_20", "log_volume",
)


@dataclass(frozen=True)
class RLConfig:
    """A bounded recipe, not a hyperparameter search."""

    hidden_size: int = 16
    max_positions: int = 50
    max_weight: float = 0.02
    max_gross: float = 0.95
    epochs: int = 30
    learning_rate: float = 0.001
    gamma: float = 0.99
    entropy_coefficient: float = 0.001
    buy_cost: float = 0.0005
    sell_cost: float = 0.0015
    missing_return: str = "error"

    def __post_init__(self):
        for key in ("hidden_size", "max_positions", "epochs"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("max_weight", "max_gross", "gamma"):
            if not math.isfinite(getattr(self, key)) or not 0 < getattr(self, key) <= 1:
                raise ValueError(f"{key} must be in (0,1]")
        if self.max_gross > 0.95:
            raise ValueError("The registered research policy cannot invest more than 95%")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        for key in ("entropy_coefficient", "buy_cost", "sell_cost"):
            if not math.isfinite(getattr(self, key)) or not 0 <= getattr(self, key) < 1:
                raise ValueError(f"{key} must be in [0,1)")
        if self.missing_return not in {"error", "zero_mark"}:
            raise ValueError("missing_return must be error or explicitly approximate zero_mark")


@dataclass
class PortfolioEpisode:
    """An independent, consecutive signal window; every episode starts in cash.

    ``raw_return`` is an unnormalized realized close-to-close return. The
    caller must derive it from raw/adjusted prices, never from Qlib's
    cross-sectionally normalized learning labels. Missing future returns do
    not remove candidates: they either fail or use an explicitly chosen
    approximate valuation convention with missingness retained in the ledger.
    """

    name: str
    panel: pd.DataFrame
    provenance: dict

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Episode requires a nonempty name")
        frame = self.panel.copy()
        if (not isinstance(frame.index, pd.MultiIndex) or frame.index.nlevels != 2
                or set(frame.index.names) != {"datetime", "instrument"}
                or frame.empty or not frame.index.is_unique):
            raise ValueError("Episode requires a unique datetime/instrument MultiIndex")
        required = set(FEATURE_COLUMNS) | {"raw_return", "entry_date", "exit_date"}
        if not required <= set(frame.columns):
            raise ValueError(f"Missing episode columns: {sorted(required - set(frame.columns))}")
        frame = frame.reorder_levels(["datetime", "instrument"]).sort_index()
        dates = pd.DatetimeIndex(frame.index.get_level_values("datetime"))
        if (dates.hasnans or dates.tz is not None or not dates.equals(dates.normalize())
                or any(not isinstance(x, str) or not x for x in
                       frame.index.get_level_values("instrument"))):
            raise ValueError("Require daily timezone-naive dates and nonempty symbol strings")
        for key in (*FEATURE_COLUMNS, "raw_return"):
            frame[key] = pd.to_numeric(frame[key], errors="raise")
            if np.isinf(frame[key]).any():
                raise ValueError(f"Infinite values in {key}")
        if frame["score"].isna().any() or frame["score_rank"].isna().any():
            raise ValueError("Every candidate must have a finite causal score and rank")
        if (frame["raw_return"].dropna() < -1).any():
            raise ValueError("Raw simple returns cannot be below -100%")
        for key in ("entry_date", "exit_date"):
            frame[key] = pd.to_datetime(frame[key])
            values = pd.DatetimeIndex(frame[key])
            if values.hasnans or values.tz is not None or not values.equals(values.normalize()):
                raise ValueError("Entry/exit dates must be finite daily dates")
        if not ((frame.entry_date.to_numpy() > dates.to_numpy()).all()
                and (frame.exit_date > frame.entry_date).all()):
            raise ValueError("Require signal < next-close entry < following-close exit")
        grouped = frame.groupby(level="datetime", sort=True)
        if (grouped[["entry_date", "exit_date"]].nunique() != 1).any().any():
            raise ValueError("Inconsistent entry/exit dates across one signal date")
        calendar = grouped[["entry_date", "exit_date"]].first()
        if len(calendar) > 1 and (
            not np.array_equal(calendar.index.to_numpy()[1:], calendar.entry_date.to_numpy()[:-1])
            or not np.array_equal(calendar.entry_date.to_numpy()[1:],
                                  calendar.exit_date.to_numpy()[:-1])
        ):
            raise ValueError("Signal windows must be consecutive observed sessions; split gaps")
        if "benchmark_return" not in frame:
            frame["benchmark_return"] = 0.0
        if (not np.isfinite(frame.benchmark_return).all()
                or (frame.benchmark_return < -1).any()
                or (frame.groupby(level="datetime").benchmark_return.nunique() != 1).any()):
            raise ValueError("Benchmark returns must be finite and identical within each date")
        if self.provenance.get("score_source") != "prequential_oos":
            raise ValueError("Policy episodes require prequential out-of-sample forecast scores")
        latest = pd.Timestamp(self.provenance.get("latest_forecaster_label_date"))
        if (pd.isna(latest) or latest.tz is not None or latest >= dates.min()
                or not self.provenance.get("source")):
            raise ValueError("Forecaster fitting/selection labels must be available before signals")
        self.panel = frame
        self.provenance = copy.deepcopy(self.provenance)

    @property
    def first_signal(self):
        return self.panel.index.get_level_values("datetime").min()

    @property
    def last_exit(self):
        return self.panel.exit_date.max()


class _Actor(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        inputs = len(FEATURE_COLUMNS) * 2 + 1  # features, missing flags, current holdings
        self.stock = nn.Sequential(nn.Linear(inputs, hidden_size), nn.Tanh(),
                                   nn.Linear(hidden_size, 1))
        self.exposure = nn.Sequential(nn.Linear(inputs, hidden_size), nn.Tanh(),
                                      nn.Linear(hidden_size, 3))
        # The initial policy is a transparent rank prior, not a claimed learned improvement.
        nn.init.zeros_(self.stock[-1].weight)
        nn.init.zeros_(self.stock[-1].bias)
        nn.init.zeros_(self.exposure[-1].weight)
        with torch.no_grad():
            self.exposure[-1].bias.copy_(torch.tensor([-2.0, -1.0, 0.0]))

    def forward(self, inputs, raw_rank):
        stock_logits = self.stock(inputs).squeeze(-1) + raw_rank
        exposure_logits = self.exposure(inputs.mean(dim=0))
        return stock_logits, exposure_logits


class RLPortfolioPolicy:
    def __init__(self, config: RLConfig, center, scale, seed: int = 42):
        self.config = config
        self.center, self.scale = np.asarray(center, float), np.asarray(scale, float)
        shape = (len(FEATURE_COLUMNS),)
        if (self.center.shape != shape or self.scale.shape != shape
                or not np.isfinite(self.center).all() or not np.isfinite(self.scale).all()
                or (self.scale <= 0).any()):
            raise ValueError("Invalid train-only normalizer")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.actor = _Actor(config.hidden_size)
        self.seed = int(seed)
        self.metadata = {}

    def _action(self, features, current_weights, *, stochastic, generator=None):
        if (features.empty or not features.index.is_unique
                or not set(FEATURE_COLUMNS) <= set(features.columns)):
            raise ValueError("Policy requires unique, nonempty stock feature rows")
        features = features.sort_index()
        values = features.loc[:, FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        if np.isinf(values).any() or not np.isfinite(features.score_rank).all():
            raise ValueError("Invalid policy feature/rank values")
        missing = np.isnan(values)
        normalized = np.where(missing, 0, (values - self.center) / self.scale)
        weights = np.asarray([current_weights.get(x, 0.0) for x in features.index])
        if not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Holdings must be finite and long-only")
        inputs = torch.tensor(np.column_stack((np.clip(normalized, -10, 10), missing, weights)),
                              dtype=torch.float32)
        raw_rank = torch.tensor(features.score_rank.to_numpy(), dtype=torch.float32)
        logits, exposure_logits = self.actor(inputs, raw_rank)
        exposure_logp = exposure_logits.log_softmax(dim=0)
        if stochastic:
            exposure = int(torch.multinomial(exposure_logp.exp(), 1, generator=generator))
        else:
            exposure = int(exposure_logits.argmax())
        logp = exposure_logp[exposure]
        entropy = -(exposure_logp.exp() * exposure_logp).sum()
        count = min(self.config.max_positions, len(features))
        selected = []
        if exposure:
            if count == len(features):
                selected = list(range(count))
            elif stochastic:
                available = torch.ones(len(features), dtype=torch.bool)
                entropies = []
                for _ in range(count):
                    conditional = logits.masked_fill(~available, -torch.inf).log_softmax(dim=0)
                    choice = int(torch.multinomial(conditional.exp(), 1, generator=generator))
                    logp = logp + conditional[choice]
                    finite = available.clone()
                    entropies.append(-(conditional[finite].exp() * conditional[finite]).sum())
                    selected.append(choice)
                    available[choice] = False
                entropy = entropy + torch.stack(entropies).mean()
            else:
                # Sorting symbols first gives deterministic ties without using future information.
                selected = np.argsort(-logits.detach().numpy(), kind="stable")[:count].tolist()
        gross = min((exposure / 2) * self.config.max_gross,
                    len(selected) * self.config.max_weight)
        target = {str(features.index[i]): float(gross / len(selected)) for i in selected}
        return target, logp, entropy

    def target_weights(self, features: pd.DataFrame, current_weights: dict | None = None) -> dict:
        """Absolute stock/NAV targets; unallocated capital remains cash."""
        with torch.no_grad():
            target, _, _ = self._action(features, current_weights or {}, stochastic=False)
        return target

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        weights = path / "weights.npz"
        np.savez_compressed(weights, **{k: v.detach().cpu().numpy()
                                       for k, v in self.actor.state_dict().items()})
        metadata = {"schema_version": 1, "algorithm": "self_critical_REINFORCE",
                    "features": list(FEATURE_COLUMNS), "config": asdict(self.config),
                    "center": self.center.tolist(), "scale": self.scale.tolist(),
                    "seed": self.seed, "metadata": self.metadata,
                    "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}
        (path / "policy.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path):
        path = Path(path)
        meta = json.loads((path / "policy.json").read_text())
        if (meta["schema_version"] != 1 or meta["features"] != list(FEATURE_COLUMNS)
                or meta["algorithm"] != "self_critical_REINFORCE"
                or hashlib.sha256((path / "weights.npz").read_bytes()).hexdigest()
                != meta["weights_sha256"]):
            raise ValueError("Policy schema, feature contract, or weight hash differs")
        policy = cls(RLConfig(**meta["config"]), meta["center"], meta["scale"], meta["seed"])
        with np.load(path / "weights.npz", allow_pickle=False) as archive:
            state = policy.actor.state_dict()
            if set(archive.files) != set(state):
                raise ValueError("Numerical policy weight roster differs")
            for key, reference in state.items():
                value = archive[key]
                if value.shape != tuple(reference.shape) or not np.isfinite(value).all():
                    raise ValueError("Invalid numerical policy weights")
                state[key] = torch.from_numpy(value.copy())
            policy.actor.load_state_dict(state, strict=True)
        policy.metadata = meta["metadata"]
        return policy


def self_financing_rebalance(previous, target, buy_cost, sell_cost):
    """Return post-fee NAV / pre-trade NAV and bought/sold notional fractions.

    Solve c + cost(c*target - previous) = 1. Target stock weights therefore
    remain exact post-fee weights, with neither borrowing nor hidden fee cash.
    """
    if any(not math.isfinite(rate) or not 0 <= rate < 1 for rate in (buy_cost, sell_cost)):
        raise ValueError("Trading cost rates must be finite and in [0,1)")
    symbols = sorted(set(previous) | set(target))
    old = np.asarray([previous.get(s, 0.0) for s in symbols], dtype=float)
    new = np.asarray([target.get(s, 0.0) for s in symbols], dtype=float)
    if (not np.isfinite(old).all() or not np.isfinite(new).all()
            or (old < 0).any() or (new < 0).any()
            or old.sum() > 1 + 1e-10 or new.sum() > 1 + 1e-10):
        raise ValueError("Rebalance requires finite fully funded long-only weights")
    if np.array_equal(old, new):
        return 1.0, 0.0, 0.0
    if buy_cost == sell_cost == 0:
        return 1.0, float(np.maximum(new - old, 0).sum()), float(np.maximum(old - new, 0).sum())
    low, high = 0.0, 1.0
    for _ in range(52):
        fraction = (low + high) / 2
        delta = fraction * new - old
        cost = buy_cost * np.maximum(delta, 0).sum() + sell_cost * np.maximum(-delta, 0).sum()
        if fraction + cost > 1:
            high = fraction
        else:
            low = fraction
    fraction = (low + high) / 2
    delta = fraction * new - old
    return float(fraction), float(np.maximum(delta, 0).sum()), float(np.maximum(-delta, 0).sum())


@dataclass
class EpisodeResult:
    ledger: pd.DataFrame
    weights: pd.DataFrame
    summary: dict
    log_probabilities: list
    entropies: list


def simulate_episode(policy, episode, *, stochastic=False, generator=None):
    """Replay an approximate delayed-close episode without changing policy weights."""
    previous_target, previous_returns = {}, {}
    equity, peak = 1.0, 1.0
    rows, positions, logps, entropies = [], [], [], []
    config = policy.config
    for signal_date, frame in episode.panel.groupby(level="datetime", sort=True):
        stocks = frame.droplevel("datetime")
        # These holdings are known at the decision close. Their NEXT return is not.
        with torch.set_grad_enabled(stochastic and torch.is_grad_enabled()):
            target, logp, entropy = policy._action(
                stocks, previous_target, stochastic=stochastic, generator=generator,
            )
        # Only after choosing the action may the simulator reveal execution-time drift.
        drift_total = 1 + sum(previous_target[s] * previous_returns[s] for s in previous_target)
        drifted = {s: w * (1 + previous_returns[s]) / drift_total
                   for s, w in previous_target.items()}
        fraction, bought, sold = self_financing_rebalance(
            drifted, target, config.buy_cost, config.sell_cost,
        )
        returns = stocks.raw_return
        missing_count = int(returns.isna().sum())
        if missing_count and config.missing_return == "error":
            raise ValueError("Missing raw returns: no future-return candidate exclusion is allowed")
        realized = returns.fillna(0).to_dict()
        gross_return = sum(weight * realized[symbol] for symbol, weight in target.items())
        net_return = fraction * (1 + gross_return) - 1
        if not math.isfinite(net_return) or net_return <= -1:
            raise ValueError("Nonfinite or bankrupt simulated portfolio")
        equity *= 1 + net_return
        peak = max(peak, equity)
        rows.append({"signal_date": signal_date, "entry_date": stocks.entry_date.iloc[0],
                     "exit_date": stocks.exit_date.iloc[0], "gross_return": gross_return,
                     "net_return": net_return, "cost_fraction": 1 - fraction,
                     "buy_turnover": bought, "sell_turnover": sold,
                     "gross_exposure": sum(target.values()), "positions": len(target),
                     "equity": equity, "drawdown": equity / peak - 1,
                     "benchmark_return": float(stocks.benchmark_return.iloc[0]),
                     "missing_reward_candidates": missing_count,
                     "held_missing_reward": sum(s in target for s in returns.index[returns.isna()])})
        positions.extend({"datetime": signal_date, "instrument": s, "weight": w}
                         for s, w in target.items())
        logps.append(logp)
        entropies.append(entropy)
        previous_target, previous_returns = target, realized
    ledger = pd.DataFrame(rows)
    benchmark = float((1 + ledger.benchmark_return).prod() - 1)
    net = float(equity - 1)
    deviation = float(ledger.net_return.std(ddof=1)) if len(ledger) > 1 else 0.0
    summary = {"episode": episode.name, "days": len(ledger), "net_cumulative_return": net,
               "benchmark_cumulative_return": benchmark, "net_excess_return": net - benchmark,
               "sharpe_zero_cash": float(ledger.net_return.mean() / deviation * np.sqrt(252))
               if deviation > 0 else None,
               "max_drawdown": float(ledger.drawdown.min()),
               "mean_turnover": float((ledger.buy_turnover + ledger.sell_turnover).mean()),
               "mean_exposure": float(ledger.gross_exposure.mean()),
               "missing_reward_candidates": int(ledger.missing_reward_candidates.sum()),
               "held_missing_reward": int(ledger.held_missing_reward.sum()),
               "simulation": "fractional shares; costed next-close; no minimum fees, price limits, "
                             "suspensions, lot constraints, market impact or terminal liquidation"}
    return EpisodeResult(ledger, pd.DataFrame(positions, columns=["datetime", "instrument", "weight"]),
                         summary, logps, entropies)


def _returns_to_go(rewards, gamma):
    result = np.empty(len(rewards), dtype=np.float32)
    cumulative = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        cumulative = float(rewards[i]) + gamma * cumulative
        result[i] = cumulative
    return result


@dataclass
class RLFit:
    policy: RLPortfolioPolicy
    history: list[dict]
    selected_epoch: int
    selection_metric: float


def fit_rl_portfolio(train_episodes, validation_episodes, config=None, *, seed=42):
    """Train only on training episodes; select by validation mean net excess return.

    Self-critical REINFORCE subtracts an action-independent deterministic rollout
    from sampled discounted log-return rewards. The initial policy is eligible
    for selection, so an unsuccessful RL run cannot silently force a promotion.
    """
    config = config or RLConfig()
    if not train_episodes or not validation_episodes:
        raise ValueError("Require separate nonempty training and validation episode lists")
    episodes = [*train_episodes, *validation_episodes]
    if len({e.name for e in episodes}) != len(episodes):
        raise ValueError("Episode names must be unique")
    if max(e.last_exit for e in train_episodes) >= min(e.first_signal for e in validation_episodes):
        raise ValueError("Training rewards must be fully realized before validation begins")
    for group in (train_episodes, validation_episodes):
        ordered = sorted(group, key=lambda e: e.first_signal)
        if any(a.last_exit >= b.first_signal for a, b in zip(ordered, ordered[1:])):
            raise ValueError("Episode reward windows overlap; reset only across separated windows")
    values = np.concatenate([e.panel.loc[:, FEATURE_COLUMNS].to_numpy(float) for e in train_episodes])
    if (np.isfinite(values).sum(axis=0) == 0).any():
        raise ValueError("Every feature needs a finite training observation")
    center, scale = np.nanmean(values, axis=0), np.nanstd(values, axis=0)
    scale = np.maximum(scale, 1e-6)
    policy = RLPortfolioPolicy(config, center, scale, seed)
    optimizer = torch.optim.Adam(policy.actor.parameters(), lr=config.learning_rate)
    generator = torch.Generator().manual_seed(seed)
    history, best_state, best_metric, best_epoch = [], None, -math.inf, 0
    for epoch in range(config.epochs + 1):
        losses, train_returns = [], []
        if epoch:
            policy.actor.train()
            optimizer.zero_grad()
            for episode in train_episodes:
                sampled = simulate_episode(policy, episode, stochastic=True, generator=generator)
                with torch.no_grad():
                    baseline = simulate_episode(policy, episode)
                returns = _returns_to_go(np.log1p(sampled.ledger.net_return.to_numpy()) * 100,
                                         config.gamma)
                reference = _returns_to_go(np.log1p(baseline.ledger.net_return.to_numpy()) * 100,
                                           config.gamma)
                advantages = torch.from_numpy(returns - reference)
                logps = torch.stack(sampled.log_probabilities)
                entropy = torch.stack(sampled.entropies)
                losses.append(-(logps * advantages).mean()
                              - config.entropy_coefficient * entropy.mean())
                train_returns.append(sampled.summary["net_cumulative_return"])
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite policy-gradient objective")
            loss.backward()
            nn.utils.clip_grad_norm_(policy.actor.parameters(), 1.0)
            optimizer.step()
        policy.actor.eval()
        with torch.no_grad():
            validation = [simulate_episode(policy, episode).summary for episode in validation_episodes]
        metric = float(np.mean([row["net_excess_return"] for row in validation]))
        record = {"epoch": epoch, "mean_validation_net_excess_return": metric,
                  "validation": validation,
                  "mean_sampled_train_return": float(np.mean(train_returns)) if train_returns else None}
        history.append(record)
        if metric > best_metric:
            best_state = copy.deepcopy(policy.actor.state_dict())
            best_metric, best_epoch = metric, epoch
    policy.actor.load_state_dict(best_state)
    policy.metadata = {"selected_epoch": best_epoch, "selection_metric": best_metric,
                       "selection": "mean validation compounded net excess return; ties earlier epoch",
                       "train_episodes": [{"name": e.name, **e.provenance} for e in train_episodes],
                       "validation_episodes": [{"name": e.name, **e.provenance}
                                               for e in validation_episodes],
                       "normalizer_fit": "training episodes only", "history": history,
                       "initial_policy_selected": best_epoch == 0}
    return RLFit(policy, history, best_epoch, best_metric)


# Import lazily enough that callers can use the numerical policy independently
# of a provider. Qlib supplies actual order generation, fills, lots and costs.
from qlib.contrib.strategy.signal_strategy import WeightStrategyBase  # noqa: E402


class QlibRLWeightStrategy(WeightStrategyBase):
    """Native Qlib adapter. Scores retain signal-day dates: do not pre-shift them."""

    def __init__(self, *, policy, feature_panel, signal, **kwargs):
        if "risk_degree" in kwargs and kwargs["risk_degree"] != policy.config.max_gross:
            raise ValueError("Qlib risk_degree must match the policy's maximum gross exposure")
        kwargs["risk_degree"] = policy.config.max_gross
        self.policy = policy
        self.feature_panel = feature_panel.loc[:, FEATURE_COLUMNS].copy().sort_index()
        super().__init__(signal=signal, **kwargs)

    def generate_target_weight_position(self, score, current, trade_start_time, trade_end_time):
        step = self.trade_calendar.get_trade_step()
        start, end = self.trade_calendar.get_step_time(step, shift=1)
        dates = self.feature_panel.index.get_level_values("datetime")
        frame = self.feature_panel.loc[(dates >= start) & (dates <= end)]
        if frame.empty or len(frame.index.get_level_values("datetime").unique()) != 1:
            raise ValueError("Missing or ambiguous feature date for native Qlib prediction step")
        frame = frame.droplevel("datetime")
        scores = score.iloc[:, 0] if isinstance(score, pd.DataFrame) else score
        if set(frame.index) != set(scores.index):
            raise ValueError("Policy feature and native signal instrument rosters differ")
        if not np.allclose(frame.score.to_numpy(), scores.reindex(frame.index).to_numpy(),
                           rtol=0, atol=1e-12, equal_nan=False):
            raise ValueError("Policy feature scores differ from the native Qlib signal")
        absolute = self.policy.target_weights(frame, current.get_stock_weight_dict(only_stock=False))
        # Qlib multiplies target weights by risk_degree. Divide once so 95% does
        # not become 90.25%; learned cash exposures remain below the same cap.
        return {symbol: weight / self.policy.config.max_gross for symbol, weight in absolute.items()}
