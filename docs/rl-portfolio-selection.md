# RL stock selection with native Qlib evaluation

This is a new MIRA research strategy that learns which stocks to own and how
much capital to leave in cash. It uses a small policy-gradient actor after a
forecasting model. The direct official Qlib **LightGBM + Alpha158 +
TopkDropoutStrategy** workflow remains a separate baseline.

The implementation is in [`rl_portfolio.py`](../src/financial_ts/rl_portfolio.py).
An implemented policy, a completed synthetic software test, a trained market
policy, and a native held-out portfolio result are different evidence stages.
The code does not establish an improvement in investment performance.

## What the policy learns

A shared stock-scoring network sees six inputs available at each signal close:
the forecaster's score, its cross-sectional rank, five-session momentum,
20-session momentum, 20-session volatility, and log volume. It also sees the
current weight of that stock. Feature means and scales are fitted on
policy-training episodes only. In this registered market pipeline, missing
historical feature values are replaced with zero before reaching the actor;
their counts remain in the episode audit. The generic policy supports missing
indicators, but those indicators are zero for these already imputed panels.
Neither the replacement values nor the audit counts use future observations.

The stock network learns a correction to a simple score-rank prior. During
training it samples stocks without replacement from the entire supplied
candidate roster. A second head chooses one of three gross exposures: 0%,
47.5%, or 95%. The selected stocks receive equal weights, subject to a maximum
of 50 stocks and 2% of portfolio NAV per stock. Any unallocated capital stays
in cash. For a small candidate universe, the concentration cap can reduce
gross exposure below the chosen exposure level.

At inference, the actor chooses its highest-scoring stocks and exposure
deterministically. It therefore replaces the original score-based TopkDropout
stock-selection rule. It does not merely select a different `n_drop` setting.
The initial, untrained actor follows score rank and favors the 95% exposure
action; the ledger identifies an initial-policy selection explicitly.

The bounded first recipe is:

| Setting | Value |
| --- | --- |
| Algorithm | Self-critical REINFORCE |
| Actor width | 16 units per shared stock/exposure head |
| Training epochs | 30 |
| Optimizer | Adam, learning rate 0.001 |
| Discount | 0.99 |
| Entropy coefficient | 0.001 |
| Approximate buy/sell costs | 0.0005 / 0.0015 of traded notional |
| Stock / gross / position limits | 50 / 95% / 2% |
| Checkpoint selection | Mean compounded net excess return on validation episodes |
| Tie rule | Earlier checkpoint, including the untrained initial policy |

The algorithm uses policy-gradient learning rather than supervised imitation of
TopkDropout. It subtracts a deterministic rollout baseline from each sampled
discounted log-return trajectory to reduce gradient variance. The underlying
method references are [Williams (1992), REINFORCE](https://doi.org/10.1007/BF00992696)
and [Rennie et al. (2017), self-critical sequence training](https://arxiv.org/abs/1612.00563).
This portfolio application is a local adaptation, not a reproduction of either
paper's experiments or an official Qlib allocation algorithm.

## Chronology and reward

A signal dated session **t** is known after its close, executes at the close of
**t+1**, and earns the raw simple return from **t+1** to **t+2**. The panel
contains explicit observed-session entry and exit dates; calendar-day shifts
are not used.

The policy observes the previous execution target before revealing the next
price movement. The simulator then applies that movement to existing holdings
when calculating the rebalance at the execution close. This order prevents
future price drift from leaking into the holdings seen by the actor. Native
Qlib inference sees actual current portfolio weights, including the effects of
its fills and constraints.

The simulator solves a self-financing rebalance. If `c` is post-fee NAV divided
by pre-trade NAV, `a` is the target stock-weight vector, and `w` is the existing
stock-weight vector at execution, then:

\[
c + b\sum_i(ca_i-w_i)_+ + s\sum_i(w_i-ca_i)_+ = 1.
\]

Here `b` and `s` are buy and sell cost rates. The daily simulated reward is the
log of `c * (1 + a · raw_return)`. This preserves target weights after fees and
does not borrow money to pay trading costs. Cash earns zero in this first
recipe. The final holdings are marked to market without forced liquidation.

**Qlib's normalized learning labels are not trading returns.** The episode's
`raw_return` must come from price observations. The official Alpha158
`CSZScoreNorm` learning-label transformation must never become a portfolio
reward. Likewise, the candidate universe cannot be selected by whether a future
return happens to be available.

By default a missing raw reward fails the approximate simulation. An explicit
`missing_return="zero_mark"` setting permits an approximate zero mark, retaining
the number of missing candidates and actually held missing observations in
every ledger and result. It is not an executable fill assumption. If causal
last-observed-price valuation is used instead, its quote derivation and stale
flags must be retained so price catch-up after gaps is accounted for.

## Forecast and policy separation

Policy training requires predictions that were out of sample for the
forecaster. Predictions from the forecaster's fitting period or from the
validation period used to choose its checkpoint do not qualify. Each episode
requires a provenance receipt asserting prequential scores, naming its source,
and recording the latest label available to forecaster fitting or checkpoint
selection. That date must precede the episode's first signal.

The temporal comparison supplies four separate historical windows. The initial
policy study uses 2019 and 2021 as independent training episodes, 2023 for
policy checkpoint selection, and 2025 for held-out evaluation. Positions reset
at each episode boundary; the agent cannot carry an artificial position across
a two-year gap. Every training reward must be realized before policy validation
begins. The 2025 episode is not accepted by the fit API and is replayed only
after the policy is selected and saved.

These are retrospective historical periods: the Mixer and MoE recipes were
chosen later in the research programme. This experiment studies temporal
robustness and conditional policy behavior; it does not retroactively create a
prospective trading record.

## Interface

`PortfolioEpisode` accepts a DataFrame indexed by `datetime, instrument` with
the following columns:

| Columns | Meaning |
| --- | --- |
| `score`, `score_rank` | Causal out-of-sample forecast and same-day cross-sectional rank |
| `momentum_5`, `momentum_20`, `volatility_20`, `log_volume` | Features using observations through signal close only |
| `raw_return` | Unnormalized `close[t+2] / close[t+1] - 1` or an explicitly documented valuation return |
| `entry_date`, `exit_date` | Observed sessions t+1 and t+2 |
| `benchmark_return` | Optional same-interval benchmark return; zero means the cash benchmark |

```python
from financial_ts.rl_portfolio import (
    PortfolioEpisode, RLConfig, fit_rl_portfolio, simulate_episode,
)

episode = PortfolioEpisode(
    "mixer_2019",
    panel,
    {
        "score_source": "prequential_oos",
        "latest_forecaster_label_date": "2018-12-27",
        "source": "path/to/retained/forecast/provenance.json",
    },
)
# Construct the remaining episodes from their own verified forecast receipts.
fit = fit_rl_portfolio([episode, episode_2021], [episode_2023], RLConfig(), seed=42)
fit.policy.save("runs/rl/mixer/checkpoint")
historical_test = simulate_episode(fit.policy, episode_2025)
```

The checkpoint contains strict JSON metadata and numerical NPZ weights; loading
does not execute pickle content. The loader verifies the weight hash, feature
contract, parameter roster, dimensions, and finite values. The selected epoch,
all validation scores, normalizer, training recipe, and episode provenance are
retained.

## Native Qlib portfolio replay

`QlibRLWeightStrategy` subclasses the official `WeightStrategyBase`. It receives
the original unshifted signal and the six causal feature columns. Qlib supplies
its normal one-session signal delay, order generation, exchange, account,
round lots, minimum fees, trading restrictions, and reporting. The adapter
checks that its feature-date roster and scores match the signal used by Qlib.

Target weights produced by MIRA are absolute portfolio weights. Since Qlib's
order generator also multiplies them by `risk_degree`, the adapter divides
once by the same 0.95 risk degree before handing them over. A full-exposure
action therefore targets 95%, rather than accidentally applying 95% twice.
Actual realized weights can differ because orders may not fill or prices may
move; those differences belong in the native account result.

Use the same predictions, trading dates, starting account, benchmark, costs,
and exchange configuration for RL and TopkDropout. Report both model families,
including unfavorable and cash outcomes. An RL result is not a change in the
forecaster's IC, and better forecast IC does not guarantee better net return.

The simulator used during policy training omits minimum fees, suspensions,
price-limit behavior, lot sizes, liquidity, and impact. It also rebalances to
exact target weights at the next close; Qlib's default order generator sizes
orders using the preceding close, so realized weights may differ even when
orders fill. Its validation score
selects a candidate; **native Qlib held-out replay determines the comparison**.
The two ledgers should retain their own assumptions and must not be relabeled
as equivalent execution results.

Official implementation references, pinned to Qlib commit
`54355232463878d2eebb91fe0ee5fa7fa1f5976c`:

- [LightGBM Alpha158 workflow](https://github.com/microsoft/qlib/blob/54355232463878d2eebb91fe0ee5fa7fa1f5976c/examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml)
- [TopkDropoutStrategy and WeightStrategyBase](https://github.com/microsoft/qlib/blob/54355232463878d2eebb91fe0ee5fa7fa1f5976c/qlib/contrib/strategy/signal_strategy.py)
- [Qlib order generators](https://github.com/microsoft/qlib/blob/54355232463878d2eebb91fe0ee5fa7fa1f5976c/qlib/contrib/strategy/order_generator.py)

The official Qlib RL examples address order execution. This new stock-selection
policy is maintained and attributed separately.

## Verification

Focused tests exercise delayed observations, changes to unknown future returns,
self-financing fees, cash and concentration limits, missing-reward handling,
chronological score provenance, train-only normalization, an actual synthetic
learning problem, numerical checkpoint replay/tampering, episode resets, and
the native adapter's single signal lag and gross-exposure conversion. Synthetic
learning success is implementation evidence only.

## Run the registered comparison

Complete the [40-fit temporal study](temporal-generalization.md) first. The
comparison verifies each forecast cell and reuses already authenticated policy
fits when resuming an interrupted run:

```bash
python scripts/run_rl_comparison.py \
  --provider .data/cn \
  --forecasts runs/temporal_generalization_20261204 \
  --output runs/rl_portfolio_20261204

python scripts/run_temporal_generalization.py \
  --output runs/temporal_generalization_20261204 --aggregate

python scripts/publish_temporal_rl_results.py \
  --temporal runs/temporal_generalization_20261204 \
  --rl runs/rl_portfolio_20261204 --official runs/official_qlib \
  --output reports/temporal_rl/20261204

python scripts/publish_temporal_rl_results.py \
  --verify-only --output reports/temporal_rl/20261204

python scripts/verify_rl_policy_evidence.py \
  --root reports/temporal_rl/20261204/rl \
  --output runs/rl-policy-audit.json
```

The publisher also requires the canonical official run, all four matched
official controls and their aligned portfolio replays, and all 13 canonical
Qlib figures. It rejects partial studies. A published destination is immutable;
use `--verify-only` to inspect it, or a new directory for a different study.

See the [complete results](../reports/temporal_rl/20261204/RESULTS.md) for every
policy seed, native-versus-approximate returns, turnover, costs, exposure and
the untrained-policy comparison. Five policy seeds measure optimization
variability on one shared historical market path; they are not five
independent market tests.

The separate [policy replay audit](../reports/temporal_rl/independent_policy_audit_20261204.json)
reconstructs all ten selected policies' validation and approximate test
decisions using an independently derived self-financing solver, checks their
training-only normalizers, and reconciles all 14 native portfolio ledgers.
CSV inputs restore the recorded float32 market columns; the replay receipt
states its numerical tolerances. This audit does not retrain the forecasters
or regenerate native orders. CI reruns it against the retained evidence.
