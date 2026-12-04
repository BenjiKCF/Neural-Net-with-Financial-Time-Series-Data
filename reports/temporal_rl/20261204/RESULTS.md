# MIRA temporal generalization, official Qlib controls and RL selection

**Completed and verified: 40 forecaster fits, five official LightGBM controls, and ten portfolio-policy fits.** The two frozen B1 recipes were tested across four earlier windows. A separate stock-selection policy was trained on their prequential out-of-sample predictions and evaluated through Qlib's official exchange and executor.

All results use the same frozen **26 November 2026 chenditc provider**. These are retrospective historical experiments: the Mixer/MoE recipes were selected in 2026. There is no automatic strategy replacement and no test-based seed selection.

![Forecasting and portfolio comparison](comparison.png)

## Forecasting across four time windows

Each window has 120 training sessions, 20 validation sessions, two-session label purges and 60 test signal sessions. Each MIRA recipe runs 12 epochs for five seeds; validation alone selects each checkpoint before test access. The official LightGBM control uses its unchanged upstream predictive settings and the same date splits, with full Alpha158 (158 factors). MIRA retains its frozen 157-factor input contract.

**Prediction IC/Rank IC** below are measured after averaging all five MIRA seed forecasts. **Seed mean Rank IC** averages the five individually measured metrics and is a different statistic. The official control is one fit, not a five-seed ensemble. Its normalized-label scores do not support direct raw-return RMSE comparison with MIRA.

| Test year | Forecaster | Factors | Parameters | Prediction IC | Prediction Rank IC | Seed mean Rank IC ± SD |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2019 | MIRA Mixer | 157 | 10137 | 0.037130 | 0.055968 | 0.049077 ± 0.008020 |
| 2019 | MIRA Moe | 157 | 2210 | 0.030928 | 0.040593 | 0.039516 ± 0.006511 |
| 2019 | Official LightGBM | 158 | — | 0.015368 | 0.026161 | — |
| 2021 | MIRA Mixer | 157 | 10137 | -0.006808 | -0.006755 | -0.004760 ± 0.003366 |
| 2021 | MIRA Moe | 157 | 2210 | -0.010782 | -0.010997 | -0.010551 ± 0.017878 |
| 2021 | Official LightGBM | 158 | — | 0.006667 | 0.003730 | — |
| 2023 | MIRA Mixer | 157 | 10137 | 0.012810 | 0.025635 | 0.023467 ± 0.003929 |
| 2023 | MIRA Moe | 157 | 2210 | 0.006403 | 0.026301 | 0.024033 ± 0.004946 |
| 2023 | Official LightGBM | 158 | — | -0.009594 | 0.005837 | — |
| 2025 | MIRA Mixer | 157 | 10137 | 0.030439 | 0.025504 | 0.024104 ± 0.011242 |
| 2025 | MIRA Moe | 157 | 2210 | 0.031402 | 0.022689 | 0.022034 ± 0.015592 |
| 2025 | Official LightGBM | 158 | — | 0.026989 | 0.032836 | — |

All three forecasters use identical stock/date rosters and missing-label masks within each window; the publisher verifies their raw-return labels agree within 1e-8 return units, accommodating exporter precision. The complete [forecast table](forecast_comparison.csv), per-seed raw predictions and checkpoints are retained under [temporal evidence](temporal). Paired date-block intervals for Mixer minus MoE are retained in [the machine-readable comparison](comparison.json); they remain exploratory.

## 2025 portfolio comparison on identical execution dates

All rows use **2025-01-03 through 2025-04-08 (61 native portfolio days)**. Trading starts at the first next-close execution and continues through the last forecast's return maturity. Official TopkDropout uses 50 stocks and five replacements. For each MIRA model, TopkDropout, the untrained rank allocator and the RL procedure consume the same unchanged ensemble predictions.

RL values are the **mean ± sample SD across all five policy seeds**. They describe five separate portfolio runs, not a portfolio that combines their holdings. All five policies face one shared 2025 market path: seed SD measures optimization variability, not five independent market tests or a confidence interval. An epoch-zero rank allocator remains eligible for validation selection; a selected epoch-zero policy is not credited as a learned improvement.

| Forecaster / stock-selection strategy | Net return | Net excess return | Max drawdown | IR (252) |
| --- | ---: | ---: | ---: | ---: |
| Official LightGBM / TopkDropout | -1.386% | 3.055% | -6.813% | 1.299 |
| MIRA Mixer / TopkDropout | -0.111% | 4.329% | -7.156% | 2.053 |
| MIRA Mixer / Untrained rank allocator | -4.044% | 0.397% | -7.717% | 0.124 |
| MIRA Mixer / RL procedure | -4.320 ± 0.416% | 0.120 ± 0.416% | -7.818 ± 0.217% | -0.015 ± 0.209 |
| MIRA Moe / TopkDropout | -3.116% | 1.325% | -9.546% | 0.620 |
| MIRA Moe / Untrained rank allocator | -5.185% | -0.745% | -9.280% | -0.436 |
| MIRA Moe / RL procedure | -5.305 ± 0.124% | -0.865 ± 0.124% | -9.309 ± 0.078% | -0.495 ± 0.064 |

Net excess return is compounded portfolio return minus compounded CSI300 return; the printed percentage difference is measured in percentage points. Drawdown uses compounded net NAV, including the initial account value.

| Forecaster / stock-selection strategy | Mean daily turnover | Sum of daily cost ratios | Mean stock exposure | Mean holdings |
| --- | ---: | ---: | ---: | ---: |
| Official LightGBM / TopkDropout | 20.275% | 1.188% | 99.283% | 50.098 |
| MIRA Mixer / TopkDropout | 17.514% | 1.019% | 99.231% | 50.705 |
| MIRA Mixer / Untrained rank allocator | 86.895% | 5.263% | 91.907% | 48.377 |
| MIRA Mixer / RL procedure | 86.996 ± 0.409% | 5.269 ± 0.025% | 91.918 ± 0.017% | 48.380 ± 0.007 |
| MIRA Moe / TopkDropout | 17.551% | 1.022% | 99.206% | 50.689 |
| MIRA Moe / Untrained rank allocator | 79.355% | 4.797% | 92.491% | 48.656 |
| MIRA Moe / RL procedure | 79.233 ± 0.223% | 4.789 ± 0.013% | 92.520 ± 0.044% | 48.669 ± 0.021 |

Cost ratios sum daily fees divided by that day's account basis; they are not total cash fees divided by starting capital. The policy's 95% gross exposure and 2% stock limits constrain target weights. Actual holdings can drift between trades or when Qlib cannot execute an order.

- **Mixer:** 0/5 seeds selected the untrained epoch-zero prior; 0/5 exceeded TopkDropout's net test return. Mean RL minus TopkDropout was -4.209 percentage points; mean RL minus the untrained allocator was -0.276 points.
- **Moe:** 1/5 seeds selected the untrained epoch-zero prior; 0/5 exceeded TopkDropout's net test return. Mean RL minus TopkDropout was -2.190 percentage points; mean RL minus the untrained allocator was -0.120 points.

These are descriptive comparisons from a short historical test, not a promotion rule or proof that RL generalizes. The untrained allocator comparison separates policy learning from changing the stock-selection/rebalancing rule itself. [Portfolio metrics](portfolio_2025.csv) · [Individual policy results](policy_seeds.csv)

## Policy training and checkpoint evidence

The small self-critical REINFORCE policy trains for **30 epochs** on two separate 60-session episodes (2019 and 2021; 120 decisions per epoch), resetting portfolio state between years. The 60-session 2023 episode selects each policy checkpoint. All five checkpoints lock before loading the 60-signal 2025 test episode. State normalization uses training episodes only. Stock forecasts are genuinely out of sample with respect to both forecaster fitting and checkpoint selection.

| Forecaster | Policy seed | Selected epoch | Approx. validation excess | Native test net | Approx. test net | Native minus approximate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixer | 7 | 28 | -0.938% | -4.506% | -4.448% | -0.058 pp |
| Mixer | 42 | 9 | -1.561% | -3.744% | -4.043% | +0.299 pp |
| Mixer | 101 | 2 | -1.454% | -4.146% | -4.194% | +0.048 pp |
| Mixer | 913 | 8 | -1.315% | -4.864% | -5.017% | +0.153 pp |
| Mixer | 2026 | 30 | -1.319% | -4.340% | -4.500% | +0.160 pp |
| Moe | 7 | 16 | -2.530% | -5.256% | -5.487% | +0.231 pp |
| Moe | 42 | 14 | -1.957% | -5.429% | -5.779% | +0.350 pp |
| Moe | 101 | 9 | -2.271% | -5.447% | -5.845% | +0.398 pp |
| Moe | 913 | 0 | -2.615% | -5.185% | -5.414% | +0.228 pp |
| Moe | 2026 | 6 | -2.257% | -5.208% | -5.438% | +0.231 pp |

The training/validation simulator is approximate: fractional shares and percentage fees do not reproduce the native exchange's lot rounding, minimum commissions, price limits and fills. Delayed-close rewards use raw prices rather than normalized forecast labels. Missing marks are carried forward for valuation and counted in [episode diagnostics](episode_quality.csv); future availability is not used to filter the stock roster. These simulator differences are why native test and approximate test returns are both retained.

Reported held-out portfolio outcomes come from the official Qlib exchange and SimulatorExecutor: RMB 100 million initial account, close execution, 100-share lots, 0.05% buy commission, 0.15% sell commission, RMB 5 minimum commission and 9.5% price-limit threshold. Market impact and additional slippage are not modeled.

## Direct canonical official Qlib run

This separate long-period run executes the pinned upstream LightGBM–Alpha158–TopkDropout workflow with its original 2008–2014 training, 2015–2016 validation and 2017–2020 test recipe. Only provider/storage and resource settings change. The installed model, handler, strategy and executor sources match official Qlib 0.9.7. It uses our frozen provider, so it does not claim identical data to Qlib's published benchmark and is not globally ranked against the short-window rows.

| Actual portfolio dates | Days | IC | Rank IC | Net compounded return | CSI300 compounded return | Official excess IR (238) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2017-01-03–2020-07-31 | 871 | 0.048427 | 0.050287 | 117.839% | 41.841% | 1.387 |

The canonical upstream split has no two-session purge; its label-boundary overlaps are disclosed in the saved protocol and preserved to keep the requested direct recipe. The original backtest starts with a cash-only day and does not execute its final prediction after the requested end date. The matched comparison above separately uses purged splits and the complete execution horizon.

All **13 native Qlib figures** are retained as PNG, Plotly JSON and a standalone [interactive report](official/canonical_figures/report.html). Native Qlib plots sum daily returns and its risk statistics annualize with 238 sessions. The cumulative-return tables here compound daily returns; the aligned comparison uses 252 sessions for IR. Do not mix those conventions.

## Verification and retained evidence

Publication checks every source protocol and required completion record, all declared artifact hashes, checkpoint identities and full seed/epoch rosters. It recomputes forecast metrics and five-seed averages, verifies validation-only checkpoint selection, and recalculates native net returns, drawdown and account reconciliation from the saved reports. The publisher does not rerun all neural inference or policy decisions.

Original evidence is copied byte for byte: complete numerical checkpoints, predictions and labels, policy histories, episode panels and raw market inputs, native reports/holdings and official Qlib artifacts. Runtime caches, MLflow working directories, locks and interrupted attempts are excluded. The source manifests remain unchanged. A separate [publication manifest](manifest.json) covers the copied evidence and generated report files.

- [Temporal protocol](temporal/protocol.json) and [40-fit aggregate](temporal/result.json)
- [Allocation protocol](rl/protocol.json), [Mixer results](rl/mixer/result.json) and [MoE results](rl/moe/result.json)
- [Aligned official controls](official/matched_aligned/result.json)
- [Canonical independent audit](official/canonical_independent_audit.json) and [matched-control independent audit](official/matched_independent_audit.json)
- [Machine-readable comparison](comparison.json), [copy audit](publication_audit.json) and [publisher source](publication_source/publish_temporal_rl_results.py)
