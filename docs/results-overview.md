# MIRA — verified research results

**Multiscale Investment Research Architecture**

This report separates model selection, descriptive historical results and uncertainty. Every numerical table is generated from saved evidence. All studies use the verified 26 November 2026 chenditc Qlib snapshot and historical CSI300 membership; their training budgets, test dates and batching contracts differ.

## Study boundaries

| Study | Search / confirmation | Per-fit confirmation budget | Historical test signals | Validation selection |
| --- | --- | --- | --- | --- |
| [Stage 2: 48-trial search](../reports/hyperparameter_search/stage2_20261130/MODEL_CARD.md) | 48 trials; 40 confirmation fits | 12 epochs · 5 seeds | 2026-09-21–2026-11-23 | Regime Linear MoE (selected) |
| [Initial 24-trial search](../reports/hyperparameter_search/cpu_20261129/MODEL_CARD.md) | 24 trials; 18 confirmation fits | 6 epochs · 3 seeds | 2026-09-21–2026-11-23 | Multiscale Residual Mixer (selected) |
| [Part 4 matched ablations](../docs/part4-full-results.md) | 9 variants; 90 fits | 12 epochs · 5 seeds | 2026-09-09–2026-11-11 | Mixer · matched AdamW |

The HPO studies use 21 September–23 November signals; Part 4 uses 9 September–11 November to observe the 10-day target. Their scores must not be combined into a single architecture leaderboard. Even the two HPO studies, which share test dates, use different searches, confirmation epochs and ensemble sizes. A cross-study difference is descriptive, not a matched ablation.

All test intervals were previously inspected in related research. These are exploratory forecasting results; they do not establish prospective generalization or cost-adjusted portfolio profitability.

## Stage 2: 48-trial search

48 trials; 9-epoch screening; 12-epoch confirmation, 2 folds × 5 seeds. 40 confirmation fits. Trial outcomes: 13 complete, 35 pruned.

Test: **2026-09-21–2026-11-23**, 40 sessions; 11,972 observed labels from 11,977 forecasts (5 unavailable labels). Test forecasts average the 5 final-fold seeds. One-day targets use the original two-session boundary purge and sample batching. The Transformer shares confirmation epochs, folds and seeds. Candidate batch sizes and optimization settings can differ, so this is not an optimizer-step-matched ablation.

### Validation confirmation

| Candidate | Architecture | Parameters | Rank IC, mean ± SD ↑ | Mean RMSE ↓ | Fits |
| --- | --- | ---: | ---: | ---: | ---: |
| `trial-0029` | Regime Linear MoE | 10,850 | 0.085759 ± 0.030587 | 0.024689 | 10 |
| `trial-0041` | Regime Linear MoE | 10,850 | 0.078476 ± 0.030067 | 0.024550 | 10 |
| `trial-0040` | Regime Linear MoE | 10,850 | 0.078101 ± 0.030024 | 0.024538 | 10 |
| `incumbent` | Transformer | 30,561 | 0.058010 ± 0.012804 | 0.025161 | 10 |

Validation selects the candidate and checkpoint. Only the selected candidate and the Transformer control receive historical test evaluation; an absent finalist test metric is not zero. SD describes the population variation across individual fold/seed fits, not a confidence interval. The shared dates and overlapping training periods mean these fits are not independent market samples.

### Historical test

| Forecast | Test IC ↑ | Test Rank IC ↑ | Daily Rank IC / SD ↑ | RMSE ↓ | MAE ↓ | RMSE gain vs zero ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regime Linear MoE (selected) | 0.045572 | 0.056088 | 0.289481 | 0.027062 | 0.018565 | +0.359% |
| Transformer (control) | -0.031760 | -0.022207 | -0.108035 | 0.027390 | 0.018772 | -0.847% |
| Zero-return forecast | — | — | — | 0.027160 | 0.018664 | — |

The daily Rank IC / SD column is the stored, unannualized daily information ratio. It is neither a portfolio Sharpe ratio nor a confidence bound.

Selected minus Transformer paired daily Rank IC: **+0.078295**, exploratory 95% interval **[+0.014962, +0.135201]** (40 dates, 5-session circular blocks, 2,000 draws, seed 913). This interval does not account for prior historical reuse or repeated searches.

### Selected configuration

| Selected recipe | Value |
| --- | --- |
| Candidate / architecture | `trial-0029` / `regime_linear_moe` |
| Width / configured depth / lookback | 64 / 3 / 32 |
| Active architecture | 3 linear experts; configured depth counts hidden gate layers |
| Optimizer / loss | `adamw` / `huber` |
| AdamW or RAdam learning rate | 0.0013136548 |
| Optimizer betas / Huber delta (standardized target) | (0.95, 0.95) / 0.75753048 |
| Batch size / dropout / weight decay | 256 / 0 / 1.1091253e-05 |
| Schedule / gradient clipping | `cosine` / 0.5 |

[Result](../reports/hyperparameter_search/stage2_20261130/result.json) · [Protocol](../reports/hyperparameter_search/stage2_20261130/protocol.json) · [Selection lock](../reports/hyperparameter_search/stage2_20261130/selection_lock.json) · [Validation fits](../reports/hyperparameter_search/stage2_20261130/confirmation.csv) · [Manifest](../reports/hyperparameter_search/stage2_20261130/manifest.json) · [Numerical audit](../reports/hyperparameter_search/stage2_20261130/audit.json) · [Full recipe](../reports/hyperparameter_search/stage2_20261130/best_config.json)

## Initial 24-trial search

24 trials; 6-epoch screening; 6-epoch confirmation, 2 folds × 3 seeds. 18 confirmation fits. Trial outcomes: 9 complete, 15 pruned.

Test: **2026-09-21–2026-11-23**, 40 sessions; 11,972 observed labels from 11,977 forecasts (5 unavailable labels). Test forecasts average the 3 final-fold seeds. One-day targets use the original two-session boundary purge and sample batching. The Transformer shares confirmation epochs, folds and seeds. Candidate batch sizes and optimization settings can differ, so this is not an optimizer-step-matched ablation.

### Validation confirmation

| Candidate | Architecture | Parameters | Rank IC, mean ± SD ↑ | Mean RMSE ↓ | Fits |
| --- | --- | ---: | ---: | ---: | ---: |
| `trial-0023` | Multiscale Residual Mixer | 10,137 | 0.095866 ± 0.017537 | 0.024570 | 6 |
| `trial-0008` | Regime Linear MoE | 2,210 | 0.089262 ± 0.027377 | 0.024677 | 6 |
| `incumbent` | Transformer | 30,561 | 0.049811 ± 0.014524 | 0.024832 | 6 |

Validation selects the candidate and checkpoint. Only the selected candidate and the Transformer control receive historical test evaluation; an absent finalist test metric is not zero. SD describes the population variation across individual fold/seed fits, not a confidence interval. The shared dates and overlapping training periods mean these fits are not independent market samples.

### Historical test

| Forecast | Test IC ↑ | Test Rank IC ↑ | Daily Rank IC / SD ↑ | RMSE ↓ | MAE ↓ | RMSE gain vs zero ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Multiscale Residual Mixer (selected) | 0.030474 | 0.045013 | 0.229043 | 0.027116 | 0.018611 | +0.161% |
| Transformer (control) | -0.036388 | -0.026038 | -0.121301 | 0.027438 | 0.018809 | -1.024% |
| Zero-return forecast | — | — | — | 0.027160 | 0.018664 | — |

The daily Rank IC / SD column is the stored, unannualized daily information ratio. It is neither a portfolio Sharpe ratio nor a confidence bound.

Selected minus Transformer paired daily Rank IC: **+0.071051**, exploratory 95% interval **[+0.007534, +0.129768]** (40 dates, 5-session circular blocks, 2,000 draws, seed 913). This interval does not account for prior historical reuse or repeated searches.

### Selected configuration

| Selected recipe | Value |
| --- | --- |
| Candidate / architecture | `trial-0023` / `multiscale_residual_mixer` |
| Width / configured depth / lookback | 32 / 1 / 32 |
| Active architecture | Configured depth counts unique Mixer blocks |
| Optimizer / loss | `muon` / `huber` |
| AdamW or RAdam learning rate | 0.0005898989 |
| Muon learning rate | 0.0010372402 |
| Optimizer betas / Huber delta (standardized target) | (0.9, 0.98) / 0.25201303 |
| Batch size / dropout / weight decay | 256 / 0 / 0 |
| Schedule / gradient clipping | `constant` / 2.0 |

[Result](../reports/hyperparameter_search/cpu_20261129/result.json) · [Protocol](../reports/hyperparameter_search/cpu_20261129/protocol.json) · [Selection lock](../reports/hyperparameter_search/cpu_20261129/selection_lock.json) · [Validation fits](../reports/hyperparameter_search/cpu_20261129/confirmation.csv) · [Manifest](../reports/hyperparameter_search/cpu_20261129/manifest.json) · [Numerical audit](../reports/hyperparameter_search/cpu_20261129/audit.json) · [Full recipe](../reports/hyperparameter_search/cpu_20261129/best_config.json)

## Descriptive progress between the two HPO studies

On the same 11,977 forecast endpoints and 11,972 observed labels, Stage 2's selected MoE has **+0.011075 higher test Rank IC** and **0.199% lower RMSE** than the initial search's selected Mixer. The post-hoc paired 95% Rank IC interval **[-0.003017, +0.022951] includes zero**. Confirmation changed from six epochs/three seeds to twelve epochs/five seeds; the difference does not isolate an architecture or optimizer gain.

The separate comparison uses 5-session circular date blocks, 2,000 draws and seed 913. It was calculated after both studies completed, is unadjusted for prior searches or historical reuse, and does not change either study's validation selection. This is evidence of an observed forecast difference with unresolved uncertainty, not proof of superiority.

[Same-endpoint comparison audit](../reports/hyperparameter_search/stage2_comparison_audit.json)

## Part 4: matched architecture and training ablations

**90 completed fits:** 9 fixed variants × 2 folds × 5 seeds, each trained for 12 epochs / 1,440 optimizer updates. Common inputs: 157 features, width 32, 32-session lookback, 120 training and 20 validation sessions per fold. Each optimization batch is one date's stock cross-section. Equal epochs and update counts do not imply equal FLOPs or runtime.

| Fold | Training signals | Validation signals | Boundary purge (sessions) |
| --- | --- | --- | ---: |
| fold-0 | 2025-11-25–2026-05-27 | 2026-06-12–2026-07-10 | 11 |
| fold-1 | 2026-01-09–2026-07-10 | 2026-07-28–2026-08-24 | 11 |

The common historical test is **2026-09-09–2026-11-11**: 40 sessions, 11,953 observed one-day labels and 20 missing labels. The 10-day target needs an 11-session purge and shortens the final signal date to 11 November; its final labels are observed by 26 November. Validation averages ten individual fold/seed fits. Test averages the 5 final-fold seed forecasts in raw-return units.

### Primary scorecard: one-day prediction

| Variant | Parameters | Validation Rank IC, mean ± SD ↑ | Test Rank IC ↑ | Test RMSE ↓ | RMSE gain vs zero ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Mixer · matched AdamW†** | 10,137 | 0.071121 ± 0.043812 | 0.020172 | 0.025776 | -0.319% |
| Looped Mixer · 3 passes | 10,137 | 0.071105 ± 0.043915 | 0.020181 | 0.025775 | -0.316% |
| Mixer · Muon + AdamW | 10,137 | 0.071089 ± 0.043816 | 0.020194 | 0.025776 | -0.319% |
| Mixer · ranking 0.1 | 10,137 | 0.070966 ± 0.040972 | 0.026211 | 0.025759 | -0.253% |
| Mixer–MoE hybrid | 12,808 | 0.070453 ± 0.044817 | 0.016024 | 0.025796 | -0.398% |
| Mixer · 1/5/10-day heads | 11,461 | 0.070019 ± 0.044146 | 0.018447 | 0.025789 | -0.371% |
| Mixer · ranking 0.3 | 10,137 | 0.070017 ± 0.036288 | 0.034526 | 0.025735 | -0.159% |
| Combined · loop/MoE/rank/heads | 16,780 | 0.064590 ± 0.047273 | 0.032282 | 0.025743 | -0.192% |
| Transformer | 30,561 | 0.058718 ± 0.046582 | 0.029669 | 0.025623 | +0.277% |

† The validation-selected model. Rows retain validation order. SD is the population standard deviation across ten fold/seed results, not a confidence interval; seeds on the same dates are not independent market samples. RMSE gain is `100 × (1 − model RMSE / zero-return RMSE)`; a negative value is worse than zero. The shared one-day zero-return RMSE is **0.025694**.

![Part 4 validation variation, test ranking and error against zero](assets/results/part4-scorecard.svg)

**Selection and descriptive leaders differ.** Validation selected **Mixer · matched AdamW**. The highest observed test Rank IC is **Mixer · ranking 0.3** (0.034526); the lowest RMSE is **Transformer** (0.025623, 0.277% better than zero). The historical test leaders do not replace the locked validation selection.

### Complete error and correlation metrics

| Variant | Mean validation RMSE ↓ | Test IC ↑ | Test Rank IC ↑ | Test RMSE ↓ | Test MAE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixer · matched AdamW | 0.030183 | 0.013707 | 0.020172 | 0.025776 | 0.017554 |
| Looped Mixer · 3 passes | 0.030183 | 0.013850 | 0.020181 | 0.025775 | 0.017553 |
| Mixer · Muon + AdamW | 0.030183 | 0.013716 | 0.020194 | 0.025776 | 0.017554 |
| Mixer · ranking 0.1 | 0.030199 | 0.019185 | 0.026211 | 0.025759 | 0.017538 |
| Mixer–MoE hybrid | 0.030163 | 0.010735 | 0.016024 | 0.025796 | 0.017567 |
| Mixer · 1/5/10-day heads | 0.030166 | 0.012065 | 0.018447 | 0.025789 | 0.017560 |
| Mixer · ranking 0.3 | 0.030292 | 0.028525 | 0.034526 | 0.025735 | 0.017518 |
| Combined · loop/MoE/rank/heads | 0.030172 | 0.019498 | 0.032282 | 0.025743 | 0.017518 |
| Transformer | 0.030173 | 0.022006 | 0.029669 | 0.025623 | 0.017446 |

IC is the mean daily cross-sectional Pearson correlation; Rank IC is the mean daily cross-sectional Spearman correlation. RMSE and MAE pool observed instrument/date pairs in raw fractional-return units. A constant zero-return forecast has undefined correlation, so its IC is not reported as zero.

### Validation stability

| Variant | Fold 0 mean Rank IC | Fold 1 mean Rank IC | Paired fit wins vs Muon | Mean paired Δ Rank IC |
| --- | ---: | ---: | ---: | ---: |
| Mixer · matched AdamW | 0.028805 | 0.113436 | 6/10 | +0.000031 |
| Looped Mixer · 3 passes | 0.028697 | 0.113513 | 4/10 | +0.000016 |
| Mixer · Muon + AdamW | 0.028775 | 0.113404 | reference | — |
| Mixer · ranking 0.1 | 0.031348 | 0.110584 | 5/10 | -0.000123 |
| Mixer–MoE hybrid | 0.027272 | 0.113634 | 4/10 | -0.000637 |
| Mixer · 1/5/10-day heads | 0.027428 | 0.112611 | 4/10 | -0.001070 |
| Mixer · ranking 0.3 | 0.035819 | 0.104214 | 5/10 | -0.001073 |
| Combined · loop/MoE/rank/heads | 0.020045 | 0.109136 | 2/10 | -0.006499 |
| Transformer | 0.014523 | 0.102913 | 2/10 | -0.012372 |

The selected AdamW Mixer's validation advantage over Muon is **+0.00003117**, far smaller than the variation between the two periods. Pair counts are descriptive; overlapping training windows and shared market dates prevent treating them as ten independent confirmations. More chronological validation periods are needed to resolve such a small advantage.

### Paired one-day ablations and uncertainty

| Predeclared comparison (left − right) | Mean test Δ Rank IC | Exploratory 95% interval | Includes zero? |
| --- | ---: | ---: | --- |
| Mixer · Muon + AdamW − Mixer · matched AdamW | +0.000022 | [-0.000010, +0.000049] | Yes |
| Mixer–MoE hybrid − Mixer · Muon + AdamW | -0.004170 | [-0.011935, +0.002080] | Yes |
| Looped Mixer · 3 passes − Mixer · Muon + AdamW | -0.000013 | [-0.000283, +0.000252] | Yes |
| Mixer · ranking 0.1 − Mixer · Muon + AdamW | +0.006017 | [-0.004718, +0.018132] | Yes |
| Mixer · ranking 0.3 − Mixer · Muon + AdamW | +0.014333 | [-0.010494, +0.043205] | Yes |
| Mixer · 1/5/10-day heads − Mixer · Muon + AdamW | -0.001746 | [-0.005816, +0.001703] | Yes |
| Combined · loop/MoE/rank/heads − Mixer · Muon + AdamW | +0.012088 | [-0.000127, +0.024208] | Yes |

**All 7/7 intervals include zero.** The registered circular block bootstrap uses the same 40 test sessions, 11-session blocks, 2,000 resamples and seed 913. Intervals are unadjusted for multiple comparisons and historical data reuse. The optimizer row subtracts matched AdamW from Muon; other rows subtract the Muon baseline from the variant.

![Paired Part 4 differences and exploratory bootstrap intervals](assets/results/part4-ablation-intervals.svg)

The evidence does not establish an independent Muon benefit, a looping benefit, or a hybrid-routing benefit. Ranking weight 0.3 is a candidate for another validation-led experiment; choosing it now from its historical test score would reuse the test for selection.

### Joint 1-, 5- and 10-day heads

| Variant | Horizon | Test IC ↑ | Test Rank IC ↑ | RMSE ↓ | MAE ↓ | RMSE gain vs zero ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Mixer · 1/5/10-day heads | 1d | 0.012065 | 0.018447 | 0.025789 | 0.017560 | -0.371% |
| Mixer · 1/5/10-day heads | 5d | 0.102100 | 0.124802 | 0.057515 | 0.041095 | +1.439% |
| Mixer · 1/5/10-day heads | 10d | 0.139965 | 0.179161 | 0.079583 | 0.057491 | +4.122% |
| Combined · loop/MoE/rank/heads | 1d | 0.019498 | 0.032282 | 0.025743 | 0.017518 | -0.192% |
| Combined · loop/MoE/rank/heads | 5d | 0.069207 | 0.100536 | 0.058125 | 0.041449 | +0.394% |
| Combined · loop/MoE/rank/heads | 10d | 0.126690 | 0.179173 | 0.081072 | 0.058573 | +2.328% |

| Horizon | Zero-return RMSE | Observed labels | Missing labels | Test sessions |
| --- | ---: | ---: | ---: | ---: |
| 1d | 0.025694 | 11,953 | 20 | 40 |
| 5d | 0.058355 | 11,948 | 25 | 40 |
| 10d | 0.083004 | 11,951 | 22 | 40 |

For horizon `h`, the label is `close[t+h+1] / close[t+1] − 1`, with next-session entry. Five- and ten-day targets overlap across successive dates. Larger Rank IC at longer horizons is not evidence of a larger one-day edge. There are no matched single-head 5- or 10-day controls here, so these results cannot isolate the benefit of joint learning. The three heads use equal loss weight over observed labels per date.

### Model size and recorded training resources

| Variant | Parameters per seed | Fewer parameters vs Transformer | Mean fit seconds | Best epoch = 12 (of 10 fits) |
| --- | ---: | ---: | ---: | ---: |
| Mixer · matched AdamW | 10,137 | 66.83% | 217.4 | 0 |
| Looped Mixer · 3 passes | 10,137 | 66.83% | 221.4 | 0 |
| Mixer · Muon + AdamW | 10,137 | 66.83% | 141.6 | 0 |
| Mixer · ranking 0.1 | 10,137 | 66.83% | 217.2 | 0 |
| Mixer–MoE hybrid | 12,808 | 58.09% | 214.9 | 0 |
| Mixer · 1/5/10-day heads | 11,461 | 62.50% | 168.9 | 0 |
| Mixer · ranking 0.3 | 10,137 | 66.83% | 171.5 | 0 |
| Combined · loop/MoE/rank/heads | 16,780 | 45.09% | 312.5 | 0 |
| Transformer | 30,561 | 0.00% | 124.2 | 1 |

The audit covers 90 fits, 9 distinct original protocols and 57 frozen training source files. Total recorded fit time is 298.28 minutes, summed across concurrent workers. A fit includes data extraction, training and epoch validation. It excludes workflow setup, downloads and shared feature extraction. AWS and Azure runner processors/contention were not controlled; these timings are execution receipts, not a controlled architecture-speed benchmark. Parameter counts refer to one seed model; the reported ensemble evaluates five such models.

[Result](../reports/part4/full_20261130/result.json) · [Protocol](../reports/part4/full_20261130/protocol.json) · [Selection lock](../reports/part4/full_20261130/selection_lock.json) · [Validation fits](../reports/part4/full_20261130/validation_fits.csv) · [Manifest](../reports/part4/full_20261130/manifest.json) · [Independent training audit](../reports/part4/training_receipt_audit.json) · [Full original study report](part4-full-results.md)

## Reproduce the report

```bash
python scripts/render_results_overview.py
```

The script verifies SHA-256 and file sizes against each frozen study manifest, checks the selection lock and recomputes validation mean/SD/RMSE from fit records before rendering. It does not modify evidence or rerun training. [Machine-readable report data](assets/results/overview-data.json) contains exact reported results and source-file hashes. Figure error bars are explicitly labeled as fold/seed SD or paired bootstrap intervals; the two quantities are different.

Full model/data verification remains available through the original [Part 4 verifier](part4-full-results.md#interpretation-and-evidence) and [HPO evidence workflow](hyperparameter-search.md). The next research decision should be based on new chronological validation evidence, with the configuration locked before a fresh final evaluation. The [Stage 3 architecture search proposal](architecture-search-stage3.md) specifies the next comparisons; proposed runs are not completed results.
