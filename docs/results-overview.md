# MIRA — verified research results

**Multiscale Investment Research Architecture**

One table brings together the same one-day forecasting metrics from the completed HPO and full Part 4 experiments, including all confirmation candidates and matched ablations. Every numerical table is generated from saved evidence. All studies use the verified 26 November 2026 chenditc Qlib snapshot and historical CSI300 membership; their training budgets, test dates and batching contracts differ.

## Latest temporal generalization and RL selection

**Latest temporal and RL comparison:** Completed and verified **40 forecaster fits, five official LightGBM controls and ten portfolio-policy fits**. Across the four 60-session test windows in 2019/2021/2023/2025, mean test Rank IC was **0.025088 for Mixer**, **0.019647 for compact MoE**, and **0.017141 for matched official LightGBM**. MIRA averages five seed forecasts before scoring; each official control is one fit. These are retrospective tests of the frozen B1 recipes, with 157 MIRA factors versus official Alpha158's 158; they do not replace the registered B1 selection.

**Same-period portfolios (2025-01-03–2025-04-08; 61 trading days):** Mixer with TopkDropout returned -0.111% after costs; its RL procedure averaged -4.320%. MoE with TopkDropout returned -3.116%; its RL procedure averaged -5.305%. Official LightGBM/TopkDropout returned -1.386%, versus CSI300 -4.440%. RL averages all five policy runs on the same market path. Validation retained the untrained epoch-zero allocator for 0/5 Mixer seeds and 1/5 MoE seeds; those cases are not learned improvements. No automatic strategy replacement follows.

**Direct canonical Qlib baseline, separate dates:** The original 2017-01-03–2020-07-31 LightGBM/Alpha158/TopkDropout run achieved Rank IC 0.050287, +117.839% compounded net return and +41.841% for CSI300 over 871 days. It uses the pinned official recipe on our frozen provider and belongs to a different training/test period from the comparison above. [Full per-window and portfolio tables](../reports/temporal_rl/20261204/RESULTS.md) · [Comparison chart](../reports/temporal_rl/20261204/comparison.png) · [Native Qlib charts](../reports/temporal_rl/20261204/official/canonical_figures/report.html) · [Protocol and provenance](../docs/official-qlib-baseline.md).

## Experiment key and budgets

| Experiment key / study | Search / confirmation | Per-fit confirmation budget | Historical test signals | Validation selection |
| --- | --- | --- | --- | --- |
| **H3** · [2026 technique search](../reports/hyperparameter_search/research2026_20261201/MODEL_CARD.md) | 24 trials; 50 confirmation fits | 12 epochs · 5 seeds | 2026-09-21–2026-11-23 | Multiscale Residual Mixer (H1 recipe; selected) |
| **H2** · [Stage 2: 48-trial search](../reports/hyperparameter_search/stage2_20261130/MODEL_CARD.md) | 48 trials; 40 confirmation fits | 12 epochs · 5 seeds | 2026-09-21–2026-11-23 | Regime Linear MoE (selected) |
| **H1** · [Initial 24-trial search](../reports/hyperparameter_search/cpu_20261129/MODEL_CARD.md) | 24 trials; 18 confirmation fits | 6 epochs · 3 seeds | 2026-09-21–2026-11-23 | Multiscale Residual Mixer (selected) |
| **P4** · [Part 4 matched ablations](../docs/part4-full-results.md) | 9 variants; 90 fits | 12 epochs · 5 seeds | 2026-09-09–2026-11-11 | Mixer · matched AdamW |

The experiment column preserves the data and training contract behind each row. Part 4 uses an earlier test interval to observe the 10-day target. HPO studies can share test dates while differing in searches, confirmation epochs and ensemble sizes. The combined table supports inspection across experiments; causal architecture or optimizer comparisons require matched rows within an experiment.

All test intervals were previously inspected in related research. These are exploratory forecasting results; they do not establish prospective generalization or cost-adjusted portfolio profitability.

## Unified one-day results

| Experiment | Model / source | Parameters | Validation Rank IC, mean ± SD ↑ | Validation RMSE ↓ | Test IC ↑ | Test Rank IC ↑ | Test RMSE ↓ | Test MAE ↓ | RMSE gain vs zero ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [H3](../reports/hyperparameter_search/research2026_20261201/result.json) | **Multiscale Residual Mixer (H1 recipe; selected)†** [MIRA design](../docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,137 | 0.096642 ± 0.015674 | 0.024555 | 0.019233 | 0.033131 | 0.027153 | 0.018620 | +0.024% |
| [H3](../reports/hyperparameter_search/research2026_20261201/result.json) | Regime Linear MoE (H2 recipe) [MIRA design](../docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,850 | 0.085759 ± 0.030587 | 0.024689 | 0.045572 | 0.056088 | 0.027062 | 0.018565 | +0.359% |
| [H3](../reports/hyperparameter_search/research2026_20261201/result.json) | Progressive Patch Mixer (trial-0015) [Zhang et al., 2026](https://arxiv.org/abs/2602.16220v3) | 7,961 | 0.084741 ± 0.013057 | 0.024693 | — | — | — | — | — |
| [H3](../reports/hyperparameter_search/research2026_20261201/result.json) | Progressive Patch Mixer (trial-0016) [Zhang et al., 2026](https://arxiv.org/abs/2602.16220v3) | 11,903 | 0.079361 ± 0.028384 | 0.024476 | — | — | — | — | — |
| [H3](../reports/hyperparameter_search/research2026_20261201/result.json) | Transformer (control) [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762) | 30,561 | 0.058010 ± 0.012804 | 0.025161 | -0.031760 | -0.022207 | 0.027390 | 0.018772 | -0.847% |
| [H3](../reports/hyperparameter_search/research2026_20261201/result.json) | Zero return | 0 | — | — | — | — | 0.027160 | 0.018664 | Reference |
| [H2](../reports/hyperparameter_search/stage2_20261130/result.json) | **Regime Linear MoE (selected)†** [MIRA design](../docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,850 | 0.085759 ± 0.030587 | 0.024689 | 0.045572 | 0.056088 | 0.027062 | 0.018565 | +0.359% |
| [H2](../reports/hyperparameter_search/stage2_20261130/result.json) | Regime Linear MoE (trial-0041) [MIRA design](../docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,850 | 0.078476 ± 0.030067 | 0.024550 | — | — | — | — | — |
| [H2](../reports/hyperparameter_search/stage2_20261130/result.json) | Regime Linear MoE (trial-0040) [MIRA design](../docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,850 | 0.078101 ± 0.030024 | 0.024538 | — | — | — | — | — |
| [H2](../reports/hyperparameter_search/stage2_20261130/result.json) | Transformer (control) [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762) | 30,561 | 0.058010 ± 0.012804 | 0.025161 | -0.031760 | -0.022207 | 0.027390 | 0.018772 | -0.847% |
| [H2](../reports/hyperparameter_search/stage2_20261130/result.json) | Zero return | 0 | — | — | — | — | 0.027160 | 0.018664 | Reference |
| [H1](../reports/hyperparameter_search/cpu_20261129/result.json) | **Multiscale Residual Mixer (selected)†** [MIRA design](../docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,137 | 0.095866 ± 0.017537 | 0.024570 | 0.030474 | 0.045013 | 0.027116 | 0.018611 | +0.161% |
| [H1](../reports/hyperparameter_search/cpu_20261129/result.json) | Regime Linear MoE (trial-0008) [MIRA design](../docs/model-provenance.md#mira-mixer-and-moe-designs) | 2,210 | 0.089262 ± 0.027377 | 0.024677 | — | — | — | — | — |
| [H1](../reports/hyperparameter_search/cpu_20261129/result.json) | Transformer (control) [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762) | 30,561 | 0.049811 ± 0.014524 | 0.024832 | -0.036388 | -0.026038 | 0.027438 | 0.018809 | -1.024% |
| [H1](../reports/hyperparameter_search/cpu_20261129/result.json) | Zero return | 0 | — | — | — | — | 0.027160 | 0.018664 | Reference |
| [P4](../reports/part4/full_20261130/result.json) | **Mixer · matched AdamW†** [MIRA design](../docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,137 | 0.071121 ± 0.043812 | 0.030183 | 0.013707 | 0.020172 | 0.025776 | 0.017554 | -0.319% |
| [P4](../reports/part4/full_20261130/result.json) | Looped Mixer · 3 passes [MIRA design](../docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,137 | 0.071105 ± 0.043915 | 0.030183 | 0.013850 | 0.020181 | 0.025775 | 0.017553 | -0.316% |
| [P4](../reports/part4/full_20261130/result.json) | Mixer · Muon + AdamW [MIRA design](../docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,137 | 0.071089 ± 0.043816 | 0.030183 | 0.013716 | 0.020194 | 0.025776 | 0.017554 | -0.319% |
| [P4](../reports/part4/full_20261130/result.json) | Mixer · ranking 0.1 [MIRA design](../docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,137 | 0.070966 ± 0.040972 | 0.030199 | 0.019185 | 0.026211 | 0.025759 | 0.017538 | -0.253% |
| [P4](../reports/part4/full_20261130/result.json) | Mixer–MoE hybrid [MIRA design](../docs/model-provenance.md#mira-mixer-and-moe-designs) | 12,808 | 0.070453 ± 0.044817 | 0.030163 | 0.010735 | 0.016024 | 0.025796 | 0.017567 | -0.398% |
| [P4](../reports/part4/full_20261130/result.json) | Mixer · 1/5/10-day heads [MIRA design](../docs/model-provenance.md#mira-mixer-and-moe-designs) | 11,461 | 0.070019 ± 0.044146 | 0.030166 | 0.012065 | 0.018447 | 0.025789 | 0.017560 | -0.371% |
| [P4](../reports/part4/full_20261130/result.json) | Mixer · ranking 0.3 [MIRA design](../docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,137 | 0.070017 ± 0.036288 | 0.030292 | 0.028525 | 0.034526 | 0.025735 | 0.017518 | -0.159% |
| [P4](../reports/part4/full_20261130/result.json) | Combined · loop/MoE/rank/heads [MIRA design](../docs/model-provenance.md#mira-mixer-and-moe-designs) | 16,780 | 0.064590 ± 0.047273 | 0.030172 | 0.019498 | 0.032282 | 0.025743 | 0.017518 | -0.192% |
| [P4](../reports/part4/full_20261130/result.json) | Transformer [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762) | 30,561 | 0.058718 ± 0.046582 | 0.030173 | 0.022006 | 0.029669 | 0.025623 | 0.017446 | +0.277% |
| [P4](../reports/part4/full_20261130/evaluation/mixer_adamw_matched_predictions.csv.gz) | Zero return | 0 | — | — | — | — | 0.025694 | 0.017582 | Reference |

† Validation-selected within its experiment. Rows are grouped by experiment and retain validation order so the common metrics remain tied to their training and data protocols. **— means undefined or not evaluated, never zero.** HPO finalists without test evaluation retain their validation metrics. SD is the population variation across fold/seed fits, not a confidence interval. Parameters are counted per seed model; test predictions average the final-fold seeds listed in the experiment key. IC and Rank IC are mean daily cross-sectional Pearson and Spearman correlations. RMSE/MAE are in fractional-return units. RMSE gain is `100 × (1 − model RMSE / that experiment's zero-return RMSE)`; positive means lower error. Citations identify paper-derived mechanisms; [model provenance](../docs/model-provenance.md) distinguishes local MIRA designs, adaptations and official pretrained models.

## H3: 2026 technique search

24 trials; 6-epoch screening; 12-epoch confirmation, 2 folds × 5 seeds. 50 confirmation fits. Trial outcomes: 11 complete, 13 pruned.

**No 2026 hybrid upgrade was confirmed in H3.** Validation selected **Multiscale Residual Mixer (H1 recipe; selected)**, with mean Rank IC **0.096642 ± 0.015674**. The two confirmed new candidates were Progressive Patch Mixers: `trial-0015` at **0.084741**; `trial-0016` at **0.079361**. Both ranked below the retrained original Mixer and Stage 2 MoE references. No spectral-family candidate advanced to confirmation in this bounded search. The new finalists have validation evidence only; their historical test cells remain —.

**Validation selection and the historical test leader differ.** The selected Mixer's test Rank IC is **0.033131**; **Regime Linear MoE (H2 recipe)** has the highest observed test Rank IC (**0.056088**) among the evaluated H3 forecasts. The locked selection remains the Mixer. The MoE's stronger historical forecasts describe this reused interval and do not trigger reselection. H3's MoE and Transformer repeat the H2 recipes on the same market dates; their reproduced metrics do not add an independent evaluation period.

Test: **2026-09-21–2026-11-23**, 40 sessions; 11,972 observed labels from 11,977 forecasts (5 unavailable labels). Test forecasts average the 5 final-fold seeds. One-day targets use the original two-session boundary purge and sample batching. The Transformer shares confirmation epochs, folds and seeds. Candidate batch sizes and optimization settings can differ, so this is not an optimizer-step-matched ablation.

All candidate validation results and available historical test metrics appear in the [unified one-day table](#unified-one-day-results). Validation selects the candidate and checkpoint. Test-evaluated learned candidates: `reference_initial_mixer`, `incumbent`, `reference_stage2_moe`. The shared dates and overlapping training periods mean fold/seed fits are not independent market samples.

Selected minus Transformer paired daily Rank IC: **+0.055338**, exploratory 95% interval **[+0.006225, +0.101864]** (40 dates, 5-session circular blocks, 2,000 draws, seed 913). This interval does not account for prior historical reuse or repeated searches.

Retrained recipe references use this experiment's confirmation budget. Selected minus Regime Linear MoE (H2 recipe): **-0.022957** test Rank IC, exploratory 95% interval **[-0.037194, -0.004866]**. These paired intervals are unadjusted for repeated searches and historical reuse.

### Selected configuration

| Selected recipe | Value |
| --- | --- |
| Candidate / architecture | `reference_initial_mixer` / `multiscale_residual_mixer` |
| Width / configured depth / lookback | 32 / 1 / 32 |
| Active architecture | Configured depth counts unique Mixer blocks |
| Optimizer / loss | `muon` / `huber` |
| AdamW or RAdam learning rate | 0.0005898989 |
| Muon learning rate | 0.0010372402 |
| Optimizer betas / Huber delta (standardized target) | (0.9, 0.98) / 0.25201303 |
| Batch size / dropout / weight decay | 256 / 0 / 0 |
| Schedule / gradient clipping | `constant` / 2.0 |

[Result](../reports/hyperparameter_search/research2026_20261201/result.json) · [Protocol](../reports/hyperparameter_search/research2026_20261201/protocol.json) · [Selection lock](../reports/hyperparameter_search/research2026_20261201/selection_lock.json) · [Validation fits](../reports/hyperparameter_search/research2026_20261201/confirmation.csv) · [Manifest](../reports/hyperparameter_search/research2026_20261201/manifest.json) · [Numerical audit](../reports/hyperparameter_search/research2026_20261201/audit.json) · [Full recipe](../reports/hyperparameter_search/research2026_20261201/best_config.json)

## H2: Stage 2: 48-trial search

48 trials; 9-epoch screening; 12-epoch confirmation, 2 folds × 5 seeds. 40 confirmation fits. Trial outcomes: 13 complete, 35 pruned.

Test: **2026-09-21–2026-11-23**, 40 sessions; 11,972 observed labels from 11,977 forecasts (5 unavailable labels). Test forecasts average the 5 final-fold seeds. One-day targets use the original two-session boundary purge and sample batching. The Transformer shares confirmation epochs, folds and seeds. Candidate batch sizes and optimization settings can differ, so this is not an optimizer-step-matched ablation.

All candidate validation results and available historical test metrics appear in the [unified one-day table](#unified-one-day-results). Validation selects the candidate and checkpoint. Test-evaluated learned candidates: `trial-0029`, `incumbent`. The shared dates and overlapping training periods mean fold/seed fits are not independent market samples.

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

## H1: Initial 24-trial search

24 trials; 6-epoch screening; 6-epoch confirmation, 2 folds × 3 seeds. 18 confirmation fits. Trial outcomes: 9 complete, 15 pruned.

Test: **2026-09-21–2026-11-23**, 40 sessions; 11,972 observed labels from 11,977 forecasts (5 unavailable labels). Test forecasts average the 3 final-fold seeds. One-day targets use the original two-session boundary purge and sample batching. The Transformer shares confirmation epochs, folds and seeds. Candidate batch sizes and optimization settings can differ, so this is not an optimizer-step-matched ablation.

All candidate validation results and available historical test metrics appear in the [unified one-day table](#unified-one-day-results). Validation selects the candidate and checkpoint. Test-evaluated learned candidates: `trial-0023`, `incumbent`. The shared dates and overlapping training periods mean fold/seed fits are not independent market samples.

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

## B1 — balanced family validation

**B1 balanced family comparison (1d; validation only):** The common-grid winner was MIRA Mixer (ours) at 0.101946 Rank IC, +0.001850 above MIRA Regime Linear MoE (ours). Their mean ordering reversed between folds. The best protected recipe was MIRA Mixer (protected H1 recipe) at 0.096642; the difference (common-grid minus protected) was +0.005303. All 120 fits were verified. Equal new search budgets apply to the five common-grid families; protected recipes retain their earlier search history. These reused validation folds are not fresh market evidence. No B1 test or portfolio result was evaluated. [Design and scope](../docs/balanced-family-validation.md) · [All recipes and retained evidence](../reports/balanced_family/20261203/RESULTS.md).

| Comparison | Model / origin | Selected recipe | Parameters | Validation Rank IC, mean ± SD | Fold 0 Rank IC | Fold 1 Rank IC | Validation RMSE | Fits |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Common grid | MIRA Mixer (ours) | adamw_huber | 10,137 | 0.101946 ± 0.014649 | 0.095418 | 0.108473 | 0.024624 | 10 |
| Common grid | MIRA Regime Linear MoE (ours) | adamw_huber | 2,210 | 0.100095 ± 0.013637 | 0.097468 | 0.102723 | 0.024633 | 10 |
| Protected reference | MIRA Mixer (protected H1 recipe) | reference_initial_mixer | 10,137 | 0.096642 ± 0.015674 | 0.083659 | 0.109626 | 0.024555 | 10 |
| Common grid | Progressive Patch Mixer ([SEMixer-inspired](https://arxiv.org/abs/2602.16220)) | muon_mse | 24,473 | 0.088204 ± 0.014817 | 0.087580 | 0.088827 | 0.024895 | 10 |
| Protected reference | MIRA Regime Linear MoE (protected H2 recipe) | reference_stage2_moe | 10,850 | 0.085759 ± 0.030587 | 0.070096 | 0.101423 | 0.024689 | 10 |
| Protected reference | Spectral Patch MoE (protected H3 #3 recipe) | reference_spectral_patch_trial3 | 10,606 | 0.073814 ± 0.025153 | 0.063758 | 0.083869 | 0.024772 | 10 |
| Common grid | Spectral Patch MoE (M²FMoE + SEMixer-inspired) | muon_mse | 34,366 | 0.072984 ± 0.018654 | 0.071805 | 0.074163 | 0.025650 | 10 |
| Common grid | Spectral Regime MoE ([M²FMoE-inspired](https://arxiv.org/abs/2601.08631)) | muon_huber | 12,508 | 0.068213 ± 0.026514 | 0.043731 | 0.092696 | 0.025055 | 10 |

Each confirmed candidate completed two folds × five seeds × twelve epochs. The common grid screened four recipes per family on both folds at six epochs with seed 42. Parameter counts and computation differ between architectures. Fold/seed SD describes dispersion on shared dates, not a confidence interval. Family selection compares complete recipes; only the selected recipe per family received five-seed confirmation, so these results do not isolate a general optimizer or loss advantage. The protected H3 trial-3 recipe is newly confirmed in B1; its earlier H3 row retains its screen-only identity. Checkpoint hashes and numerical scores were verified; prediction inference was not replayed.

## Descriptive progress between the two HPO studies

On the same 11,977 forecast endpoints and 11,972 observed labels, Stage 2's selected MoE has **+0.011075 higher test Rank IC** and **0.199% lower RMSE** than the initial search's selected Mixer. The post-hoc paired 95% Rank IC interval **[-0.003017, +0.022951] includes zero**. Confirmation changed from six epochs/three seeds to twelve epochs/five seeds; the difference does not isolate an architecture or optimizer gain.

The separate comparison uses 5-session circular date blocks, 2,000 draws and seed 913. It was calculated after both studies completed, is unadjusted for prior searches or historical reuse, and does not change either study's validation selection. This is evidence of an observed forecast difference with unresolved uncertainty, not proof of superiority.

[Same-endpoint comparison audit](../reports/hyperparameter_search/stage2_comparison_audit.json)

## Historical portfolio backtests and native Qlib charts

The H3 validation-selected forecast has **-10.646% net return** over 41 portfolio days and **+3.482 percentage points** relative to CSI300. **It lost money over this historical interval.** The highest observed net return in H3 belongs to **Regime Linear MoE (H2 recipe)** at **-5.575%**. Selection remains the locked validation choice; portfolio returns do not rerank candidates.

| Experiment | Forecast | Portfolio dates | Gross return | Net return | CSI300 return | Net − CSI300 | Net max drawdown | Mean daily turnover |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [H3](../reports/backtests/research2026_20261201/result.json) | **[Multiscale Residual Mixer (H1 recipe; selected)](../reports/backtests/research2026_20261201/reference_initial_mixer/qlib/report.html)†** | 2026-09-22–2026-11-25 | -9.906% | -10.646% | -14.128% | +3.482 pp | -10.646% | 21.268% |
| [H3](../reports/backtests/research2026_20261201/result.json) | [Transformer (control)](../reports/backtests/research2026_20261201/incumbent/qlib/report.html) | 2026-09-22–2026-11-25 | -21.352% | -21.997% | -14.128% | -7.869 pp | -21.997% | 21.195% |
| [H3](../reports/backtests/research2026_20261201/result.json) | [Regime Linear MoE (H2 recipe)](../reports/backtests/research2026_20261201/reference_stage2_moe/qlib/report.html) | 2026-09-22–2026-11-25 | -4.798% | -5.575% | -14.128% | +8.553 pp | -6.118% | 21.161% |
| [H2](../reports/backtests/stage2_20261201/result.json) | **[Regime Linear MoE (selected)](../reports/backtests/stage2_20261201/trial-0029/qlib/report.html)†** | 2026-09-22–2026-11-25 | -4.798% | -5.575% | -14.128% | +8.553 pp | -6.118% | 21.161% |
| [H2](../reports/backtests/stage2_20261201/result.json) | [Transformer (control)](../reports/backtests/stage2_20261201/incumbent/qlib/report.html) | 2026-09-22–2026-11-25 | -21.352% | -21.997% | -14.128% | -7.869 pp | -21.997% | 21.195% |

† Validation-selected. The table compounds daily returns and includes initial capital in drawdown. Turnover counts both buys and sells and includes the initial purchases. Shared execution: Qlib Top50/Drop5, risk setting 0.95 (realized exposure varies), RMB100 million starting account, next-close execution, 5/15 basis-point entry/exit fees, RMB5 minimum fee, 100-share lots, the 9.5% price-limit proxy and blocked suspensions. Final holdings are marked to market. Native account reconciliation passed for each reported portfolio.

**Qlib's native portfolio figures accumulate daily returns additively.** Their risk analysis uses 238 sessions per year in this installation. The table above uses compounded returns, so the chart's endpoint follows a different return convention. Score-quintile returns are forecast-label diagnostics before costs. See the [backtest guide](../docs/hpo-qlib-backtest.md) for definitions and reproduction.

**H3**: [Selected-model interactive Qlib report](../reports/backtests/research2026_20261201/reference_initial_mixer/qlib/report.html) · [All portfolios and figures](../reports/backtests/research2026_20261201/README.md) · [Execution protocol](../reports/backtests/research2026_20261201/protocol.json) · [Manifest](../reports/backtests/research2026_20261201/manifest.json)

**H2**: [Selected-model interactive Qlib report](../reports/backtests/stage2_20261201/trial-0029/qlib/report.html) · [All portfolios and figures](../reports/backtests/stage2_20261201/README.md) · [Execution protocol](../reports/backtests/stage2_20261201/protocol.json) · [Manifest](../reports/backtests/stage2_20261201/manifest.json) · [Native order and fee reconciliation](../reports/backtests/stage2_transactions_20261201/result.json)

![Native Qlib portfolio diagnostics for the H3 validation-selected model](../reports/backtests/research2026_20261201/reference_initial_mixer/qlib/portfolio.png)

![Native Qlib portfolio diagnostics for the H3 historical return leader; the validation selection is unchanged](../reports/backtests/research2026_20261201/reference_stage2_moe/qlib/portfolio.png)

These short, previously inspected simulations do not establish prospective profitability. The execution model has no liquidity or market-impact component; adjusted prices and historical membership are not certified point-in-time snapshots. Source-gap holdings audits and the complete native chart provenance are retained with each portfolio.

## Part 4: matched architecture and training ablations

**90 completed fits:** 9 fixed variants × 2 folds × 5 seeds, each trained for 12 epochs / 1,440 optimizer updates. Common inputs: 157 features, width 32, 32-session lookback, 120 training and 20 validation sessions per fold. Each optimization batch is one date's stock cross-section. Equal epochs and update counts do not imply equal FLOPs or runtime.

| Fold | Training signals | Validation signals | Boundary purge (sessions) |
| --- | --- | --- | ---: |
| fold-0 | 2025-11-25–2026-05-27 | 2026-06-12–2026-07-10 | 11 |
| fold-1 | 2026-01-09–2026-07-10 | 2026-07-28–2026-08-24 | 11 |

The common historical test is **2026-09-09–2026-11-11**: 40 sessions, 11,953 observed one-day labels and 20 missing labels. The 10-day target needs an 11-session purge and moves the final signal date back to 11 November; its final labels are observed by 26 November. Validation averages ten individual fold/seed fits. Test averages the 5 final-fold seed forecasts in raw-return units.

The nine variants and their shared zero-return baseline appear under **P4** in the [unified one-day table](#unified-one-day-results). The figure below displays the same validation variation, historical ranking and error metrics for the matched ablation.

![Part 4 validation variation, test ranking and error against zero](assets/results/part4-scorecard.svg)

**Selection and descriptive leaders differ.** Validation selected **Mixer · matched AdamW**. The highest observed test Rank IC is **Mixer · ranking 0.3** (0.034526); the lowest RMSE is **Transformer** (0.025623, 0.277% better than zero). The historical test leaders do not replace the locked validation selection.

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

## Five-day panel benchmark — independently recovered evidence

**42/42 validation fits and all seven historical test forecast sets recovered and independently checked; the original workflow stage failed before producing its final result JSON/manifest.** This is recovery of saved predictions, not a clean end-to-end workflow pass. MIRA-R won validation (0.093451 Rank IC) but underperformed the fixed MoE on the reused test (−0.019212 vs +0.005488; difference −0.024700, exploratory 95% interval [−0.043139, −0.005031]). Mixer has the highest observed test Rank IC, but selection remains MIRA-R. No learned arm beats zero-return RMSE.

| Model | Params | Validation Rank IC ± SD | Test IC | Test Rank IC | Test RMSE | Test MAE | Δ Rank IC vs MoE (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MIRA-R (validation-selected) | 61,928 | 0.093451 ± 0.080396 | -0.038107 | -0.019212 | 0.060733 | 0.042969 | -0.024700 [-0.043139, -0.005031] |
| Multiscale Residual Mixer | 10,137 | 0.091986 ± 0.103488 | -0.016857 | 0.005627 | 0.059295 | 0.042056 | 0.000139 [-0.001590, 0.001869] |
| Regime Linear MoE | 10,850 | 0.091446 ± 0.102950 | -0.016957 | 0.005488 | 0.059269 | 0.042037 | Reference |
| Static gate | 38,526 | 0.086074 ± 0.109200 | -0.134625 | -0.077748 | 0.062330 | 0.043766 | -0.083236 [-0.148837, -0.009785] |
| Multiscale linear | 629 | 0.077793 ± 0.081582 | -0.029278 | -0.004417 | 0.059554 | 0.042161 | -0.009906 [-0.032915, 0.016642] |
| StockMamba-inspired rank | 61,038 | 0.060161 ± 0.049608 | -0.020989 | -0.015774 | 0.058827 | 0.041645 | -0.021262 [-0.123443, 0.074284] |
| StockMamba-inspired MSE | 61,038 | 0.038923 ± 0.067103 | -0.125929 | -0.088704 | 0.059065 | 0.041712 | -0.094192 [-0.203482, 0.009319] |
| Zero return | 0 | — | Undefined | Undefined | 0.058355 | 0.041380 | — |

Frozen chenditc 2026-11-26, 157 factors, CSI300 decision-date panel moments, next-close entry and five-day return, 120 training and 20 validation sessions, two chronological folds, six epochs, seeds 7/42/2026, 8-session lookback, AdamW LR 0.0013, weight decay 0.00001, gradient clip 1. MIRA-R: width 32, 4 temporal heads, 2 stock heads, state dimension 8, 3 experts, rank loss tail weight 2 and IC weight 0.1. Test: 2026-09-09–2026-11-11, 40 sessions, 11,948 finite labels from 11,973 forecasts. Paired intervals use 2,000 circular five-session block draws, seed 913. SD is sample SD across six validation fits, not independent market uncertainty. No superiority comparison to one-day models or published StockMamba; the local SSD-style architecture is an adaptation, not official code or exact 221-input reproduction.

**Input coverage:** 92,227 observed-close endpoints across 332 historical members; every required native OHLCV and VWAP field is finite on those endpoints. CSI300/CSI500/CSI800 each have 308/308 finite sessions of native OHLC, volume and amount. This passes field coverage, not economic provenance, index units or the exact 63 descriptors. The full Alpha158+63 reproduction remains unqualified.

**Evidence:** [Original run](https://github.com/BenjiKCF/MIRA/actions/runs/46643405097) · [Retained 11.7 MB artifact](https://github.com/BenjiKCF/MIRA/actions/runs/46643405097/artifacts/15488435604) · [Reusable CPU image archive](https://github.com/BenjiKCF/MIRA/actions/runs/46643405097/artifacts/15487805438). The downloaded result ZIP SHA-256 matches GitHub's digest `26fc8f74bb8ec44fa9cc3a07b8f647d9931a3c61a4c2afaedfc774aed703cd17`. Independent audit checked all 189 ZIP members by CRC, all 42 numerical weight archives against fit receipt hashes and finiteness, exact fold/model/seed roster, best epoch, common validation/test endpoint labels, daily metrics (maximum difference 3.82e-9), ranking lock and paired intervals. It did not replay inference or re-extract features. The image build/upload passed; its 1.51 GB ZIP digest is GitHub-reported, not independently re-downloaded. No physical deployment. The original matched-control stage failed, but a subsequent targeted recovery completed both controls and independently verified the restored panel result/manifest without retraining. See [matched one-day controls](matched-controls-verified.md). Longer-history HPO remains log-only because its evidence upload failed.

[Machine-readable independent recovery audit](../reports/panel-five-day/recovered-46643405097.json) · [Model and configuration](stockmamba-panel-benchmark.md).

## Matched one-day Qlib-factor controls — verified targeted recovery

The [targeted recovery run](https://github.com/BenjiKCF/MIRA/actions/runs/46731189252) finished successfully on 1 December 2026 UTC, after the two earlier implementation failures. It recovered the existing five-day panel summary/manifest without retraining and completed only the missing one-day LightGBM and ridge controls against the retained H2 trial-0029 forecasts.

| Model | Test daily IC | Test daily Rank IC | Test RMSE | Test MAE | H2 minus control Rank IC (exploratory 95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| H2 Regime Linear MoE (5-seed ensemble) | 0.045572 | 0.056088 | 0.027062 | 0.018565 | Reference |
| LightGBM (single fit) | -0.035779 | -0.044406 | 0.027297 | 0.018733 | +0.100494 [0.015066, 0.178483] |
| Ridge (single fit) | -0.014212 | -0.005785 | 0.027538 | 0.018917 | +0.061873 [0.014877, 0.107388] |
| Zero return | Undefined | Undefined | 0.027160 | — | — |

The matched historical test spans 2026-09-21–2026-11-23 (40 sessions, 11,977 forecasts and 11,972 observed labels). H2 has the strongest observed Rank IC and lowest RMSE of these forecasts; its RMSE improvement over zero is only about 0.36%. Both paired intervals exclude zero in this exploratory comparison. They are unadjusted for repeated use of this historical period and do not establish prospective generalization or portfolio profitability. The contracts match on provider, final-fold dates, one-day target, 157 factors and evaluation roster, not compute or sequence inputs: the tree/ridge use current-date features, while H2 uses a 32-session history and a five-seed ensemble. This is not an official Alpha158 leaderboard reproduction and is separate from the five-day study.

### Fixed recipes and validation selection

Training signals 2026-02-24–2026-08-17 (35,971 supervised rows); validation 2026-08-20–2026-09-16 (5,987 rows). LightGBM uses GBDT, maximum 300 rounds, LR 0.03, 31 leaves, minimum 30 child samples, seed 42, deterministic column-wise training with two threads and validation L2 early stopping of 30 rounds. The saved 58-round validation history has its minimum at round **28** (L2 0.0004316864); selected checkpoint validation Rank IC is -0.000340 and RMSE 0.020777.

| Ridge alpha | Validation Rank IC | Validation RMSE |
| ---: | ---: | ---: |
| 0.01 | 0.051903 | 0.020929 |
| 0.1 | 0.052062 | 0.020929 |
| 1 | 0.052348 | 0.020929 |
| **10** | **0.052894** | 0.020926 |
| 100 | 0.051888 | 0.020900 |

Ridge selected alpha 10 by validation Rank IC, not RMSE or test performance. H2 was previously selected across two folds and five seeds, so its validation mean 0.085759 is not a like-for-like single-fold comparison. Its 10,850-parameter recipe uses width 64, depth 3, 2 heads, dropout 0, sequence length 32, AdamW LR 0.0013136548, selective decay 0.000011091253, Huber delta 0.75753048, gradient clip 0.5, cosine schedule with 10% warmup, batch 256; see the [complete H2 recipe](../reports/hyperparameter_search/stage2_20261130/best_config.json).

**Independent audit:** downloaded [12.5 MB evidence ZIP](https://github.com/BenjiKCF/MIRA/actions/runs/46731189252/artifacts/15534576436) and matched its SHA-256 `d6103e2852d755a01dd4108144030a878f840237e6419e134a5d46ec05239a36`. All 211 ZIP member CRCs and 209 manifest-listed file SHA-256 values passed (190 panel, 19 matched controls). Reproduced all 42 panel fit receipts, checkpoint hashes/finite arrays, epoch selection, seven test sets and paired intervals. Recomputed both controls' daily IC/Rank IC, RMSE, MAE, five ridge validation rankings, LightGBM validation minimum and H2-minus-control circular five-session block intervals (2,000 draws, seed 913). The ordered H2 roster and normalized float32 label fingerprints match both control files; both control labels/rosters match each other exactly. H2 RMSE and MAE independently reproduced from the existing reference forecasts. This is saved-evidence verification, not inference replay or independent data extraction. [Machine-readable audit](../reports/matched-controls/audit-46731189252.json).

**Remaining evidence gap:** the separate 240-session HPO trained and completed its in-run audit (272 files), but artifact upload failed on permissions. Its [log-only receipt](../reports/hyperparameter_search/longer_history_20261201-log-only.json) is not independently verified and is excluded from numeric comparisons. No HPO replay or duplicate full benchmark was run. Reusable CPU Docker environment built and archived, not physically deployed. [Recovery chronology](research-recovery-status.md) · [Native input-coverage receipt](../reports/panel-five-day/input-qualification.json).

[All 24 H3 screening trials and family outcomes](2026-hybrid-results.md) · [Independent MIRA-R validation-only optimization](mira-r-validation-search.md)

## Reproduce the report

```bash
python scripts/render_results_overview.py
```

The script verifies SHA-256 and file sizes against each frozen study manifest, checks the selection lock and recomputes validation mean/SD/RMSE from fit records before rendering. It does not modify evidence or rerun training. [Machine-readable report data](assets/results/overview-data.json) contains exact reported results and source-file hashes. Figure error bars are explicitly labeled as fold/seed SD or paired bootstrap intervals; the two quantities are different. Pass `--refresh-figures` to redraw the unchanged Part 4 figures with the installed Matplotlib version; existing figure assets are otherwise preserved.

Full model/data verification remains available through the original [Part 4 verifier](part4-full-results.md#interpretation-and-evidence) and [HPO evidence workflow](hyperparameter-search.md). The next research decision should be based on new chronological validation evidence, with the configuration locked before a fresh final evaluation. The broader [Stage 3 architecture search proposal](architecture-search-stage3.md) records further comparisons; only evidence-backed experiments listed above are included in the result table.
