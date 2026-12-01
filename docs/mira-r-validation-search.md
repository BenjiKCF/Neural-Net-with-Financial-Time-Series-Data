# MIRA-R independent validation-only search

This is a separate development study, not a change to the seven-arm five-day experiment on PR #31. It does not open the test dataset. Uses the same frozen 26 November 2026 provider, 157 factors, complete CSI300 decision-date panels, five-day target, 120 training sessions and the two Part 4-derived validation folds. No new data, trading or official StockMamba reproduction.

## Bounded optimization

The [registered preset](../configs/mira_r_validation_search.json) screens 12 one-factor variations of the original MIRA-R on two validation folds at seed 42 (24 fits, 3 epochs). Select the best two by mean validation daily Rank IC; exact ties favor smaller parameter counts then lexical identifier. Confirm them alongside exact original MIRA-R, Regime Linear MoE and multiscale linear control recipes (50 fits, 2 folds × 5 seeds × 5 arms, 6 epochs). All candidates must remain under or equal to 100,000 parameters. Control recipes match the earlier architecture and optimizer settings; the independently registered maximum window is 16 and controls receive only their original 8-session trailing slice. The common endpoint roster is enforced during verification.

| Dimension | Variants |
| --- | --- |
| Expert count | 1, 2, 3 (reference), 4 |
| Factor gate temperature | 0.5, 1 (reference), 2 |
| Hidden width | 16, 32 (reference), 48 |
| SSM state size | 8, 16 |
| Lookback | 8, 16 |
| Loss | MSE versus rank-position + IC; lighter rank weighting |
| AdamW LR | 0.0004, 0.0013 |

Temperature controls **factor gating**, not expert-routing softmax. Only the stated dimension changes for each variant, except lighter rank which jointly reduces tail and IC weights. This is a limited screen, not exhaustive HPO. Training labels mask the objective only; stock panels remain complete. Validation selection and seed variation are not independent prospective evidence.

Run with the existing verified provider:

```bash
python scripts/run_mira_r_validation_search.py --validate-config
python scripts/run_mira_r_validation_search.py --provider .data/cn --output runs/mira-r-validation
python scripts/run_mira_r_validation_search.py --output runs/mira-r-validation --verify
```

The runner saves the exact registered recipe, provider fingerprint, source hashes, validation forecasts, per-fit numerical checkpoints, full fit roster, shortlist, selected recipe, and artifact hashes. No historical test result or profitability claim is made. After this study, choose any subsequent held-out evaluation separately and preserve the original seven-arm result. If the 42-fit baseline or the new search is incomplete, label the status accordingly.


## Execution history

- [Run 46645391425](https://github.com/BenjiKCF/MIRA/actions/runs/46645391425), initial commit `d4440b0`: Docker build, eight focused tests, parameter ceiling and frozen data restore succeeded. Source-commit readback failed on Git's ownership check before the first fit. The retained [environment-only artifact](https://github.com/BenjiKCF/MIRA/actions/runs/46645391425/artifacts/15487522711) has ZIP digest `sha256:34bb4179c72a8f3dd4b59aaaf1d6739f485f856cf5cfbc3cf94299d935be6fa8`. No fit or validation result exists for this attempt. The continuation uses a checkout-specific, command-local Git trust exception and verifies the mounted HEAD against the workflow SHA before restoring data. Scientific configuration is unchanged.

## Completed validation-only results (2026-12-01)

[Successful workflow](https://github.com/BenjiKCF/MIRA/actions/runs/46649158561) · [Retained full artifact](https://github.com/BenjiKCF/MIRA/actions/runs/46649158561/artifacts/15491945476) · [Independent audit record](../reports/mira-r-validation/audit-46649158561.json).

All 24 screening and 50 confirmation fits completed. Nine focused tests, checkout identity, frozen data restoration, the search and the workflow verifier passed; both standard CI workflows passed. The original reference remained the validation-selected winner: **no challenger improved the registered mean Rank IC objective**.

| Model | Parameters | Mean Rank IC ↑ | Fit SD | Mean RMSE ↓ | Mean IC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| MIRA-R (reference) | 61,928 | 0.108933 | 0.074740 | 0.067551 | 0.128328 |
| MIRA-R (MSE) | 61,928 | 0.100687 | 0.071309 | 0.066267 | 0.108086 |
| MIRA-R (lighter rank) | 61,928 | 0.095559 | 0.072623 | 0.067388 | 0.102667 |
| Regime Linear MoE | 10,850 | 0.092226 | 0.078813 | 0.066662 | 0.101346 |
| Multiscale linear | 629 | 0.084370 | 0.067694 | 0.066750 | 0.094218 |

Each confirmation cell averages the ten individual fitted validation scores (two chronological folds × five seeds), not an ensemble prediction. SD is population standard deviation across ten fits; it is descriptive, not an independent-sample confidence interval. The five-day labels overlap in time; seeds share data and the confirmation reuses the screening folds and seed 42. The observed differences are not prospective evidence. MSE had the smallest mean RMSE but was not selected by Rank IC.

### Screening (two folds, seed 42, three epochs)

| Configuration | Mean Rank IC | Parameters |
| --- | ---: | ---: |
| mse_objective | 0.204532 | 61928 |
| lighter_rank | 0.145361 | 61928 |
| two_experts | 0.138502 | 61830 |
| narrow | 0.132845 | 37464 |
| gate_warm | 0.130077 | 61928 |
| larger_state | 0.117210 | 82088 |
| wider | 0.116074 | 95608 |
| longer_window | 0.115782 | 61928 |
| gate_cool | 0.114264 | 61928 |
| single_expert | 0.108541 | 61667 |
| four_experts | 0.105786 | 62026 |
| lower_lr | 0.074382 | 61928 |

The top two challengers were MSE and lighter rank. The 0.204532 MSE screen score fell to 0.100687 across five seeds; the single-seed screen should not be treated as a performance improvement.

### Variation and selected hyperparameters

| Model | Fold 0 mean | Fold 1 mean | Seed 7 | Seed 42 | Seed 101 | Seed 913 | Seed 2026 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MIRA-R (reference) | 0.068015 | 0.149852 | 0.094800 | 0.158279 | 0.133205 | 0.131110 | 0.027272 |
| MIRA-R (MSE) | 0.094901 | 0.106474 | 0.099325 | 0.204532 | 0.087935 | 0.075081 | 0.036563 |
| MIRA-R (lighter rank) | 0.069187 | 0.121931 | 0.088992 | 0.156049 | 0.068840 | 0.111640 | 0.052273 |
| Regime Linear MoE | 0.061386 | 0.123067 | 0.093834 | 0.147847 | 0.088523 | 0.098272 | 0.032656 |
| Multiscale linear | 0.060045 | 0.108695 | 0.093648 | 0.113620 | 0.093364 | 0.095105 | 0.026112 |

MIRA-R reference: 157 input factors, width 32, four temporal heads, two stock-attention heads, state size 8, three experts, factor gate temperature 1, dropout 0, eight-session lookback, AdamW LR 0.0013, weight decay 0.00001, gradient clip 1, rank-position tail weight 2 and IC weight 0.1, 120 training sessions, 20 validation sessions per fold, six epochs with best validation checkpoint per fit. Same frozen provider and 100,000 parameter ceiling. MSE changes only the objective; lighter rank uses tail weight 0.5 and IC weight 0.05. MSE beats the reference on six of ten matched fold/seed fits but loses by 0.008246 mean Rank IC; lighter rank loses by 0.013374. The reference's five seed means span 0.027272–0.158279.

### Independent artifact verification

Downloaded the 21,470,559-byte ZIP, verified SHA-256 `a590ccfc7889125d300d64f69bc5fc4b2bf8287279f5d178a109efa28a580a96` and all 382 ZIP CRCs; verified the exact manifest coverage and all 379 SHA-256 file hashes. Checked 74 exact fold/model/seed identities, registered arms, finite numerical checkpoint arrays, hashes and element counts, best epochs, exact common ordered endpoint/label rosters, and daily Pearson/Spearman correlations, RMSE and MAE from the saved forecasts (restoring CSV labels to their original float32 representation). Recomputed shortlist and selection; maximum mean metric disagreement was below 2e-16. Fold 0: 6,000 endpoints, 5,992 finite labels, June 12–July 10; fold 1: 6,000 endpoints and finite labels, July 28–August 24; 20 sessions each in 2026. All four retained tasks expose train and validation only. Provider fingerprint matches the frozen H2 reference; original and corrected committed presets are identical. The archive contains original numerical checkpoints and daily evidence, not committed to the repository. No independent retraining or inference from weights was performed by this readback audit. No test result, portfolio return, deployment, or superiority to the published StockMamba model is claimed. This study does not alter PR #31.
