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
