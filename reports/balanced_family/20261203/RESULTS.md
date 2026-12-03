# Balanced MIRA and 2026 paper-inspired validation results

All 120 fits passed independent evidence verification. The study uses the frozen November 26, 2026 provider and the previously inspected H3 validation folds. No historical test, prospective validation or portfolio result is evaluated here.

**Selected within the equal new search budget:** `multiscale_residual_mixer/adamw_huber`. **Highest validation score including protected historical recipes:** `multiscale_residual_mixer/adamw_huber`.

## Eight confirmed arms

Each arm has two folds × five seeds × twelve epochs. A fit's checkpoint maximizes its validation Rank IC within the complete epoch budget. The standard deviation describes fold/seed dispersion and is not a confidence interval.

| Arm | Recipe | Parameters | Validation Rank IC | Fold/seed SD | Validation RMSE | Fits |
| --- | --- | --- | --- | --- | --- | --- |
| MIRA Mixer | adamw_huber | 10137 | 0.101946 | 0.014649 | 0.024624 | 10 |
| MIRA Regime MoE | adamw_huber | 2210 | 0.100095 | 0.013637 | 0.024633 | 10 |
| Protected H1 Mixer | reference_initial_mixer | 10137 | 0.096642 | 0.015674 | 0.024555 | 10 |
| Progressive Patch Mixer | muon_mse | 24473 | 0.088204 | 0.014817 | 0.024895 | 10 |
| Protected H2 MoE | reference_stage2_moe | 10850 | 0.085759 | 0.030587 | 0.024689 | 10 |
| Protected H3 Spectral Patch #3 | reference_spectral_patch_trial3 | 10606 | 0.073814 | 0.025153 | 0.024772 | 10 |
| Spectral Patch MoE | muon_mse | 34366 | 0.072984 | 0.018654 | 0.025650 | 10 |
| Spectral Regime MoE | muon_huber | 12508 | 0.068213 | 0.026514 | 0.025055 | 10 |

The five common-grid families receive equal new search budgets. The three protected recipes have different historical search exposure and are reported as separate reference arms. Architecture parameter counts and compute are not exactly matched.

## All twenty common-grid screening recipes

Every recipe completes six epochs on both folds with seed 42. No trial is pruned; one recipe per family advances by its mean daily validation Rank IC.

| Family | Recipe | Parameters | Fold 0 Rank IC | Fold 1 Rank IC | Mean Rank IC | Fits |
| --- | --- | --- | --- | --- | --- | --- |
| MIRA Mixer | adamw_huber | 10137 | 0.072044 | 0.117436 | 0.094740 | 2 |
| MIRA Mixer | adamw_mse | 10137 | 0.086036 | 0.095501 | 0.090769 | 2 |
| MIRA Mixer | muon_huber | 10137 | 0.071845 | 0.116971 | 0.094408 | 2 |
| MIRA Mixer | muon_mse | 10137 | 0.085653 | 0.095760 | 0.090707 | 2 |
| Progressive Patch Mixer | adamw_huber | 24473 | 0.073305 | 0.086443 | 0.079874 | 2 |
| Progressive Patch Mixer | adamw_mse | 24473 | 0.088336 | 0.080152 | 0.084244 | 2 |
| Progressive Patch Mixer | muon_huber | 24473 | 0.074919 | 0.093767 | 0.084343 | 2 |
| Progressive Patch Mixer | muon_mse | 24473 | 0.087572 | 0.082039 | 0.084805 | 2 |
| MIRA Regime MoE | adamw_huber | 2210 | 0.072886 | 0.109039 | 0.090963 | 2 |
| MIRA Regime MoE | adamw_mse | 2210 | 0.087133 | 0.083639 | 0.085386 | 2 |
| MIRA Regime MoE | muon_huber | 2210 | 0.077526 | 0.097313 | 0.087420 | 2 |
| MIRA Regime MoE | muon_mse | 2210 | 0.088256 | 0.077213 | 0.082734 | 2 |
| Spectral Patch MoE | adamw_huber | 34366 | 0.063610 | 0.076187 | 0.069899 | 2 |
| Spectral Patch MoE | adamw_mse | 34366 | 0.073266 | 0.079385 | 0.076326 | 2 |
| Spectral Patch MoE | muon_huber | 34366 | 0.091920 | 0.066038 | 0.078979 | 2 |
| Spectral Patch MoE | muon_mse | 34366 | 0.081236 | 0.080161 | 0.080698 | 2 |
| Spectral Regime MoE | adamw_huber | 12508 | 0.058499 | 0.108689 | 0.083594 | 2 |
| Spectral Regime MoE | adamw_mse | 12508 | 0.066838 | 0.092628 | 0.079733 | 2 |
| Spectral Regime MoE | muon_huber | 12508 | 0.064663 | 0.105538 | 0.085101 | 2 |
| Spectral Regime MoE | muon_mse | 12508 | 0.071425 | 0.098390 | 0.084907 | 2 |

## Confirmation by fold

| Arm | Recipe | Fold | Mean Rank IC | Across-seed SD | Mean RMSE | Seeds |
| --- | --- | --- | --- | --- | --- | --- |
| MIRA Mixer | adamw_huber | fold-0 | 0.095418 | 0.016864 | 0.028279 | 5 |
| MIRA Mixer | adamw_huber | fold-1 | 0.108473 | 0.007717 | 0.020968 | 5 |
| Progressive Patch Mixer | muon_mse | fold-0 | 0.087580 | 0.016905 | 0.028336 | 5 |
| Progressive Patch Mixer | muon_mse | fold-1 | 0.088827 | 0.012350 | 0.021454 | 5 |
| Protected H1 Mixer | reference_initial_mixer | fold-0 | 0.083659 | 0.011059 | 0.028226 | 5 |
| Protected H1 Mixer | reference_initial_mixer | fold-1 | 0.109626 | 0.005644 | 0.020884 | 5 |
| Protected H3 Spectral Patch #3 | reference_spectral_patch_trial3 | fold-0 | 0.063758 | 0.029219 | 0.028507 | 5 |
| Protected H3 Spectral Patch #3 | reference_spectral_patch_trial3 | fold-1 | 0.083869 | 0.014469 | 0.021037 | 5 |
| Protected H2 MoE | reference_stage2_moe | fold-0 | 0.070096 | 0.036969 | 0.028322 | 5 |
| Protected H2 MoE | reference_stage2_moe | fold-1 | 0.101423 | 0.003711 | 0.021057 | 5 |
| MIRA Regime MoE | adamw_huber | fold-0 | 0.097468 | 0.017562 | 0.028244 | 5 |
| MIRA Regime MoE | adamw_huber | fold-1 | 0.102723 | 0.007049 | 0.021023 | 5 |
| Spectral Patch MoE | muon_mse | fold-0 | 0.071805 | 0.023980 | 0.029137 | 5 |
| Spectral Patch MoE | muon_mse | fold-1 | 0.074163 | 0.010867 | 0.022164 | 5 |
| Spectral Regime MoE | muon_huber | fold-0 | 0.043731 | 0.011939 | 0.028807 | 5 |
| Spectral Regime MoE | muon_huber | fold-1 | 0.092696 | 0.008043 | 0.021304 | 5 |

The validation folds are July 21–August 17 and August 20–September 16, 2026. They share prior development history and are not fresh independent market samples. The paper-inspired architectures are compact local adaptations, not reproductions of the source papers' published SOTA benchmarks.

## Inspectable evidence

[Protocol](protocol.json), [machine-readable result](result.json), [all screening fits](screening.csv), [all confirmation fits](confirmation.csv), [archive index](archive_index.json), and [publication audit](publication_audit.json). The index records each group's complete evidence archive, source manifest and individual member checksums. Checkpoints and retained forecasts were verified; prediction inference was not replayed.
