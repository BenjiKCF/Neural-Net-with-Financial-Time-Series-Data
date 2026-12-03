# 2026 spectral and patch hybrids — H3 evidence

The [H3 preset](../configs/hpo_research2026.json) ran 24 screening trials on the frozen November 26, 2026 CSI300 provider, with 157 factors and a one-day target. Screening uses seed 42, the latest validation fold, up to six epochs and ASHA pruning. Confirmation uses 12 epochs, two chronological folds and five seeds. All 50 confirmation fits are retained. See [model card](../reports/hyperparameter_search/research2026_20261201/MODEL_CARD.md), [resolved recipes](../reports/hyperparameter_search/research2026_20261201/trials.json), [confirmation scores](../reports/hyperparameter_search/research2026_20261201/confirmation.csv), [selection lock](../reports/hyperparameter_search/research2026_20261201/selection_lock.json), [audit](../reports/hyperparameter_search/research2026_20261201/audit.json) and [result](../reports/hyperparameter_search/research2026_20261201/result.json).

The local architectures adapt [M²FMoE (Huang et al., 2026)](https://arxiv.org/abs/2601.08631) and [SEMixer (Zhang et al., 2026)](https://arxiv.org/abs/2602.16220v3); optional expert supervision is inspired by [EliMoE (El Mahtout and Ziel, 2026 preprint)](https://arxiv.org/abs/2605.10330v4). They are not reproductions of the original paper results. [Exact differences](model-provenance.md#2026-research-hybrids).

**Subsequent evidence:** The [120-fit B1 comparison](balanced-family-validation.md)
completed on December 3 with equal new search budgets for all five families and
five-seed confirmation for both spectral families. Its common-grid Mixer scored
0.101946, MoE 0.100095, and best paper-inspired patch variant 0.088204 validation
Rank IC. The exact protected H3 trial-3 recipe confirmed at 0.073814. B1 uses the
same previously inspected validation periods and evaluates no test or portfolio.
The H3 tables below preserve their original screening and confirmation identities.

| Family | Complete / total | Best completed screening Rank IC | Multi-seed confirmation | Historical test |
| --- | ---: | ---: | --- | --- |
| Spectral Regime MoE | 1/3 | 0.041552 (trial 1) | Not shortlisted | Not evaluated |
| Progressive Patch Mixer | 4/9 | 0.111391 (trial 16) | Trial 15: 0.084741; trial 16: 0.079361 | Neither evaluated |
| Spectral Patch MoE | 5/11 | 0.095041 (trial 3) | Not shortlisted | Not evaluated |
| Transformer control | 1/1 | 0.076922 | 0.058010 | -0.022207 |

No new hybrid beat the retrained Mixer (validation 0.096642, test 0.033131) or the H2 MoE reference (validation 0.085759, test 0.056088) in confirmation. The validation-selected Mixer and fixed references alone were evaluated on the previously inspected historical test. Blank test scores do not mean zero. The test leader is not a new validation winner.

## Every screening attempt

| Trial | Architecture | State | Epoch reports | Screen Rank IC | Confirmed Rank IC | Test Rank IC | Optimizer / loss |
| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| 00 | Transformer | COMPLETE | 6 | 0.076922 | 0.058010 | -0.022207 | adamw / mse |
| 01 | Spectral Regime MoE | COMPLETE | 6 | 0.041552 | — | — | adamw / mse |
| 02 | Progressive Patch Mixer | PRUNED | 2 | 0.027674 | — | — | adamw / mse |
| 03 | Spectral Patch MoE | COMPLETE | 6 | 0.095041 | — | — | adamw / mse |
| 04 | Spectral Regime MoE | PRUNED | 2 | 0.046972 | — | — | adamw / mse |
| 05 | Spectral Regime MoE | PRUNED | 2 | 0.041340 | — | — | adamw / mse |
| 06 | Spectral Patch MoE | COMPLETE | 6 | 0.081505 | — | — | adamw / mse |
| 07 | Spectral Patch MoE | PRUNED | 2 | 0.060114 | — | — | muon / mse |
| 08 | Spectral Patch MoE | PRUNED | 2 | 0.049813 | — | — | adamw / ic |
| 09 | Progressive Patch Mixer | COMPLETE | 6 | 0.073354 | — | — | adamw / mse |
| 10 | Progressive Patch Mixer | PRUNED | 2 | 0.036003 | — | — | adamw / mse |
| 11 | Spectral Patch MoE | COMPLETE | 6 | 0.081317 | — | — | adamw / mse |
| 12 | Spectral Patch MoE | PRUNED | 2 | 0.023085 | — | — | muon / mse |
| 13 | Spectral Patch MoE | PRUNED | 2 | 0.051834 | — | — | adamw / mse |
| 14 | Spectral Patch MoE | COMPLETE | 6 | 0.082508 | — | — | muon / mse |
| 15 | Progressive Patch Mixer | COMPLETE | 6 | 0.110486 | 0.084741 | — | muon / huber |
| 16 | Progressive Patch Mixer | COMPLETE | 6 | 0.111391 | 0.079361 | — | muon / huber |
| 17 | Progressive Patch Mixer | PRUNED | 2 | 0.068819 | — | — | muon / huber |
| 18 | Progressive Patch Mixer | PRUNED | 2 | 0.072367 | — | — | adamw / huber |
| 19 | Progressive Patch Mixer | COMPLETE | 6 | 0.091692 | — | — | muon / huber |
| 20 | Progressive Patch Mixer | PRUNED | 2 | 0.079703 | — | — | muon / huber |
| 21 | Spectral Patch MoE | PRUNED | 2 | 0.068606 | — | — | muon / mse |
| 22 | Spectral Patch MoE | PRUNED | 2 | 0.035443 | — | — | adamw / mse |
| 23 | Spectral Patch MoE | COMPLETE | 6 | 0.094998 | — | — | muon / huber |

Pruned values are the last reported screening scores, at a smaller budget; they are not ranked against completed trials as if trained equally. No spectral finalist has five-seed or test evidence within H3. All trial configurations and intermediate curves, including expert supervision weights, are in the linked JSON. The subsequent B1 study supplies registered family controls and validation confirmation without opening another historical test.
