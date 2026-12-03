# Balanced comparison of MIRA and 2026 paper-inspired families

This new experiment gives all five model families the same **new search budget** and
guarantees five-seed confirmation of the previously unconfirmed Spectral Patch MoE
from H3 trial 3. It uses the existing November 26, 2026 data snapshot. The configuration
is registered in [balanced_family_validation.json](../configs/balanced_family_validation.json).

The experiment is validation-only. The validation periods were inspected in earlier
development; this study is neither a new held-out test nor prospective evidence.
Results are reported only after all eight groups pass independent evidence verification.

## Why this comparison is needed

[H3](2026-hybrid-results.md) allocated 3 screening attempts to Spectral Regime MoE,
9 to Progressive Patch Mixer and 11 to Spectral Patch MoE, plus one Transformer control.
Only the patch family reached five-seed confirmation. Its best confirmed recipe scored
0.084741 validation Rank IC, versus 0.096642 for the MIRA Mixer and 0.085759 for the
MIRA Regime Linear MoE reference. Those descriptive differences do not settle the two
spectral families: their best completed screening values were 0.041552 and 0.095041,
with no multi-seed confirmation.

These local compact models adapt mechanisms from [M²FMoE](https://arxiv.org/abs/2601.08631),
[SEMixer](https://arxiv.org/abs/2602.16220), and, in the protected spectral reference,
[EliMoE](https://arxiv.org/abs/2605.10330). They do not reproduce the papers' full models,
datasets, or published SOTA results. See [implementation provenance](model-provenance.md).

## Registered design: 120 fits

| Component | Allocation | Fits |
| --- | --- | ---: |
| Common family screening | 5 families × 4 recipes × 2 folds × seed 42 × 6 epochs | 40 |
| Family confirmation | 1 winner per family × 2 folds × 5 seeds × 12 epochs | 50 |
| Protected recipe confirmation | 3 frozen recipes × 2 folds × 5 seeds × 12 epochs | 30 |
| Total | No pruning, no incomplete-fit substitution | **120** |

The five families are MIRA Multiscale Residual Mixer, MIRA Regime Linear MoE,
Spectral Regime MoE, Progressive Patch Mixer, and Spectral Patch MoE. Every family
receives the same four optimizer/objective combinations: AdamW/MSE, AdamW/Huber,
Muon/MSE, and Muon/Huber. Muon uses AdamW for ineligible parameter groups, following
the established trainer.

All new recipes use width 32, depth 1, a 32-session lookback, 157 features, batch size
256, zero ordinary dropout, learning rate 0.001, constant schedule, weight decay
0.00001, gradient clipping at 1, AdamW betas (0.9, 0.98), Huber delta 0.75,
and Muon matrix learning rate 0.005 with momentum 0.95. Architecture-specific patch,
spectral and routing settings are fixed before training in the configuration.
Direct expert supervision is disabled in the common grid to keep the objective
comparison controlled. Parameters are capped at 100,000; actual counts differ
between architectures, so this is not an exact parameter-count or FLOP match.

Each family's winner maximizes mean daily validation Rank IC across the two screening
folds. Ties use fewer parameters, then recipe name. Every family advances one winner,
even if another family's single-seed score is higher. Confirmation uses seeds
**7, 42, 101, 913, and 2026** and the same complete 12-epoch budget for every arm.
Each fit retains its best validation checkpoint within that budget.

Three protected references receive confirmation without any new screening:

- The exact H1 Mixer recipe used as H3's `reference_initial_mixer`.
- The exact H2 MoE recipe used as H3's `reference_stage2_moe`.
- The exact completed H3 Spectral Patch MoE trial 3 recipe, including its width 16,
  dropout, optimizer settings and direct expert loss weight of 0.1.

The protected recipes' historical search exposure differs. The summary therefore
reports both a ranking of the five families under the common new grid and a ranking
that also includes the protected references. Equal new search budgets do not erase
earlier development decisions or make this an independent confirmatory study.

## Data and chronological boundaries

The runner hashes all consumed calendar, membership and daily feature binaries and
requires exact equality to H3's retained provider fingerprint. It also requires the
same observed-session folds, one-day return label, preprocessing and complete
validation endpoint/label rosters.

| Fold | Training, 120 sessions | Validation, 20 sessions |
| --- | --- | --- |
| 0 | January 15–July 16, 2026 | July 21–August 17, 2026 |
| 1 | February 24–August 17, 2026 | August 20–September 16, 2026 |

The target is `Ref($close, -2) / Ref($close, -1) - 1`. Two observed-session purges
separate training, validation and the already inspected historical test interval.
The existing `prepare_dataset(..., evaluation=False)` path truncates the handler to
the validation label endpoint and exposes only train and validation segments.
No historical test predictions, test-based reselection or portfolio run are performed.

## Execution and evidence

[run_balanced_family_validation.py](../scripts/run_balanced_family_validation.py) runs
eight independent groups. Each family group performs 8 screening and 10 confirmation
fits; each protected group performs 10 confirmation fits. Parallel jobs can share a
configuration but must agree on the full study identity, including source commit,
source hashes, provider fingerprint, resolved recipes, folds and package versions.

```bash
python scripts/run_balanced_family_validation.py --validate-config

python scripts/run_balanced_family_validation.py \
  --provider .data/cn \
  --output runs/balanced/spectral_patch_moe \
  --group spectral_patch_moe

python scripts/run_balanced_family_validation.py \
  --output runs/balanced/spectral_patch_moe --verify

# After all eight group directories are restored under runs/balanced:
python scripts/run_balanced_family_validation.py \
  --output runs/balanced --aggregate
```

Group names are `multiscale_residual_mixer`, `regime_linear_moe`,
`spectral_regime_moe`, `progressive_patch_mixer`, `spectral_patch_moe`,
`reference_initial_mixer`, `reference_stage2_moe`, and
`reference_spectral_patch_trial3`.

Each group preserves the pre-training protocol, bundled source, all fit receipts,
per-epoch history, validation forecasts, daily metrics, numerical NPZ checkpoints,
shortlist lock, result and SHA-256 manifests. Interrupted partial fits are retained;
completed fits may be resumed only after their identity, hashes and metrics verify.
The protected references are retrained in the current common runtime rather than
borrowing scores or checkpoints from the previous study.

Independent verification loads every numerical checkpoint, checks finite weights,
architecture and parameter counts, verifies the full epoch budget and selected
checkpoint, recomputes validation metrics from retained forecasts, reconstructs each
shortlist and ranking, and enforces identical ordered endpoints and labels across
all groups and both phases. Aggregate publication requires exactly **40 screening
and 80 confirmation fits**. Prediction inference is not replayed by this verifier;
it verifies retained numerical state and scores, and explicitly records that limit.

The aggregate output is `runs/balanced/summary/result.json`, with separate common-grid
and protected-reference rankings and a manifest for the eight group artifacts.
Fold/seed standard deviations describe dispersion; the ten fits share market periods
and are not ten independent market samples or confidence intervals.
