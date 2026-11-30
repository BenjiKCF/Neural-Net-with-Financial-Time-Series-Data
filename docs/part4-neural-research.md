# Part 4: matched neural architecture and training experiments

This opt-in workflow implements the five neural improvements proposed after the
initial Mixer hyperparameter search: Mixer–MoE routing, recurrent Mixer weight
sharing, Huber plus cross-sectional ranking, an isolated Muon comparison, and
joint 1/5/10-session return prediction. It uses the frozen **26 November 2026**
chenditc Qlib release and historical CSI300 membership.

The existing scalar training paths, registered HPO studies and prospective
shadow-pilot protocol are unchanged. New model names belong to a separate
research factory and do not expand the archived model catalog automatically.

## Run the experiments

Install the project's `search` and `dev` extras, then use an existing verified
provider for this release or retrieve that same release:

```bash
fts download-chenditc --provider .data/cn --release 2026-11-26
fts part4 --provider .data/cn --config configs/part4_cpu.json \
  --output runs/part4-cpu --phase register
fts part4 --provider .data/cn --config configs/part4_cpu.json \
  --output runs/part4-cpu
python scripts/publish_part4_evidence.py --study runs/part4-cpu \
  --output runs/part4-cpu-evidence
python scripts/publish_part4_evidence.py --verify runs/part4-cpu-evidence
```

| Preset | Purpose | Folds | Seeds | Epochs per fit | Fits |
| --- | --- | ---: | --- | ---: | ---: |
| `part4_smoke.json` | Real-data execution check | 1 | 42 | 2 | 9 |
| `part4_cpu.json` | Bounded comparative experiment | 2 | 7, 42, 2026 | 6 | 54 |
| `part4_full.json` | Larger matched comparison | 2 | 7, 42, 101, 913, 2026 | 12 | 90 |

All presets use 120 training sessions, 20 validation sessions, 40 test sessions,
64 warmup sessions and a 32-session input window. Longer budgets are distinct
studies. Do not resume an existing output with a changed preset or source tree.
These are epoch-matched comparisons; architecture-dependent compute and elapsed
time are recorded, not assumed equal.

The workflow `Part 4 matched neural research` runs nine training shards in
parallel using the full preset. Each shard trains one variant on both folds and
all five seeds. An evaluation job requires all 90 fits, verifies their identities,
locks the choice using validation, and then evaluates the predeclared variants.
It saves both complete and partial results as GitHub Actions artifacts.

For a training-only shard:

```bash
fts part4 --provider .data/cn --config configs/part4_full.json \
  --output runs/part4-full --phase train --arms mixer_moe
```

`--phase evaluate` refuses incomplete or inconsistent fit sets. The runner
resumes completed fits, archives interrupted fit directories, and retrains those
fits from their declared seed; it does not pretend to resume optimizer state.

## Nine fixed variants

| Variant | Change from retrained Mixer | Heads | Parameters |
| --- | --- | --- | ---: |
| `mixer_muon` | Published Mixer recipe, now using common full-date batches | 1 day | 10,137 |
| `mixer_adamw_matched` | Replace hidden Muon updates with AdamW at the same group rates | 1 day | 10,137 |
| `transformer` | Two temporal self-attention blocks; reference model | 1 day | 30,561 |
| `mixer_moe` | Three feature-regime-dependent forecast experts | 1 day | 12,808 |
| `looped_mixer` | Three passes through the same Mixer block | 1 day | 10,137 |
| `mixer_rank_01` | Huber plus ranking with coefficient 0.1 | 1 day | 10,137 |
| `mixer_rank_03` | Huber plus ranking with coefficient 0.3 | 1 day | 10,137 |
| `mixer_multihorizon` | Shared backbone and separate return heads | 1, 5, 10 days | 11,461 |
| `combined` | Looped Mixer–MoE, ranking 0.1, multiple horizons | 1, 5, 10 days | 16,780 |

Counts use 157 factors, width 32, one unique Mixer block and three experts.
The actual factory and checkpoint receipts are authoritative. The Transformer
is a common-protocol reference; comparisons isolating a single change use the
retrained Mixer. These architectures are local research designs.

The hybrid gate uses causal descriptors of normalized factors: amplitude,
changes between trailing means, dispersion, history coverage and Mixer hidden
state. Its softmax combines both linear multiscale and temporal residual expert
forecasts. A small expert-utilization penalty uses coefficient 0.01. The gate
does not establish that externally defined economic regimes have been identified.

The looped models call the exact same block objects repeatedly. Increasing
`loop_steps` from one to three adds computation but adds no learned parameters.
The one-pass scalar Mixer reproduces the previous implementation exactly.

## Optimizer and loss settings

| Setting | Value |
| --- | --- |
| Width / unique Mixer blocks / lookback | 32 / 1 / 32 |
| Dropout / weight decay | 0 / 0 |
| Muon hidden learning rate | 0.0010372401839298237 |
| AdamW non-hidden learning rate | 0.000589898886829059 |
| AdamW betas | (0.9, 0.98) |
| Muon momentum | 0.95 |
| Huber delta | 0.25201303004629527, in normalized target units |
| Ranking coefficient | 0, 0.1, or 0.3 according to the fixed variant |
| Ranking temperature | 1.0 |
| Gradient norm clip | 2.0 |
| Learning-rate schedule | Constant |
| Training batches | One full date cross section; dates shuffled by seed |
| Inference batch size | 256 |
| Multi-horizon loss weights | Equal, renormalized over heads observed on a date |

For `mixer_muon` versus `mixer_adamw_matched`, the hidden parameter lists,
learning rates, decay, initial weights, input/target endpoints, date order and
optimizer-step count must match. The runner checks saved receipts before
evaluation. Forecast heads, embeddings/projections, normalization parameters,
biases and nonmatrix parameters remain on AdamW. This follows the
[PyTorch Muon parameter guidance](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html).

The ranking objective uses pairwise logistic loss for stocks on the same date:

\[
L_h = \operatorname{Huber}(\hat z_h,z_h)
+ \lambda\,\operatorname{mean}_{i<j,\;z_i\ne z_j}
\log\left(1+\exp[-\operatorname{sign}(z_i-z_j)(\hat z_i-\hat z_j)/\tau]\right).
\]

Tied target pairs are excluded. Singleton/constant-target dates still receive
the Huber term. Ranking optimizes an ordering surrogate; evaluation Rank IC is
Spearman correlation. Neither is a portfolio-return objective.

## Labels and leakage boundaries

The existing one-day convention begins at the next session's close. Following
[Qlib's documented label convention](https://qlib.readthedocs.io/en/latest/component/data.html),
the three labels are:

\[
y_t^{(h)}=C_{t+h+1}/C_{t+1}-1,\qquad h\in\{1,5,10\}.
\]

The maximum label endpoint is eleven **observed exchange sessions** ahead.
Every variant therefore uses eleven-session purges between training and
validation and between validation and test. The requested final signal date,
23 November, resolves to **11 November 2026** on the frozen provider's calendar,
making the final ten-day label observable by 26 November. Future calendar
placeholders are never treated as observed prices.

Feature normalization and each target's mean/scale are fitted on training
observations only. Missing long-horizon targets receive masks and do not remove
otherwise usable one-day observations or historical feature context. Both train
and validation datasets expose only their declared endpoints. The retained
task records describe exactly which data and expressions Qlib prepares.

Every checkpoint is chosen by mean daily validation **one-day** Rank IC. The
variant is then chosen by the equally weighted average across the declared
fold/seed pairs. Ties prefer fewer parameters, then the variant name. The saved
selection lock is validated against every fit before any test dataset is
constructed. Final-fold seed forecasts are averaged in original return units.

All nine variants are evaluated for the predeclared ablations, but the chosen
variant is never reranked using test outcomes. Undefined correlation dates are
counted. A constant forecast against varying targets contributes zero
correlation instead of disappearing from the average. Paired daily comparisons
use an eleven-session circular block bootstrap; intervals are exploratory and
are not adjusted for testing multiple variants or historical reuse.

## Retained evidence and interpretation

The complete package contains the registered data/source/package identities,
all numerical model checkpoints and per-head normalizers, initial-state and
date-order hashes, optimizer ownership, validation predictions and histories,
the selection lock, test predictions for every horizon, resource receipts and a
SHA256 manifest. Verification recomputes validation/test metrics and checks the
retained source against the registered source hashes.

The two-epoch execution check tests the real-data workflow. It is too small to
choose a production model. Even the larger study uses a previously inspected
historical period and is exploratory. Forecast metrics alone do not establish
net portfolio profitability. No result changes the registered prospective
pilot or promotes a trading model automatically.

**Suggested project acronym:** **MIRA — Multiscale Investment Research Architecture**.
This is a proposed name for the broader research framework; repository URLs and
Python/CLI package names remain as documented.

## Completed real-data execution check

All nine variants completed one seed and two epochs on the actual frozen provider. The complete 135-file evidence set passed checksum, source, checkpoint, optimizer-pair and metric-recomputation checks. This run verifies execution; its small budget does not justify model promotion.

![Nine variants on the real-data execution check](assets/part4/execution-check.svg)

| Variant | Validation Rank IC | Test Rank IC | Test RMSE |
| --- | ---: | ---: | ---: |
| `transformer` | 0.091031 | 0.020838 | 0.025844 |
| `combined` | 0.042815 | -0.032529 | 0.026106 |
| `mixer_rank_03` | 0.037770 | -0.038144 | 0.026164 |
| `mixer_rank_01` | 0.032219 | -0.030221 | 0.026100 |
| `mixer_multihorizon` | 0.029953 | -0.028588 | 0.026085 |
| `mixer_moe` | 0.027334 | -0.028162 | 0.026085 |
| `looped_mixer` | 0.025565 | -0.026399 | 0.026067 |
| `mixer_adamw_matched` | 0.025356 | -0.026346 | 0.026068 |
| `mixer_muon` | 0.025314 | -0.026322 | 0.026068 |

Validation selected the Transformer before test evaluation. The new Mixer variants did not beat the matched Mixer control on one-day test Rank IC in this short run. Muon and matched AdamW were nearly identical: their paired test Rank IC difference was +0.00002469, with an exploratory 95% block-bootstrap interval of −0.00005059 to +0.00008282. This does not show an optimizer advantage.

The multi-horizon Mixer produced test Rank IC of 0.059425 at five days and 0.143789 at ten days; the combined model produced 0.068897 and 0.165635. These are different forecast targets, so they do not establish a one-day improvement or a gain over a separately trained long-horizon control.

[Complete result](../reports/part4/execution_20261130/result.json) · [Locked selection](../reports/part4/execution_20261130/selection_lock.json) · [Full checksums](../reports/part4/execution_20261130/manifest.json)

The full two-fold, five-seed, twelve-epoch comparison is a separate predeclared 90-fit campaign. Its results will determine the larger-budget comparison; they are not inferred from this execution check.
