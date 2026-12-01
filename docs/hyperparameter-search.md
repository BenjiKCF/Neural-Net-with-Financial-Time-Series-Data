# Hyperparameter search

The [completed 48-trial Stage 2 search](hpo-mixer-moe-stage2.md) selected a
Regime Linear MoE with AdamW, with historical test Rank IC **0.056088**. The
[expanded results report](results-overview.md) compares its full evidence with
the initial 24-trial study documented below and the separate Part 4 experiments.
The [Stage 3 proposal](architecture-search-stage3.md) describes further
architecture comparisons; it has not been launched.

`fts hpo` runs a reproducible search over the project's scratch neural models. It saves every trial, rechecks shortlisted candidates across chronological folds and seeds, then evaluates the validation-selected model against a fixed Transformer control and zero-return forecast.

The framework is separate from the registered five-seed campaign and prospective operations pilot. It does not alter their configurations, models, or observations. See the [project guide](../README.md) for installation and the [acceptance guide](remaining-acceptance.md) for their status.

## Run a study

Use a supported Python environment with PyTorch and the search extra:

```bash
python -m pip install -e ".[neural,search]"
fts download-chenditc --provider .data/cn --release 2026-11-26
fts hpo --provider .data/cn --config configs/hpo_cpu.json --output runs/hpo-cpu
```

If the verified provider already exists, use it directly. To inspect the registered protocol before starting training:

```bash
fts hpo --provider .data/cn --config configs/hpo_cpu.json \
  --output runs/hpo-cpu --register-only
```

Then run the same command without `--register-only`. The provider must match the declared real-data release. The study records the data identity, source-code hashes, package versions, exact split dates, seeds, and configuration in `protocol.json`.

Both presets include Muon and therefore require a PyTorch build exposing `torch.optim.Muon`. If it is unavailable, remove `muon` from a copied configuration and choose a new study name/output before registering. The framework fails explicitly instead of substituting an optimizer.

For the larger preset on a CUDA host:

```bash
fts hpo --provider .data/cn --config configs/hpo_full.json --output runs/hpo-full
```

### Presets and scope

These are declared resource budgets, not completed-run measurements. The CPU preset searches three architectures; the full preset covers all seven scratch neural architectures.

| Setting | [CPU preset](../configs/hpo_cpu.json) | [Full preset](../configs/hpo_full.json) |
| --- | --- | --- |
| Architectures | Transformer, multiscale residual mixer, regime linear MoE | Those three plus DeepSeek, GLM, Qwen, and TimesFM mini |
| Trial budget | 24 terminal trials | 240 terminal trials |
| Search epoch ceiling | 6 | 27 |
| Pruner | ASHA; minimum resource 2 epochs | Hyperband; minimum resource 3 epochs |
| Reduction factor | 3 | 3 |
| Shortlist | Up to 2 new candidates plus incumbent | Up to 5 new candidates plus incumbent |
| Confirmation budget | 6 epochs per fit | 36 epochs per fit |
| Validation folds | 2 | 3 |
| Training / validation sessions per fold | 120 / 20 | 504 / 63 |
| Reserved evaluation sessions | 40 | 126 |
| Feature/history warmup sessions | 64 | 128 |
| Search training seed | 42 | 42 |
| Confirmation seeds | 7, 42, 2026 | 7, 42, 101, 913, 2026 |
| Execution | CPU, 2 Torch threads, FP32 | CUDA, 4 Torch threads, FP32 |
| Screening timeout | 1,800 seconds | 172,800 seconds |

Both presets pin release `2026-11-26` and final evaluation signal date `2026-11-23`. Fold dates are derived from the observed trading calendar, including the label horizon and purge; inspect the registered dates rather than inferring them from weekdays.

**Timeout boundary:** `timeout_seconds` is checked before starting another screening trial and at epoch boundaries. It may prune an unfinished non-incumbent trial after an epoch; the incumbent remains exempt and a completed final epoch is retained. It never interrupts an optimizer batch. The limit excludes dataset preparation and all confirmation/evaluation work, and the elapsed screening counter starts again when an interrupted screening invocation resumes. It is not a hard wall-clock limit for the whole command.

Completed, pruned, and failed trials all consume the trial budget. A timeout can leave fewer completed candidates than requested; queued trials can remain waiting. The output reports the actual states and runtime.

## How selection works

1. **Register the study.** Freeze its data, code, parameters, chronology, and selection rule before training.
2. **Screen on the latest validation fold.** Queue the incumbent and one AdamW/MSE anchor per architecture, then make sequential TPE suggestions. Every screening fit uses the same declared training seed.
3. **Prune at matched epoch counts.** Report running-best validation Rank IC after each epoch. The incumbent always receives the full screening budget.
4. **Confirm candidates.** Retrain the best completed new candidates and the incumbent on every declared validation fold and confirmation seed. Each fit receives the same confirmation epoch ceiling and chooses its checkpoint using validation Rank IC.
5. **Lock selection.** Maximize the mean validation Rank IC across fold/seed fits. Exact ties use fewer parameters, then candidate ID. Write `selection_lock.json` before preparing any evaluation dataset.
6. **Evaluate once under that lock.** Average the final fold's raw-return predictions equally across the declared seeds. Score the selected candidate, the incumbent, and zero return on the reserved historical interval. Test scores never rerank candidates.

The fixed primary metric is **mean daily validation Rank IC**: compute Spearman correlation across instruments on each valid date, then give dates equal weight. Singleton or constant cross sections cannot define a correlation and are excluded; the metric records the number of eligible dates. RMSE and MAE are reported alongside it, without changing the winner.

The incumbent uses the existing Transformer recipe: width 32, two layers, four heads, lookback 32, dropout 0.1, AdamW at `0.001`, weight decay `0.0001`, batch size 512, MSE, and a constant learning rate. Its historical all-parameter decay convention is retained.

**This is a newly trained control under the HPO protocol.** Its checkpoint is selected by Rank IC on the new folds. The original benchmark selected training checkpoints using validation MSE before comparing model Rank IC. Consequently, this control's scores are not a reproduction of the old README numbers. All contenders use the same new checkpoint-selection rule; the incumbent remains eligible to win.

### TPE, ASHA, and Hyperband

The sampler uses Optuna's multivariate, group-decomposed TPE with eight startup trials. Conditional groups allow architecture-specific settings to appear only when relevant. Suggestions are sequential, and the sampler seed is reconstructed from the search seed and trial number so the sampling policy is explicit on resume. [Optuna TPE documentation](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html)

ASHA uses one successive-halving bracket and suits the small CPU budget. Hyperband uses several brackets to balance different training allocations, which is more useful at the full preset's trial budget. TPE needs startup observations within each Hyperband bracket; combining Hyperband with a tiny study can leave little budget for adaptive suggestions. [ASHA](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.pruners.SuccessiveHalvingPruner.html) · [Hyperband](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.pruners.HyperbandPruner.html)

Epochs are the pruning resource, not equal FLOPs. A wide model and a narrow model can have different runtime at the same epoch count. Fit receipts record parameter counts, optimizer steps, and elapsed time. The protocol is a bounded search, not an exhaustive architecture comparison or a claim of global optimality.

The registered implementation can record an ASHA rejection at the final epoch. Such a trial has spent the full resource budget but remains `PRUNED`; only `COMPLETE` trials enter the shortlist. Every intermediate score is retained. The publication audit separately compares the shortlist with the highest-scoring trials that reached the full epoch budget, so this eligibility rule's effect can be inspected.

## Search space

Categorical choices are declared in the preset. Continuous ranges and conditional branches are implemented in [`sample_candidate`](../src/financial_ts/hpo.py); the resolved recipe is saved with each trial.

| Dimension | CPU choices | Full choices |
| --- | --- | --- |
| Width | 16, 32 | 32, 64, 128, 256 |
| Depth | 1, 2 | 1, 2, 3, 4 |
| Lookback sessions | 16, 32 | 16, 32, 64, 128 |
| Attention heads | 2, 4 | 2, 4, 8 |
| Optimizer | AdamW, RAdam, Muon + AdamW | AdamW, RAdam, SGD/Nesterov, Muon + AdamW |
| Training loss | MSE, Huber, MSE + daily IC penalty | Same |
| Batch size | 256, 512 | 128, 256, 512 |
| Dropout | 0, 0.1, 0.2 | 0, 0.1, 0.2, 0.3 |
| Schedule | Constant or cosine | Same |
| Adam beta1 | 0.9 | 0.85, 0.9, 0.95 |
| Adam beta2 | 0.98, 0.999 | 0.95, 0.98, 0.999 |
| Gradient norm limit | 0.5, 1, 2 | 0.5, 1, 2, 5 |

Attention-head choices apply to attention architectures. The mixer and regime MoE use a compatible interface value without introducing attention heads. For the regime MoE, depth means gating-network depth and the number of return experts remains fixed at three.

| Conditional parameter | Implemented range |
| --- | --- |
| AdamW/RAdam LR; Muon's auxiliary AdamW LR | Log-uniform `3e-5`–`3e-3` |
| SGD LR | Log-uniform `1e-3`–`0.1` |
| Muon hidden-weight LR | Log-uniform `1e-3`–`0.1`, separate from auxiliary LR |
| SGD/Muon momentum | 0.9 or 0.95 |
| Weight decay | Exactly zero, or log-uniform `1e-6`–`0.1` |
| Cosine warmup fraction | 0, 0.05, 0.1 of optimizer steps |
| Cosine final/base LR ratio | Log-uniform `0.01`–`0.2` |
| Huber delta | Log-uniform `0.25`–`2`, in training-normalized target units |
| Daily IC penalty weight | Log-uniform `0.01`–`1` |
| DeepSeek/GLM/Qwen experts | 2, 4, 8 |
| Their auxiliary balancing-loss weight | Log-uniform `1e-4`–`0.05` |
| DeepSeek top-k / compression / hyper-connection streams | 1 or 2 / 2 or 4 / 2 or 4 |
| GLM loop passes | 1, 2, 3 |
| Qwen local kernel | 3, 5 |
| TimesFM mini patch length / variates | 2, 4, 8 / 4, 8 |

The full preset includes those architecture-specific branches. The CPU preset does not evaluate the four additional mini architectures. Internal feed-forward ratios, factor definitions, data release, seeds, fees, and split rules are not tuning dimensions. Official pretrained TimesFM weights are outside this scratch-model search.

### Losses and optimizer groups

MSE and Huber use shuffled row batches. The IC branch uses **one complete eligible supervised cross section per batch**, shuffling dates only. Its loss is MSE plus a weighted `1 - Pearson IC` penalty; it is not a differentiable Spearman loss. A constant target cross section falls back to MSE. Batch-size choices still control batched prediction, but do not truncate the IC training cross section.

New candidates exclude biases, normalization parameters, and other parameters with fewer than two dimensions from weight decay. The incumbent retains its original all-parameter convention for a faithful recipe control. AdamW uses decoupled weight decay; RAdam and SGD retain their native PyTorch optimizer semantics. [AdamW documentation](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)

Muon is optional and uses conservative parameter routing: eligible hidden 2D matrices go to Muon; projections, embeddings, output/readout heads, normalization, biases, non-2D parameters, and the regime model's final expert forecasts go to AdamW. Each fit saves the exact parameter names, counts, decay, and learning rate for every group. The resolved recipe records the LR-adjustment policy; the presets do not search that policy. This comparison does not assume Muon is best for financial data. [Muon documentation](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html)

## Chronology and interpretation

Features observed through close `t` predict `close[t+2] / close[t+1] - 1`. Training and validation partitions are separated by two observed trading sessions so training labels cannot cross into validation. The final validation interval is similarly separated from evaluation. Feature and target normalization are fitted from each fold's training portion only.

During screening and confirmation, the datasets expose only the registered training and validation segments. Their selected labels mature before the reserved evaluation period. The full test segment is enabled and scored after the selection lock is written. Chronological validation follows the rolling-origin principle described in [Forecasting: Principles and Practice](https://otexts.com/fpp3/toolbox.html#time-series-cross-validation).

The evaluation interval has already been inspected in other project research. Reserving it from this new search does **not** turn it into fresh prospective evidence. Multiple folds and seeds make development comparisons more informative, but do not remove selection bias or historical reuse. These validation folds are confirmation within model development, not independent evidence that the selected model generalizes. [Cawley and Talbot, 2010](https://jmlr.org/papers/v11/cawley10a.html)

`result.json` includes an exploratory paired circular block-bootstrap interval for the selected-minus-incumbent daily Rank IC difference: 5-session blocks, 2,000 draws, and a fixed seed. It preserves common-date dependence rather than treating asset rows as independent. The interval is not adjusted for prior historical reuse or the model-selection process. This command evaluates forecasts; it does not generate a new costed portfolio-profit claim.

## Outputs and resuming

| Path inside the study directory | Contents |
| --- | --- |
| `protocol.json` | Registered configuration, exact folds, data/code/package identities, and selection policy |
| `study.sqlite3` | Persistent Optuna trial state |
| `trials.json`, `trials.csv` | All trial states, configurations, scores, and intermediate reports |
| `screening/trial-*/progress.json` | Per-epoch evidence, including pruned trials |
| `screening/trial-*/fit.json` | Completed fit metrics, learning history, and optimizer groups |
| `shortlist.json` | Candidates entering confirmation, trial-state counts, and screening runtime |
| `confirmation.csv` | Every completed candidate/fold/seed validation result |
| `confirmation/<candidate>/<fold>/seed-*/` | Fit receipt and validation predictions/daily metrics |
| `confirmation/<candidate>/<final-fold>/seed-*/checkpoint/` | Numerical weights and metadata for final-fold seed models |
| `selection_lock.json` | Winner, validation ranking, candidate recipes, and fixed ensemble rule |
| `test-<candidate>.csv`, `test-daily-<candidate>.csv` | Selected/control historical predictions and daily metrics |
| `result.json` | Final configuration, evaluation metrics, paired interval, and limitations |

Rerun the identical command to continue an interrupted study. A directory lock prevents concurrent writers. Registration rejects changed data, code, configuration, or package identity; use a new directory for a new experiment. Interrupted screening trials are retained as failed, and incomplete confirmation folders are archived before retraining. A finished selection lock is reused without reopening model selection.

The runner restarts interrupted fits rather than restoring in-progress optimizer/scheduler state. The saved checkpoints are numerical inference states. Deterministic seeds, FP32, sequential suggestions, and deterministic Torch algorithms support repeatability; identical floating-point results across different hardware or package versions are not promised. [Optuna reproducibility guidance](https://optuna.readthedocs.io/en/stable/faq.html)

### Load the saved model correctly

Each checkpoint contains `weights.npz` and `metadata.json`. The loader checks the weight hash, tensor names/shapes, and finite values, and loads NumPy arrays with `allow_pickle=False`. Metadata includes the resolved architecture/training recipe and training-target mean/scale.

**The feature normalizer is reconstructed from the pinned provider and registered training segment.** The numerical checkpoint alone is not a standalone deployment bundle. Use `prepare_dataset` with the original final fold to reproduce Qlib's training-fitted feature processing, then set its window length from the saved candidate configuration before predicting.

```python
import json
from pathlib import Path
import pandas as pd
from financial_ts.hpo import prepare_dataset
from financial_ts.hpo_training import TrainedCandidate

root = Path("runs/hpo-cpu")
protocol = json.loads((root / "protocol.json").read_text())
lock = json.loads((root / "selection_lock.json").read_text())
fold = protocol["folds"][-1]
dataset = prepare_dataset(".data/cn", fold, root / "replay", evaluation=True)
dataset.step_len = lock["candidates"][lock["selected"]]["sequence_length"]
predictions = []
for seed in lock["ensemble_seeds"]:
    checkpoint = root / "confirmation" / lock["selected"] / fold["id"] / f"seed-{seed}" / "checkpoint"
    model = TrainedCandidate.load(checkpoint, device="cpu", threads=2)
    predictions.append(model.predict(dataset, "test").rename(str(seed)))
aligned = pd.concat(predictions, axis=1)
if aligned.isna().any().any():
    raise ValueError("Seed predictions are not aligned")
ensemble = aligned.mean(axis=1)
```

## Recorded result

The completed [CPU study](../reports/hyperparameter_search/cpu_20261129/MODEL_CARD.md) selected **trial 23, Multiscale Residual Mixer**, before opening its evaluation segment. Source commit: [`3c6758b`](https://github.com/BenjiKCF/Neural-Net-with-Financial-Time-Series-Data/commit/3c6758bbd3754189c6bd6649c8797d48cdc1fb39). The registered source files are unchanged by this result publication.

### Measured budget and chronology

- **24 screening trials:** 9 `COMPLETE`, 15 `PRUNED`, 0 `FAIL`. Ten trials stopped after two epochs; five received a pruning decision at the sixth epoch. The two highest-scoring configurations among all 14 full-budget trials were the same two admitted to confirmation.
- **18 confirmation fits:** two new candidates plus the incumbent, two validation periods, three seeds, six epochs per fit. Each model retains its own validation-selected checkpoint.
- **Runtime:** screening took 23 minutes 26 seconds; registration through evaluation took 51 minutes 42 seconds. Independent confirmation fits used coordinated processes with two Torch threads each, up to four simultaneous fits. The command itself supports sequential reproduction; [execution receipts](../reports/hyperparameter_search/cpu_20261129/execution_receipts/) record the parallel work and any staged fits that were not reused.
- **Data:** pinned chenditc release `2026-11-26`, historical CSI300, 157 factors, no instrument subsampling. The evaluation contains 11,977 prediction endpoints, 11,972 finite labels, and 40 daily cross sections; five unavailable labels are retained explicitly.

| Fold | Training signals (120 sessions) | Validation signals (20 sessions) |
| --- | --- | --- |
| 0 | 2026-01-15–2026-07-16 | 2026-07-21–2026-08-17 |
| 1 | 2026-02-24–2026-08-17 | 2026-08-20–2026-09-16 |

The reserved evaluation signals are **2026-09-21–2026-11-23**. Two observed sessions are purged at each adjacent split boundary, and each selected label matures before the next segment. Evaluation begins only after the winner and seed-averaging rule are recorded in [selection_lock.json](../reports/hyperparameter_search/cpu_20261129/selection_lock.json).

### Validation selection

| Candidate | Mean daily validation Rank IC ↑ | Descriptive SD across six fits | Mean validation RMSE ↓ | Parameters per model |
| --- | ---: | ---: | ---: | ---: |
| **Trial 23: Multiscale Residual Mixer** | **0.095866** | 0.017537 | **0.024570** | 10,137 |
| Trial 8: Regime Linear MoE | 0.089262 | 0.027377 | 0.024677 | 2,210 |
| Transformer incumbent | 0.049811 | 0.014524 | 0.024832 | 30,561 |

The Mixer exceeds the control's validation Rank IC in all six matched fold/seed comparisons. Its RMSE is lower in five of the six; the selection rule remains Rank IC. These standard deviations describe the six development fits; they are not confidence intervals or independent regime samples.

### Selected recipe

| Component | Selected value |
| --- | --- |
| Architecture | Existing `multiscale_residual_mixer`, trained from scratch |
| Width / mixer blocks / lookback | 32 / 1 / 32 observed sessions |
| Inputs | 157 normalized OHLCV factors |
| Hidden 2D matrices | Muon, LR `0.0010372401839298237`, momentum `0.95`, original LR scaling |
| Remaining parameters | AdamW, LR `0.000589898886829059`, betas `(0.9, 0.98)` |
| Training loss | Huber, delta `0.25201303004629527` in training-normalized target units |
| Batch size / gradient norm limit | 256 / 2.0 |
| Dropout / weight decay | 0 / 0 |
| Schedule | Constant learning rates, no warmup |
| Budget / final-fold selected epochs | Six epochs; seeds 7/42/2026 select epochs 3/5/3 |
| Evaluation forecast | Equal-weight mean of the three raw-return forecasts |

The resolved [best_config.json](../reports/hyperparameter_search/cpu_20261129/best_config.json) also contains interface defaults. Attention-head count and cosine-schedule settings are inactive for this particular recipe. The exact optimizer parameter ownership is saved with every checkpoint. Muon owns 4,128 parameters and AdamW owns 6,009 in each selected model.

### Reserved historical evaluation

| Forecast | Mean daily Rank IC ↑ | RMSE ↓ | MAE ↓ |
| --- | ---: | ---: | ---: |
| **Selected Mixer ensemble** | **0.045013** | **0.02711612** | **0.01861142** |
| Transformer ensemble | -0.026038 | 0.02743795 | 0.01880852 |
| Zero return | undefined | 0.02715982 | 0.01866431 |

The Mixer reduces RMSE by **1.1729% versus the Transformer** and **0.1609% versus zero return** while using **66.83% fewer parameters per model**. Its daily Rank IC advantage over the control is **+0.071051**; the exploratory paired 95% date-block interval is **[+0.007534, +0.129768]**. The interval uses 5-session circular blocks and 2,000 draws over 40 dates.

This supports the selected joint recipe within this historical comparison. It does not isolate the effect of Muon from architecture, loss, learning rate, and regularization changes. The period was previously inspected elsewhere in the project, and the zero-return RMSE improvement is small. Prospective performance and costed portfolio profitability remain separate questions. The fixed five-seed campaign, model aliases, and prospective pilot were not changed.

![Screening, confirmation, and historical evaluation](assets/hpo/hpo-search.svg)

[Figure provenance](assets/hpo/hpo-search-manifest.json) · [Complete result](../reports/hyperparameter_search/cpu_20261129/result.json) · [All trial states](../reports/hyperparameter_search/cpu_20261129/trials.json) · [Confirmation fits](../reports/hyperparameter_search/cpu_20261129/confirmation.csv)

### Reproduce, load, and audit

The package retains all trial receipts, validation predictions, nine final-fold numerical checkpoints, test predictions, the selected recipe, and an environment receipt. The publisher independently reconstructs the validation ranking, reloads all checkpoints, rescores saved test predictions, and checks every file hash. Screening-seed Transformer and Mixer predictions were also reproduced byte for byte in confirmation.

```bash
# Run the documented CPU study in a new output directory.
fts hpo --provider .data/cn --config configs/hpo_cpu.json --output runs/hpo-reproduction

# Verify the published evidence without downloading market data or retraining.
python scripts/publish_hpo_evidence.py --verify reports/hyperparameter_search/cpu_20261129

# Package a newly completed study, then create its scientific figure.
python scripts/publish_hpo_evidence.py --study runs/hpo-reproduction --output runs/hpo-evidence
python scripts/plot_hpo_search.py --study runs/hpo-reproduction --output runs/hpo-figures
```

Use the recorded source commit and package versions for exact numerical reproduction. The [manual GitHub workflow](../.github/workflows/hyperparameter-search.yml) runs the bounded preset and retains complete or partial state as an Actions artifact; it does not publish model aliases. The full 240-trial GPU preset is provided for a broader experiment and **was not executed for this result**.
