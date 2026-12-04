# Frozen Mixer and compact MoE across time

This study carries forward the two strongest B1 common-grid recipes without a
new architecture or hyperparameter search. The source is the completed
[120-fit B1 comparison](../reports/balanced_family/20261203/RESULTS.md), identity
`c4597e0bcd4348f9999fcc233af39443fc708e6ae4131117e904513f5d21ebec`.
Mixer won its registered ranking; the compact MoE was close and led on one fold.

| Fixed recipe | Parameters | Optimizer / objective | Historical context |
| --- | ---: | --- | ---: |
| MIRA Multiscale Residual Mixer | 10,137 | AdamW / Huber | 32 sessions |
| MIRA Regime Linear MoE | 2,210 | AdamW / Huber | 32 sessions |

Every resolved setting comes from the B1 common-grid `adamw_huber` configuration.
The loader checks the complete recipe against its retained source and checks
the implemented parameter counts. The larger 10,850-parameter H2 MoE is a
different recipe and is not substituted here.

## Registered chronological design

The [registration](../configs/temporal_generalization.json) uses the frozen
26 November 2026 chenditc provider and historical CSI300 membership. Each test
window consists of the first 60 **observed provider sessions** on or after
1 January in 2019, 2021, 2023 and 2025. It uses the preceding 120 training
sessions and 20 validation sessions, with two observed-session purges between
training and validation and between validation and test. Sixty-four extra
sessions provide feature warmup. The resolved dates and complete signal,
execution and label-availability calendar are saved before fitting.

The target remains raw `close[t+2] / close[t+1] - 1`. The last training label is
available before the first validation feature date; the last label used for
checkpoint selection is available before the first test feature date.
Features use MIRA's established 157-factor OHLCV handler, train-fitted robust
normalization, and missing-history masks. Target normalization is fitted on
training targets only, and predictions are converted back to raw return units.

Each model/window runs the five existing seeds `[7, 42, 101, 913, 2026]` for
exactly 12 epochs: **40 fits in total**. Each seed's maximum daily validation
Rank IC selects its checkpoint; an exact tie keeps the earliest epoch. The
runner saves all five checkpoints and their hashes in `selection_lock.json`
before constructing the test handler. Test forecasting uses those immutable
checkpoints. The reported ensemble is the equal average of all five predictions;
seed selection and weighting do not use test outcomes.

These earlier windows are **retrospective historical transfer tests**. The
architecture and recipe were chosen in 2026. Chronological fitting inside each
window prevents direct future-label leakage, but it does not turn a recipe
selected later into a historically available strategy. The provider's retained
historical membership is also not a guarantee that all data revisions were
available contemporaneously.

## Execute and resume

Use the already installed provider; this runner does not download or refresh it.

```bash
python scripts/run_temporal_generalization.py --validate-config
python scripts/run_temporal_generalization.py \
  --provider .data/cn --output runs/temporal_generalization_20261204 \
  --register-only
python scripts/run_temporal_generalization.py \
  --provider .data/cn --output runs/temporal_generalization_20261204 \
  --fold 2019 --model mixer
python scripts/run_temporal_generalization.py \
  --provider .data/cn --output runs/temporal_generalization_20261204 \
  --fold 2019 --model moe
```

Repeat for 2021, 2023 and 2025, or omit both selectors to run all cells
sequentially. Different cells can run in separate processes; Qlib provider state
must not be shared between simultaneous tasks in one Python process. Two
processes with two CPU threads each are a practical starting budget. Each
cell has an execution lock. Completed fits are verified and reused; incomplete
attempts are preserved under `interrupted` before retry. A source, provider,
recipe, package or date change requires a new study output directory.

After all eight cells finish:

```bash
python scripts/run_temporal_generalization.py \
  --output runs/temporal_generalization_20261204 --aggregate
python scripts/run_temporal_generalization.py \
  --output runs/temporal_generalization_20261204 --verify
```

Aggregation requires the entire registered roster. It checks hashes, numerical
checkpoint metadata, validation selection, retained raw labels, seed forecast
averaging and recalculated metrics. It writes one eight-row forecasting table,
per-window paired date-block intervals for Mixer minus MoE Rank IC, and a
machine-readable result. The intervals are exploratory and are not corrected
for the earlier research that selected these recipes. The artifact audit does
not rerun feature inference; its receipt states that limit.

## Forecasts for the RL stock-selection experiment

Each `<output>/<year>/<model>/` directory contains:

- `test_predictions.csv.gz`: `datetime`, `instrument`, raw `score`, raw `label`.
- `prediction_provenance.json`: the maximum training-label and checkpoint-
  selection-label availability dates, frozen-policy role, prediction checksum,
  and selection-lock checksum.
- `test_signal_clock.csv`: the signal date, next-session execution date and
  two-session label-availability date. Do not pre-shift signals passed to Qlib;
  its stock-selection strategy already looks back one session.
- `validation_predictions.csv.gz`: retained forecaster validation evidence.
  These predictions are **not eligible for policy training**, because their
  labels were used to choose the forecaster's epoch.
- Per-seed numerical checkpoints, full epoch histories, validation and test
  predictions, and daily information coefficients.

The four forecast windows have fixed downstream policy roles:

| Forecast window | RL role |
| --- | --- |
| 2019 | Policy training, episode 1 |
| 2021 | Policy training, episode 2 |
| 2023 | Policy validation and checkpoint selection |
| 2025 | Final historical policy test |

All predictions used to train or evaluate the policy come from forecasters whose
training **and checkpoint selection** ended before the respective prediction
window. Reset holdings, cash and any policy state between noncontiguous year
episodes. Keep all five predictor seeds in the fixed ensemble. Choose policy
checkpoints only on 2023; freeze the policy before evaluating 2025.

Forecast labels measure an aligned future stock return; they do not by
themselves establish portfolio profit. A policy's reward and held-out replay
must account separately for holdings, cash, transaction fees, execution timing
and trading constraints. The strategy runner must distinguish any simplified
training simulator from the official Qlib execution replay. Undefined labels
remain missing; do not quietly select a tradable stock universe using future
label availability.

## Relationship to the direct official Qlib baseline

The direct official LightGBM–Alpha158 plus TopkDropout run is a separate control.
Its canonical 2008–2020 dates and full Alpha158 recipe differ from this
157-factor, four-window experiment. A matched-period official-implementation
control can be reported alongside these rows if its different feature/model
contract is explicit. A canonical long-period baseline score must not be ranked
against these short-window scores as if the test dates were identical.

No temporal fit is claimed complete merely because this registration or runner
exists. Completion requires the saved, verified 40-fit result.
