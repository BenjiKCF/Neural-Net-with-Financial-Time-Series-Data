# MIRA — proposed Stage 3 architecture search

**Status: research proposal, prepared 1 December 2026; not launched.**
The completed [Stage 2 search](hpo-mixer-moe-stage2.md) and
[Part 4 comparison](results-overview.md) motivate this plan. New architecture
options below require an independent study implementation and registration;
they are not additional options silently accepted by the existing HPO CLI.

## What the evidence changes

Stage 2 selected a **Regime Linear MoE with AdamW**, with 10,850 parameters,
validation Rank IC **0.085759 ± 0.030587** across two folds and five seeds,
and historical test Rank IC **0.056088**. All three noncontrol finalists were
MoEs. Its test Rank IC exceeds the earlier Mixer's 0.045013 point estimate,
but the paired historical difference has a 95% interval of
**[−0.003017, +0.022951]**. The earlier and later searches also used different
confirmation budgets. This supports prioritizing MoE research without treating
the architectural advantage as established.

Part 4 supplies a different controlled comparison: all seven reported primary
ablation intervals include zero. Ranking weight 0.3 has the highest test Rank
IC, while the validation-selected recipe is the matched AdamW Mixer. A broader
search should use those findings as hypotheses and continue to select on
validation. Sources: [Stage 2 result](../reports/hyperparameter_search/stage2_20261130/result.json),
[cross-study comparison](../reports/hyperparameter_search/stage2_comparison_audit.json),
[Part 4 result](../reports/part4/full_20261130/result.json).

## 1. Add stronger controls and inspect the mechanisms

The current Mixer has a direct linear prediction from four trailing summaries
of 157 features: **628 weights plus one bias**, before its neural residual is
added. A standalone 629-parameter multiscale linear model is therefore a
necessary control. Fit it with the same normalization, date panels, loss,
selection rule and update budget as the neural candidates. A separate ridge
version can test shrinkage; record its solver and regularization selection
instead of describing it as optimizer-matched.

The [current Mixer implementation](../src/financial_ts/architectures/financial.py)
initializes the forecast residual, temporal-update and feature-update gains at
`sigmoid(-2)`, approximately **0.1192**. Both forecast heads start at zero.
The residual backbone initially receives no forecast gradient through its
zero-valued readout; it receives gradients after the readout changes. This
makes branch contribution an informative diagnostic before increasing depth.

For each validation date, retain the RMS and cross-sectional standard deviation
of both branch forecasts, their correlation, the full prediction, and the
prediction after removing either branch. Also retrain linear-only and
nonlinear-only variants. Inference removal measures dependence of a fitted
model; retraining measures what an independently optimized branch can achieve.
Head-weight norms alone cannot establish the fraction of a forecast supplied
by a branch because the activation distributions differ.

For MoE, retain expert forecast correlations and dispersion, mean utilization,
per-stock routing entropy and effective expert count. Compare one expert,
uniform routing and learned routing. Expert labels should remain numerical
until their behavior supports an economic interpretation.

## 2. Prioritized architecture families

These are bounded local adaptations. Paper mechanisms motivate the experiments;
their results on other data do not establish improvements on MIRA.

| Priority | Family | Proposed dimensions | Required comparison |
| --- | --- | --- | --- |
| 1 | Regime Linear MoE | Experts `{1,2,3,4}`; gate width `{8,16,32,64}`; gate depth `{1,2,3}`; routing temperature `{0.5,1,2}`; utilization penalty `{0,0.001,0.01}` | Single expert, uniform gate, learned gate, exact Stage 2 reference recipe |
| 2 | Mixer with controlled branch strength | Width `{16,32,64}`; unique blocks `{1,2}`; initial residual gain `{0.12,0.5,0.88}`; fixed gain `1`; loops `{1,2,3}` only after branch diagnostics | Linear-only, nonlinear-only and full model; compare a loop with an equally deep untied model |
| 3 | Patch MLP and compact patch Transformer | Lookback `{32,64}`; patch length `{4,8}`; stride equal to a patch or half a patch; width `{16,32}`; blocks `{1,2}`; attention heads `2` | Same patch representation with MLP mixing versus attention; unpatched temporal control |
| 4 | Mixer with causal market context | Context off/on; context bottleneck `{8,16,32}`; pooled contemporaneous factor mean and dispersion; later `{2,4}` learned market tokens | Same temporal encoder, loss and complete-date panel with context disabled |
| 5 | Decomposed multiscale Mixer | Two or three resolutions using factors `{1,2,4}`; trailing smoothers `{4,8,16}`; width `{16,32}`; blocks `{1,2}` | Same parameter band with and without separate slow/fast pathways |

Report separate **under-5,000** and **5,000–30,000 parameter** bands so compact
MoEs and linear controls remain eligible, while retaining the 30,561-parameter
Transformer reference. Declare any larger capacity controls before selection.
Equal width does not imply equal capacity. Include the exact Stage
2 gate of width 64 and three hidden layers as a fixed reference; it must not
disappear when exploring smaller gates. In the current Regime Linear MoE,
`num_layers` controls gate depth and the expert count is fixed at three. Making
expert count and routing temperature searchable needs a new implementation.

The patch comparator is motivated by [TSMixer](https://arxiv.org/abs/2303.06053)
and [PatchTST](https://arxiv.org/abs/2211.14730). Alpha157 contains heterogeneous
factors, so channel-independent processing should be an explicit comparison,
not an assumption that all factors have interchangeable meaning.
[StockMixer](https://github.com/SJTU-DMTai/StockMixer) and
[MASTER](https://github.com/SJTU-DMTai/MASTER) motivate the market-context
comparison. [TimeMixer](https://proceedings.iclr.cc/paper_files/paper/2024/hash/a7ac8a21e5a27e7ab31a5f42a0117bdb-Abstract-Conference.html)
motivates decomposition across resolutions; call the local components
slow/fast factors unless economic seasonality is established. The
[LTSF-Linear study](https://arxiv.org/abs/2205.13504) reinforces the need for
explicit simple controls on a different forecasting task.

A [Temporal Routing Adaptor](https://arxiv.org/abs/2106.12950) comparison is a
later option after ordinary gates demonstrate meaningful expert diversity.
Its optimal-transport assignments and historical-error inputs add separate
training and timing questions. Larger state-space models and foundation-model
pretraining should likewise follow a demonstrated need for longer histories
or more transferable representations.

## 3. Test training history before expanding the grid

The current studies train on 120 sessions. Compare the selected MoE and the
multiscale linear control on longer histories, using the same validation dates.
With one usable complete date per optimizer update:

| Training sessions | Epochs | Planned optimizer updates per fit |
| ---: | ---: | ---: |
| 120 | 12 | 1,440 |
| 240 | 6 | 1,440 |
| 480 | 3 | 1,440 |

Use a constant schedule for this pilot, identical seeds and label rules, and
preprocessing fitted only on the corresponding training span. If a date is
unusable, record it and enforce the declared update budget explicitly rather
than assuming the arithmetic still holds. Assess checkpoints every **120
optimizer updates**, giving all three histories the same twelve validation
selection opportunities. Epoch-based assessment would give the histories
different numbers of opportunities and confound this comparison.
This tests historical coverage at
equal update counts. Observation reuse and training-distribution age
intentionally differ. A later equal-epoch comparison would answer a different
question and consume more compute.

All histories come from the existing **26 November 2026** provider. Verify the
required history and dynamic membership in that archive before registering
the earliest fold. The pilot can use development folds to choose history
length, but that choice must be frozen before confirmation.

## 4. A bounded campaign: 198 fits, plus a separate horizon study

| Stage | Allocation | Maximum fits |
| --- | --- | ---: |
| Training-window pilot | 2 models × 3 histories × 2 development folds × seed 42 | 12 |
| Architecture and objective screen | 48 configurations × 2 development folds × seed 42; 6 epochs per fit | 96 |
| Confirmation | Top 2 new configurations + 4 fixed controls; 3 chronological validation folds × 5 seeds | 90 |
| **Core campaign** | Pilot + screening + confirmation | **198** |
| Separate horizon experiment | 1 selected architecture × 4 recipes × 3 folds × 3 seeds | **36** |

The four fixed confirmation controls are the Stage 2 MoE, the Part 4
validation-selected AdamW Mixer, the multiscale linear model and the existing
Transformer. Retrain all under the new study's declared batching, dates and
update budget, retaining the architecture and active optimizer/loss settings
of each reference. Document any adapter changes. These will be new fits;
previously archived metrics are not substitutes for those controls.
Because those references retain different optimizer/loss settings, their
confirmation comparison evaluates complete recipes. Isolated mechanism
comparisons must additionally hold the optimizer, loss, initialization rule
and checkpoint cadence fixed.

Allocate the 48 screening configurations as **16 MoE, 8 branch-controlled
Mixer, 4 patch, 4 market-context, 4 decomposed Mixer, and 12 objective variants**.
The first 36 use a fixed regression objective to compare architectures. The
last 12 evaluate the top two architectures on validation with ranking weights
`{0,0.1,0.3}` and Huber deltas `{0.25,0.75}`. Keep ranking temperature at `1`
initially; record the gradient norms of each term. This is a conditional screen,
not an exhaustive factorial search. Reserve each family's allocation so one
early winner cannot consume the entire study.

For confirmation, use seeds **7, 42, 101, 913 and 2026**. Set the update budget
before fitting: a starting proposal is **2,880 complete-date updates per fit**,
with checkpoints assessed only on the declared validation segment. Record the
equivalent epochs, actual updates, examples and dates seen. The same number
of updates does not imply the same elapsed time or total arithmetic.

The current scalar HPO runner screens on its last validation fold and accepts
a smaller fixed configuration schema. This proposed two-fold, family-balanced
screen and additional controls require a **new study path**. Do not label this
plan as an executable preset or append unsupported dimensions to the old
configuration. The fit budget is not a wall-time promise: measure throughput
on one fixed runner class, set and retain an explicit compute limit before the
full run, and preserve partial/failing/pruned receipts.

## 5. Resolve the multi-horizon question directly

Part 4's joint Mixer has promising five- and ten-day historical metrics, but
does not include matched standalone five- and ten-day models. The 36-fit
follow-up compares standalone 1-day, 5-day and 10-day models with a joint
1/5/10-day model, using three folds and seeds **7, 42 and 2026**.

Use the same feature endpoints and evaluation dates, horizon-specific
train-only target scaling, and the **11-session purge** required by the
largest target endpoint. Mask labels by horizon without removing stocks from
feature context. Declare the primary horizon for every checkpoint decision;
in the core comparison use each standalone model's horizon and a
predeclared equal-weight mean validation Rank IC for the joint model. Report
this selection difference. A stricter sensitivity analysis can select all
models using a common declared criterion when one exists.

Use equal weights `(1,1,1)` for the joint model in this 36-fit budget. A separate
`(0.6,0.2,0.2)` variant would add **9 fits**, bringing the horizon study to
45; do not add it after inspecting test outcomes. Give each horizon a separate
results table with its own zero-return baseline and paired daily comparisons.
Higher Rank IC at a longer horizon does not by itself establish a benefit
from joint learning.

The existing [Part 4 trainer](../src/financial_ts/part4_training.py) requires a
one-day primary head. A separate primary-horizon contract and runner are needed
for the standalone controls; preserve the original Part 4 schema and source.

## 6. Batching, selection and the definition of a better result

Reuse [DailyPanel](../src/financial_ts/cross_sectional.py) and the
[cross-stock encoder contracts](../src/financial_ts/architectures/cross_stock.py)
for any market-context model. Construct context from **all feature-available
eligible stocks on that date**, then apply label masks to the loss or metrics.
Use complete-date prediction, or compute context once before chunking. A
model must not receive a different market panel because a target is missing
or an inference batch size changed. The official MASTER repository documents
this exact validation/preprocessing concern.

Before fitting, register provider fingerprints, actual observed-session
boundaries, feature/label availability, training spans, preprocessing, candidate
families, objective, checkpoint criterion, compute limits and the ranking rule.
Use nonoverlapping validation periods and purges derived from target maturity.
The default proposed ranking rule is mean daily validation Rank IC, equally
weighted across folds and seeds; break exact ties by fewer parameters and then
stable candidate ID. Report fold and seed dispersion separately, the worst
fold, positive-fold fraction and the paired differences from every fixed
control. A consistency threshold must be written down before results exist.

Report the following together:

| Evidence | Required output |
| --- | --- |
| Forecast quality | Daily Rank IC, daily Pearson IC, RMSE, MAE, RMSE reduction and squared-error skill relative to zero return |
| Stability | Per-fold means, seed dispersion, per-date outcomes, positive-fold fraction, worst fold, paired uncertainty |
| Mechanism | Linear/residual forecast contribution, routing entropy and utilization, expert disagreement, loss-term gradient norms |
| Resources | Parameters, optimizer steps, dates/examples seen, measured latency and memory on the same hardware |
| Reproducibility | Protocol, source and data identity, checkpoints, fit receipts, predictions, trial states and content hashes |

For paired uncertainty, resample dates in contiguous blocks and account for
overlapping horizon labels; retain the original block specification and a
predeclared sensitivity analysis. Disclose the number of candidates tried and
any multiplicity adjustment. Do not use repeated seeds as independent market
observations, or rank models on a test period and then call the winner
validation-selected.

The 2026 historical intervals have already been inspected. Reusing them can
produce useful exploratory comparisons, but cannot create a fresh holdout.
Any later untouched historical or prospective confirmation needs its own
availability audit and locked protocol. A higher point estimate becomes a
stronger research result when the gain survives matched controls, multiple
chronological periods and uncertainty analysis. Trading profitability remains
a separate question requiring a costed execution policy suited to the target
horizon.
