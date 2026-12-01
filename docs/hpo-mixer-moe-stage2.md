# MIRA — completed Stage 2 Mixer/MoE search

**Completed 30 November 2026, 23:22 Hong Kong time.** The selected architecture
is **Regime Linear MoE + AdamW**, with three linear experts, a width-64 gate
with three hidden layers, and 10,850 parameters. Its mean validation Rank IC
is **0.085759 ± 0.030587** across two folds and five seeds. The standard
deviation describes the ten fold/seed results; it is not a confidence interval.

| Historical forecast | Test Rank IC ↑ | Test IC ↑ | RMSE ↓ | MAE ↓ | RMSE reduction vs zero ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Selected Regime Linear MoE | **0.056088** | **0.045572** | **0.02706220** | **0.01856541** | **+0.359%** |
| Retrained Transformer control | -0.022207 | -0.031760 | 0.02738991 | 0.01877219 | -0.847% |
| Zero return | Undefined | Undefined | 0.02715982 | 0.01866431 | — |

The common test period is **21 September–23 November 2026**, containing 40
trading dates and 11,972 evaluable labels from 11,977 forecasts. Each learned
forecast averages five final-fold seeds in raw-return units. The MoE's RMSE
is **1.196% lower** than its Transformer control, using **64.497% fewer
parameters per model**. Both receive twelve confirmation epochs, two folds
and five seeds; different batch sizes and optimization settings mean this is
a common-epoch comparison, not an optimizer-step-matched architecture ablation.

The paired MoE-minus-Transformer Rank IC difference is **+0.078295**, with an
exploratory 95% interval of **[+0.014962, +0.135201]** from five-session circular
blocks, 2,000 draws and seed 913. Historical reuse and search multiplicity are
not corrected by this interval.

Compared with the original 24-trial Mixer's forecast on the same endpoints,
the new MoE has a **+0.011075** Rank IC point difference and **0.199% lower
RMSE**. That direct paired interval is **[−0.003017, +0.022951]**, which includes
zero. Confirmation budgets changed from six epochs/three seeds to twelve
epochs/five seeds. Superiority over the original Mixer is therefore unresolved.

The run reached **48 terminal trial states: 13 COMPLETE, 35 PRUNED, 0 FAILED**.
All three shortlisted noncontrol candidates were MoEs. Some trials were marked
pruned at the full nine-epoch resource, so neither terminal status nor the
number of COMPLETE trials alone describes total computation. The study then
completed **40 confirmation fits** and retained **20 final-fold checkpoints**.

[Expanded result tables](results-overview.md) ·
[Complete immutable evidence](../reports/hyperparameter_search/stage2_20261130/MODEL_CARD.md) ·
[Exact selected settings](../reports/hyperparameter_search/stage2_20261130/best_config.json) ·
[Original manifest](../reports/hyperparameter_search/stage2_20261130/manifest.json) ·
[Separate comparison audit](../reports/hyperparameter_search/stage2_comparison_audit.json) ·
[Original Actions run](https://github.com/BenjiKCF/MIRA/actions/runs/46423173614) ·
[Proposed Stage 3 search](architecture-search-stage3.md)

## Registered design and reproduction

Independent exploratory follow-up to the [24-trial CPU study](../reports/hyperparameter_search/cpu_20261129/MODEL_CARD.md). The data release, target, training/validation/test lengths, fold count and reserved evaluation dates are unchanged. No new market-data vintage, live predictions, order routing or model promotion. The earlier winner and the registered prospective pilot remain untouched.

The [preset](../configs/hpo_mixer_moe_stage2.json) requests up to 48 terminal screening trials (including failures/prunes), ASHA at 3/9 epochs, up to 3 new shortlisted candidates plus the existing Transformer control, two chronological folds and five seeds with 12 confirmation epochs. The screening timeout is 90 minutes, not an end-to-end time guarantee. Candidate widths 16/32/64, depths 1/2/3, lookbacks 16/32/64, batch sizes 128/256/512. The existing conditional search covers AdamW, RAdam, Muon+AdamW, MSE/Huber/IC, regularization, learning rates and schedules.

The exact prior Mixer recipe remains a published reference, not an automatically enqueued matched-budget control in this runner. A new winner is selected only by validation Rank IC. A direct matched-budget comparison with the prior Mixer and optimizer/loss ablations are separate experiments; do not infer causal benefit from a joint search. The reused historical evaluation is exploratory, not fresh evidence of profitability.

Run using the existing pinned local provider:
```bash
fts hpo --provider .data/cn --config configs/hpo_mixer_moe_stage2.json --output runs/hpo-mixer-moe-stage2
```

The dedicated [workflow](../.github/workflows/hpo-focused-mixer.yml) tests the search, retrieves the same pinned archive, registers a distinct study, and retains evidence. The retained result above was verified against all 263 manifested files, 40 validation forecasts and 20 reconstructed neural checkpoints before publication. The original provider, source, protocol and selection-lock identities remain in the evidence package.

```bash
python scripts/publish_hpo_evidence.py --verify reports/hyperparameter_search/stage2_20261130
python scripts/compare_hpo_forecasts.py \
  --left reports/hyperparameter_search/cpu_20261129 \
  --right reports/hyperparameter_search/stage2_20261130 \
  --output /tmp/mira-stage2-comparison.json
```

Use the registered core package versions in `protocol.json` for exact
reconstruction. Verification and report generation use retained evidence and
do not rerun the search.
