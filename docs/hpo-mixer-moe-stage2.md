# Focused Mixer/MoE HPO — stage 2

Independent exploratory follow-up to the [24-trial CPU study](../reports/hyperparameter_search/cpu_20261129/MODEL_CARD.md). The data release, target, training/validation/test lengths, fold count and reserved evaluation dates are unchanged. No new market-data vintage, live predictions, order routing or model promotion. The earlier winner and the registered prospective pilot remain untouched.

The [preset](../configs/hpo_mixer_moe_stage2.json) requests up to 48 terminal screening trials (including failures/prunes), ASHA at 3/9 epochs, up to 3 new shortlisted candidates plus the existing Transformer control, two chronological folds and five seeds with 12 confirmation epochs. The screening timeout is 90 minutes, not an end-to-end time guarantee. Candidate widths 16/32/64, depths 1/2/3, lookbacks 16/32/64, batch sizes 128/256/512. The existing conditional search covers AdamW, RAdam, Muon+AdamW, MSE/Huber/IC, regularization, learning rates and schedules.

The exact prior Mixer recipe remains a published reference, not an automatically enqueued matched-budget control in this runner. A new winner is selected only by validation Rank IC. A direct matched-budget comparison with the prior Mixer and optimizer/loss ablations are separate experiments; do not infer causal benefit from a joint search. The reused historical evaluation is exploratory, not fresh evidence of profitability.

Run using the existing pinned local provider:
```bash
fts hpo --provider .data/cn --config configs/hpo_mixer_moe_stage2.json --output runs/hpo-mixer-moe-stage2
```

The dedicated [workflow](../.github/workflows/hpo-focused-mixer.yml) tests the search, retrieves the same pinned archive (not latest), registers a distinct study, and retains evidence. Report actual completed/pruned/failed trial counts, confirmation fits, selected configuration, parameter count, Rank IC, RMSE, and uncertainty only after inspecting artifacts. No result is claimed by adding this preset.
