# Validation-selected financial forecasting model

Selected candidate: **reference_initial_mixer** (`multiscale_residual_mixer`). Selection maximizes mean daily validation RankIC across the registered folds and seeds. The incumbent remains eligible to win. Test performance never changes this selection.

This is a bounded, exploratory historical search. The reserved interval was already used in earlier project research; it is not a pristine or prospective confirmation. These forecast metrics do not establish portfolio profitability.

## Evidence

| Forecast | Test daily RankIC | Test RMSE |
| --- | ---: | ---: |
| reference_initial_mixer | 0.033131 | 0.02715333 |
| incumbent | -0.022207 | 0.02738991 |
| reference_stage2_moe | 0.056088 | 0.02706220 |
| zero_return | undefined | 0.02715982 |

Test signals: **2026-09-21–2026-11-23**. The selected forecast averages seeds [7, 42, 101, 913, 2026] from the final validation fold, in raw-return units. See [result.json](result.json) for the paired date-block uncertainty interval and complete metrics.

## Model and training recipe

Width 32, depth 1, lookback 32 sessions; weight decay 0, loss `huber`, schedule `constant`. Huber delta is 0.25201303 on train-standardized targets. The complete resolved recipe is [best_config.json](best_config.json).

Muon handles eligible hidden matrices with learning rate 0.0010372402, momentum 0.95, and LR adjustment `original scaling`. AdamW handles the remaining parameters with learning rate 0.00058989889 and betas (0.9, 0.98).

| Fold | Training signals | Validation signals |
| --- | --- | --- |
| fold-0 | 2026-01-15–2026-07-16 | 2026-07-21–2026-08-17 |
| fold-1 | 2026-02-24–2026-08-17 | 2026-08-20–2026-09-16 |

Target: `Ref($close, -2) / Ref($close, -1) - 1`. Two observed sessions are purged at each split boundary. Train-only robust feature normalization and train-only target scaling are fitted separately for each fold. Inputs are the existing 157 OHLCV factors over historical CSI300 membership intervals.

## Reproduce and verify

```bash
python -m pip install -e ".[search]"
fts download-chenditc --provider .data/cn --release 2026-11-26
fts hpo --provider .data/cn --config PATH/TO/search_config.json --output runs/hpo-reproduction
python scripts/publish_hpo_evidence.py --verify PATH/TO/THIS/DIRECTORY
```

Use the recorded source commit and package versions in [protocol.json](protocol.json) for exact reproduction. The source hash map identifies every research module. Full study reconstruction needs the pinned provider; it is not copied here.

[environment.json](environment.json) records the publication-time Python version and every installed distribution name/version, without local paths. Its six core packages are verified to match the training protocol. The full mapping is a publication-environment receipt, not an independently attested training lockfile.

Each final-fold checkpoint is a numerical `weights.npz` plus JSON metadata under `confirmation/<candidate>/<fold>/seed-<seed>/checkpoint/`. Load with `TrainedCandidate.load(path)`. Its `predict` method expects a Qlib dataset prepared with the same fold's fitted normalization and configured sequence length; the weight file alone does not preprocess raw market prices.

## Limits and scope

The source is a revised historical dataset, not certified publication-time snapshots. Repeated seeds measure training variation; the chronological folds add a limited regime check. Validation has been used for selection, and the date-block interval is exploratory. No live order, model alias, frozen five-seed study or prospective pilot was changed. Unsuccessful and pruned trial receipts are retained.

[Integrity and numerical audit](audit.json) · [All trial states](trials.json) · [Validation confirmation](confirmation.csv) · [File checksums](manifest.json)
