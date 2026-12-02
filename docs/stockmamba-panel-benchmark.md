# StockMamba-inspired and MIRA-R: five-day panel comparison

[StockMamba, Zhang (2026)](https://doi.org/10.3390/math14111859) reports CSI300 IC 0.065 and Rank IC 0.069 on a five-day target, using 158 stock and 63 index-context features. The author provides source upon reasonable request; no official public implementation was verified. [MASTER (AAAI 2024)](https://github.com/SJTU-DMTai/MASTER) does publish core code and describes its 63 index features, but its supplied historical data have a documented validation filtering issue and a different data vintage. We do not download its data or claim an official reproduction.

The independent [panel implementation](../src/financial_ts/architectures/panel_regime.py) uses a compact pure-PyTorch SSD-style diagonal recurrence, time-varying feature gates, temporal and cross-stock attention, attention pooling and a local U-shaped rank-position objective. MIRA-R adds multiscale linear shortcuts and three gated experts. Context consists of current decision-universe factor means and dispersions across the observed lookback, not the paper's 63 index descriptors. Width 32, 4 temporal heads, 2 stock heads, state dimension 8, temperature 1, eight observed sessions. The scan is causal; attention only sees the observed window. The paper has width 256 and different data/label normalization, so its numbers are external references only.

## Preregistered initial study

[Exact configuration](../configs/panel_five_day.json): frozen chenditc release 2026-11-26, 157 factors (VWAP omitted), historical CSI300, two chronological validation folds, 120 training / 20 validation / 40 test sessions, three seeds, six epochs, AdamW LR 0.0013, weight decay 1e-5, gradient clip 1. Five-day close-to-close return from t+1 to t+6; reuse the conservative eleven-session Part 4 purge. All arms see identical full-date feature panels; missing labels only mask the training loss/metrics. Seven arms (42 fits): multiscale linear, Mixer, Regime Linear MoE, static market gate, SSD-inspired with MSE and rank objective, MIRA-R. Validation checkpoint selection and final ranking use Rank IC; all declared test rows are published, never used to rerank. The static comparator differs in scan capacity as well as dynamics. The MSE-versus-rank pair is the more controlled objective ablation.

Run with the existing provider and new output directory:

```bash
python scripts/run_panel_five_day.py --provider .data/cn --config configs/panel_five_day.json --output runs/panel-five-day
python scripts/run_panel_five_day.py --output runs/panel-five-day --verify
```

The runner writes protocol, full per-fit weights/receipts, validation-only selection, per-stock test predictions, daily metrics, paired date-block comparisons against MoE and a SHA-256 manifest. Verification independently reconstructs the test scores and roster. This is an exploratory reused historical interval, not proof of profitability, a full Alpha158 reproduction or a fresh holdout.

## External vs current local evidence

| Result | IC | Rank IC | Parameters | Scope |
| --- | ---: | ---: | ---: | --- |
| StockMamba (author reported) | 0.065 | 0.069 | 1.63M (reported) | Alpha158 + 63 context, five-day, 2020–2022 |
| MIRA H2 Regime Linear MoE | 0.045572 | 0.056088 | 10,850 | 157 factors, one-day, 2026 |
| MIRA H1 Mixer | 0.030474 | 0.045013 | 10,137 | 157 factors, one-day, 2026 |
| Local five-day comparison | — | — | — | Execution pending; no fabricated results |

Next: qualify full Alpha158/VWAP and source index histories; reproduce upstream MASTER, TRA and DoubleEnsemble where input/licensing permits; use matched folds and targets, then search expert count, context width, lookback, rank weight, temperature and training history. Retain economic evaluation separately with a costed Qlib portfolio policy and explicit overlapping-horizon position rules.

## Input-qualification follow-up

The read-only [coverage audit](../scripts/qualify_alpha158_context.py) verifies the exact H2 provider fingerprint, derives the upstream Qlib Alpha158 expression field requirements, and counts native finite values on the historical CSI300 membership/close roster over the five-day study span. It checks actual CSI300/CSI500/CSI800 index binaries (SH000300/SH000905/SH000906), not constituent-derived synthetic indices. No daily update, external data, or imputed VWAP. Coverage alone cannot certify economic units or the paper's exact 63 descriptors; the full reproduction remains gated on those checks. The earlier workflow failed in matched controls before panel training; the Docker image artifact and failed logs remain available at [run 46636873140](https://github.com/BenjiKCF/MIRA/actions/runs/46636873140). The corrected run keeps the seven-arm scientific configuration unchanged.

## Recovered numerical evidence

See the [independently recovered five-day result](panel-five-day-recovered.md) and [compact audit](../reports/panel-five-day/recovered-46643405097.json). All 42 validation fits and seven forecast sets were retained; the original workflow stage did not finalize its result/manifest. No official StockMamba reproduction or prospective claim.
