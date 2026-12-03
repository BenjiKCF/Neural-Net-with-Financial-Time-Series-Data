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

The paper reports IC **0.065**, Rank IC **0.069** and **1.63M parameters** for its five-day CSI300 experiment, with 158 stock factors plus 63 index features and a Q3 2020–Q4 2022 test period. These are external reference values, not a matched comparison with MIRA's smaller models and 2026 data. [Published protocol and results](https://doi.org/10.3390/math14111859).

The table below compares all seven local arms on the same five-day target, 157-factor panels and frozen provider. Validation averages two chronological folds × three seeds; the historical test covers **9 September–11 November 2026**, with 40 dates and 11,948 observed labels. Values come from the [recovered audit](../reports/panel-five-day/recovered-46643405097.json), which verified all 42 validation fits and retained all seven forecast sets. The original workflow stage failed before finalizing its result/manifest; the numerical evidence was subsequently recovered and audited.

| Local model / origin | Params | Validation Rank IC | Test IC | Test Rank IC | Test RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| MIRA-R (ours; validation-selected) | 61,928 | 0.093451 | -0.038107 | -0.019212 | 0.060733 |
| MIRA Multiscale Residual Mixer (ours) | 10,137 | 0.091986 | -0.016857 | 0.005627 | 0.059295 |
| MIRA Regime Linear MoE (ours) | 10,850 | 0.091446 | -0.016957 | 0.005488 | 0.059269 |
| Static market gate (local control) | 38,526 | 0.086074 | -0.134625 | -0.077748 | 0.062330 |
| Multiscale linear (local control) | 629 | 0.077793 | -0.029278 | -0.004417 | 0.059554 |
| StockMamba-inspired rank | 61,038 | 0.060161 | -0.020989 | -0.015774 | 0.058827 |
| StockMamba-inspired MSE | 61,038 | 0.038923 | -0.125929 | -0.088704 | 0.059065 |
| Zero return | 0 | — | — | — | 0.058355 |

MIRA-R led validation by **+0.033289 Rank IC** over the StockMamba-inspired rank arm, but its historical test Rank IC was lower by **-0.003438**. Mixer and MoE had higher historical test Rank IC than the two StockMamba-inspired arms; this does not change the validation selection. Every learned arm had worse test RMSE than zero return. These comparisons describe local compact implementations, not a reproduction of the paper's published results or evidence of prospective performance. The separate [five-seed MIRA-R search](mira-r-validation-search.md) has a different confirmation budget and is reported separately.

Next: qualify full Alpha158/VWAP and source index histories; reproduce upstream MASTER, TRA and DoubleEnsemble where input/licensing permits; use matched folds and targets, then search expert count, context width, lookback, rank weight, temperature and training history. Retain economic evaluation separately with a costed Qlib portfolio policy and explicit overlapping-horizon position rules.

## Input-qualification follow-up

The read-only [coverage audit](../scripts/qualify_alpha158_context.py) verifies the exact H2 provider fingerprint, derives the upstream Qlib Alpha158 expression field requirements, and counts native finite values on the historical CSI300 membership/close roster over the five-day study span. It checks actual CSI300/CSI500/CSI800 index binaries (SH000300/SH000905/SH000906), not constituent-derived synthetic indices. No daily update, external data, or imputed VWAP. Coverage alone cannot certify economic units or the paper's exact 63 descriptors; the full reproduction remains gated on those checks. The earlier workflow failed in matched controls before panel training; the Docker image artifact and failed logs remain available at [run 46636873140](https://github.com/BenjiKCF/MIRA/actions/runs/46636873140). The corrected run keeps the seven-arm scientific configuration unchanged.

## Recovered numerical evidence

See the [independently recovered five-day result](panel-five-day-recovered.md) and [compact audit](../reports/panel-five-day/recovered-46643405097.json). All 42 validation fits and seven forecast sets were retained; the original workflow stage did not finalize its result/manifest. No official StockMamba reproduction or prospective claim.
