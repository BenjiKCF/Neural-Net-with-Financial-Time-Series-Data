## Five-day panel benchmark — independently recovered evidence

**42/42 validation fits and all seven historical test forecast sets recovered and independently checked; the original workflow stage failed before producing its final result JSON/manifest.** This is recovery of saved predictions, not a clean end-to-end workflow pass. MIRA-R won validation (0.093451 Rank IC) but underperformed the fixed MoE on the reused test (−0.019212 vs +0.005488; difference −0.024700, exploratory 95% interval [−0.043139, −0.005031]). Mixer has the highest observed test Rank IC, but selection remains MIRA-R. No learned arm beats zero-return RMSE.

| Model | Params | Validation Rank IC ± SD | Test IC | Test Rank IC | Test RMSE | Test MAE | Δ Rank IC vs MoE (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MIRA-R (validation-selected) | 61,928 | 0.093451 ± 0.080396 | -0.038107 | -0.019212 | 0.060733 | 0.042969 | -0.024700 [-0.043139, -0.005031] |
| Multiscale Residual Mixer | 10,137 | 0.091986 ± 0.103488 | -0.016857 | 0.005627 | 0.059295 | 0.042056 | 0.000139 [-0.001590, 0.001869] |
| Regime Linear MoE | 10,850 | 0.091446 ± 0.102950 | -0.016957 | 0.005488 | 0.059269 | 0.042037 | Reference |
| Static gate | 38,526 | 0.086074 ± 0.109200 | -0.134625 | -0.077748 | 0.062330 | 0.043766 | -0.083236 [-0.148837, -0.009785] |
| Multiscale linear | 629 | 0.077793 ± 0.081582 | -0.029278 | -0.004417 | 0.059554 | 0.042161 | -0.009906 [-0.032915, 0.016642] |
| StockMamba-inspired rank | 61,038 | 0.060161 ± 0.049608 | -0.020989 | -0.015774 | 0.058827 | 0.041645 | -0.021262 [-0.123443, 0.074284] |
| StockMamba-inspired MSE | 61,038 | 0.038923 ± 0.067103 | -0.125929 | -0.088704 | 0.059065 | 0.041712 | -0.094192 [-0.203482, 0.009319] |
| Zero return | 0 | — | Undefined | Undefined | 0.058355 | 0.041380 | — |

Frozen chenditc 2026-11-26, 157 factors, CSI300 decision-date panel moments, next-close entry and five-day return, 120 training and 20 validation sessions, two chronological folds, six epochs, seeds 7/42/2026, 8-session lookback, AdamW LR 0.0013, weight decay 0.00001, gradient clip 1. MIRA-R: width 32, 4 temporal heads, 2 stock heads, state dimension 8, 3 experts, rank loss tail weight 2 and IC weight 0.1. Test: 2026-09-09–2026-11-11, 40 sessions, 11,948 finite labels from 11,973 forecasts. Paired intervals use 2,000 circular five-session block draws, seed 913. SD is sample SD across six validation fits, not independent market uncertainty. No superiority comparison to one-day models or published StockMamba; the local SSD-style architecture is an adaptation, not official code or exact 221-input reproduction.

**Input coverage:** 92,227 observed-close endpoints across 332 historical members; every required native OHLCV and VWAP field is finite on those endpoints. CSI300/CSI500/CSI800 each have 308/308 finite sessions of native OHLC, volume and amount. This passes field coverage, not economic provenance, index units or the exact 63 descriptors. The full Alpha158+63 reproduction remains unqualified.

**Evidence:** [Original run](https://github.com/BenjiKCF/MIRA/actions/runs/46643405097) · [Retained 11.7 MB artifact](https://github.com/BenjiKCF/MIRA/actions/runs/46643405097/artifacts/15488435604) · [Reusable CPU image archive](https://github.com/BenjiKCF/MIRA/actions/runs/46643405097/artifacts/15487805438). The downloaded result ZIP SHA-256 matches GitHub's digest `26fc8f74bb8ec44fa9cc3a07b8f647d9931a3c61a4c2afaedfc774aed703cd17`. Independent audit checked all 189 ZIP members by CRC, all 42 numerical weight archives against fit receipt hashes and finiteness, exact fold/model/seed roster, best epoch, common validation/test endpoint labels, daily metrics (maximum difference 3.82e-9), ranking lock and paired intervals. It did not replay inference or re-extract features. The image build/upload passed; its 1.51 GB ZIP digest is GitHub-reported, not independently re-downloaded. No physical deployment. The matched one-day LightGBM/ridge stage failed and longer-history HPO was still running at recovery; no metrics are claimed for either here.

[Machine-readable independent recovery audit](../reports/panel-five-day/recovered-46643405097.json) · [Model and configuration](stockmamba-panel-benchmark.md).
