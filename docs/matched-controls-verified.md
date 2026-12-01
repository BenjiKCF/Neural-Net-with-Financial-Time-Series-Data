## Matched one-day Qlib-factor controls — verified targeted recovery

The [targeted recovery run](https://github.com/BenjiKCF/MIRA/actions/runs/46731189252) finished successfully on 1 December 2026 UTC, after the two earlier implementation failures. It recovered the existing five-day panel summary/manifest without retraining and completed only the missing one-day LightGBM and ridge controls against the retained H2 trial-0029 forecasts.

| Model | Test daily IC | Test daily Rank IC | Test RMSE | Test MAE | H2 minus control Rank IC (exploratory 95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| H2 Regime Linear MoE (5-seed ensemble) | 0.045572 | 0.056088 | 0.027062 | 0.018565 | Reference |
| LightGBM (single fit) | -0.035779 | -0.044406 | 0.027297 | 0.018733 | +0.100494 [0.015066, 0.178483] |
| Ridge (single fit) | -0.014212 | -0.005785 | 0.027538 | 0.018917 | +0.061873 [0.014877, 0.107388] |
| Zero return | Undefined | Undefined | 0.027160 | — | — |

The matched historical test spans 2026-09-21–2026-11-23 (40 sessions, 11,977 forecasts and 11,972 observed labels). H2 has the strongest observed Rank IC and lowest RMSE of these forecasts; its RMSE improvement over zero is only about 0.36%. Both paired intervals exclude zero in this exploratory comparison. They are unadjusted for repeated use of this historical period and do not establish prospective generalization or portfolio profitability. The contracts match on provider, final-fold dates, one-day target, 157 factors and evaluation roster, not compute or sequence inputs: the tree/ridge use current-date features, while H2 uses a 32-session history and a five-seed ensemble. This is not an official Alpha158 leaderboard reproduction and is separate from the five-day study.

### Fixed recipes and validation selection

Training signals 2026-02-24–2026-08-17 (35,971 supervised rows); validation 2026-08-20–2026-09-16 (5,987 rows). LightGBM uses GBDT, maximum 300 rounds, LR 0.03, 31 leaves, minimum 30 child samples, seed 42, deterministic column-wise training with two threads and validation L2 early stopping of 30 rounds. The saved 58-round validation history has its minimum at round **28** (L2 0.0004316864); selected checkpoint validation Rank IC is -0.000340 and RMSE 0.020777.

| Ridge alpha | Validation Rank IC | Validation RMSE |
| ---: | ---: | ---: |
| 0.01 | 0.051903 | 0.020929 |
| 0.1 | 0.052062 | 0.020929 |
| 1 | 0.052348 | 0.020929 |
| **10** | **0.052894** | 0.020926 |
| 100 | 0.051888 | 0.020900 |

Ridge selected alpha 10 by validation Rank IC, not RMSE or test performance. H2 was previously selected across two folds and five seeds, so its validation mean 0.085759 is not a like-for-like single-fold comparison. Its 10,850-parameter recipe uses width 64, depth 3, 2 heads, dropout 0, sequence length 32, AdamW LR 0.0013136548, selective decay 0.000011091253, Huber delta 0.75753048, gradient clip 0.5, cosine schedule with 10% warmup, batch 256; see the [complete H2 recipe](../reports/hyperparameter_search/stage2_20261130/best_config.json).

**Independent audit:** downloaded [12.5 MB evidence ZIP](https://github.com/BenjiKCF/MIRA/actions/runs/46731189252/artifacts/15534576436) and matched its SHA-256 `d6103e2852d755a01dd4108144030a878f840237e6419e134a5d46ec05239a36`. All 211 ZIP member CRCs and 209 manifest-listed file SHA-256 values passed (190 panel, 19 matched controls). Reproduced all 42 panel fit receipts, checkpoint hashes/finite arrays, epoch selection, seven test sets and paired intervals. Recomputed both controls' daily IC/Rank IC, RMSE, MAE, five ridge validation rankings, LightGBM validation minimum and H2-minus-control circular five-session block intervals (2,000 draws, seed 913). The ordered H2 roster and normalized float32 label fingerprints match both control files; both control labels/rosters match each other exactly. H2 RMSE and MAE independently reproduced from the existing reference forecasts. This is saved-evidence verification, not inference replay or independent data extraction. [Machine-readable audit](../reports/matched-controls/audit-46731189252.json).

**Remaining evidence gap:** the separate 240-session HPO trained and completed its in-run audit (272 files), but artifact upload failed on permissions. Its [log-only receipt](../reports/hyperparameter_search/longer_history_20261201-log-only.json) is not independently verified and is excluded from numeric comparisons. No HPO replay or duplicate full benchmark was run. Reusable CPU Docker environment built and archived, not physically deployed. [Recovery chronology](research-recovery-status.md) · [Native input-coverage receipt](../reports/panel-five-day/input-qualification.json).
