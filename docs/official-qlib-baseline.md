# Direct official Qlib baseline

**Microsoft Qlib's LightGBM + Alpha158 + TopkDropout workflow completed on the
frozen 26 November 2026 chenditc provider.** The canonical run produced 261,290
forecasts and 871 daily portfolio records. Its mean daily IC was **0.048427**,
Rank IC **0.050287**, and compounded portfolio return after costs **+117.839%**,
against **+41.841%** for CSI300 over the same portfolio window.

This executes the official model, data handler, signal analysis, and portfolio
strategy directly. It is a distinct result from MIRA's earlier local LightGBM
control and does not establish a matched-period advantage over Mixer or MoE.

[Retained numerical results](../reports/temporal_rl/20261204/official/canonical/result.json)
· [Full native Qlib interactive report](../reports/temporal_rl/20261204/official/canonical_figures/report.html)
· [Campaign comparison](../reports/temporal_rl/20261204/RESULTS.md)

## Recipe and provenance

The [vendored YAML](../configs/official_qlib/workflow_config_lightgbm_Alpha158.yaml)
matches the [official workflow](https://github.com/microsoft/qlib/blob/54355232463878d2eebb91fe0ee5fa7fa1f5976c/examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml)
byte for byte: Git blob `5ae316801531f606a593f5a1bbe418d619533e98`.
The same YAML exists at both the verified upstream main commit
`54355232463878d2eebb91fe0ee5fa7fa1f5976c` and official Qlib v0.9.7 release
commit `da920b7f954f48ab1bb64117c976710de198373e`. All 11 checked runtime source
files match that official release. Exact identities and operational overrides
are in the [run protocol](../reports/temporal_rl/20261204/official/canonical/protocol.json).

The canonical train period is **2008-01-01–2014-12-31**, validation
**2015-01-01–2016-12-31**, and test/backtest **2017-01-01–2020-08-01**.
The observed test sessions are **2017-01-03–2020-07-31**. The universe is
CSI300 with benchmark `SH000300`; the handler is official Alpha158, including
its native preprocessing and learning-label normalization.

The portfolio uses official `TopkDropoutStrategy(topk=50, n_drop=5)`,
RMB 100 million initial capital, close execution, a 9.5% price-limit threshold,
0.05% buy cost, 0.15% sell cost, and RMB 5 minimum cost. Qlib handles its own
one-session signal delay. Forecast timestamps and score values are passed
directly, without an extra date shift or ordinal rank transformation.

Operational changes are limited to the local provider/artifact locations,
bounded feature workers and caches, and two LightGBM threads instead of 20.
Predictive hyperparameters and the canonical date recipe are preserved.
The source provider remained unchanged during execution. This frozen provider
is not asserted to be the identical dataset behind Qlib's published benchmark
table, so this is a run of the official recipe, not a claim to reproduce its
published scores exactly.

## Completed canonical result

| Metric | Observed result |
| --- | ---: |
| Mean daily IC | 0.048427 |
| Mean daily Rank IC | 0.050287 |
| ICIR / Rank ICIR | 0.396596 / 0.422374 |
| Portfolio compounded return, after costs | +117.839% |
| CSI300 compounded return | +41.841% |
| Compounded-return difference | +75.998 percentage points |
| Portfolio NAV maximum drawdown, compounded | −25.126% |
| Official annualized excess return, after costs, arithmetic | 12.495% |
| Official excess-return information ratio, 238-session annualization | 1.386526 |
| Official excess-return maximum drawdown, additive | −10.821% |
| Mean daily turnover | 19.644% |
| Mean held-stock count | 48.65 |
| Forecast rows / evaluable raw-label rows | 261,290 / 254,218 |
| Portfolio sessions | 871 |

The final account was **RMB 217,838,596.65**. The portfolio NAV drawdown is a
compounded account statistic; Qlib's −10.821% drawdown above belongs to the
additive **excess-return** series. These are different quantities.

The audit independently rechecked all 24 manifested run files, recalculated
daily correlations and returns from CSV, and reconciled account, cash,
holdings, turnover and fees. Maximum daily account reconciliation error was
below RMB 0.00000003. It did not retrain the model or regenerate forecasts.

## Native Qlib charts

![Official LightGBM native Qlib portfolio report](../reports/temporal_rl/20261204/official/canonical_figures/portfolio.png)

The [interactive report](../reports/temporal_rl/20261204/official/canonical_figures/report.html)
contains **13 native Qlib figures**, each also retained as PNG and Plotly JSON:
portfolio, risk, IC, score-quintile returns and distributions, and score
autocorrelation. The plot exporter joins the original saved forecasts with
their raw inference labels; it does not retrain or rescale forecasts.
The 7,072 unavailable raw labels are excluded from diagnostic correlations
and group-return charts, with the count retained in the figure manifest.

Qlib's native return curves and drawdowns **sum daily returns**. They are not
compounded NAV, which explains why the chart endpoint differs from +117.839%
in the table. Score-quintile charts are raw-label diagnostics before execution
costs and are not the TopkDropout account result. Portfolio and quintile PNGs
were visually inspected; all 13 requested charts exported without omissions.

## Interpretation and matched controls

The official YAML's original train/validation and validation/test label-boundary
overlaps are preserved and recorded. The first backtest session remains in
cash because the prediction starts that day; the final day's prediction has
no remaining next-day execution inside the original window. These conventions
are disclosed rather than silently altering the canonical recipe.

The model's scores are trained against normalized Alpha158 learning labels.
IC and Rank IC can be evaluated against raw inference labels, but the scores
must not be treated as calibrated raw-return forecasts for an RMSE comparison
with MIRA. Different dates, 158 versus 157 features, and a different training
budget also prevent treating the canonical row as a direct model ranking.

Separate official-recipe runs use the temporal campaign's 2019, 2021, 2023 and
2025 segments with its label purges. They retain their own result directories
under `official/matched_<year>`; their complete comparison is published in the
[campaign report](../reports/temporal_rl/20261204/RESULTS.md). Their date changes
are recorded explicitly, and they are not relabeled as the canonical workflow.

## Reproduce the exports

```bash
python scripts/run_official_qlib_baseline.py \
  --provider .data/cn --output runs/official_qlib/canonical

python scripts/export_official_baseline_figures.py \
  --run-dir runs/official_qlib/canonical \
  --output runs/official_qlib/canonical_figures
```

The figure output must be separate from the completed run. The exporter checks
the original manifest before and after rendering and records source hashes in
`input_receipt.json`; the canonical numerical evidence remains unchanged.
