# MIRA — backtest selected research forecasts with native Qlib charts

`scripts/backtest_hpo_evidence.py` replays a completed HPO study's
validation-selected forecast and its retrained Transformer control. It uses
the existing native Qlib portfolio path and exact provider fingerprint, then
exports Qlib's own graphical reports. It does not retrain a model or choose a
candidate using portfolio returns.

```bash
python scripts/backtest_hpo_evidence.py \
  --study reports/hyperparameter_search/stage2_20261130 \
  --provider .data/cn \
  --output reports/backtests/stage2_20261201
```

Use the verified **26 November 2026** provider associated with that study.
The wrapper accepts both raw completed HPO directories and curated evidence
packages. If a manifest is present, every consumed study file is checked
against its recorded size and SHA-256. The frozen selection lock, protocol,
forecast metrics, endpoints and labels must also agree before replay begins.
The output directory must be new or empty and separate from the source study.

For a later study, replace `--study` and use a new output path. An additional
fixed reference can be included with `--additional-reference CANDIDATE_ID` only
if its forecast was already evaluated and retained by that study. The selected
candidate and `incumbent` are always included; absent finalist predictions are
never inferred or regenerated from test results.

## Fixed execution assumptions

| Setting | Value |
| --- | --- |
| Native strategy | Qlib `TopkDropoutStrategy` |
| Holdings / scheduled replacements | Top50 / Drop5 |
| Native strategy risk setting | `risk_degree=0.95`; realized invested weight varies |
| Initial simulated account | RMB100 million |
| Signal information | Through the close of session `t` |
| Execution | Close of session `t+1` |
| Forecast target | `close[t+2] / close[t+1] - 1` |
| Benchmark | Provider CSI300 index, `SH000300` |
| Entry / exit fees | 5 / 15 basis points |
| Minimum fee | RMB5 |
| Lots | 100 shares under Qlib's adjusted-share accounting |
| Price-limit behavior | Existing 9.5% Qlib proxy; suspensions blocked |
| Last portfolio day | Final signal date plus two observed sessions |
| Final holdings | Marked to market without forced liquidation |

The wrapper writes these settings and all input hashes to `protocol.json`
before constructing portfolios. Signal ties are broken deterministically by
instrument ID using the existing trading-only ordinal conversion. Forecast
scores remain unchanged for IC, Rank IC, RMSE and charts.

The native `risk_degree` setting is an input to Qlib's portfolio construction,
not a guarantee that the realized stock exposure stays at 95%. Cash and holdings
in the retained daily position records show the actual simulated exposure.

Stocks with missing future labels remain in the trading signal if their
scores are available. Labels are used only for forecast diagnostics. Execution
prices, adjustments, tradability and the benchmark are read from the actual
registered provider, never reconstructed from forecast labels.

## Outputs

| File | Interpretation |
| --- | --- |
| `protocol.json` | Fixed execution recipe, study/selection identity, input hashes and provider fingerprint |
| `result.json` | Selected and control forecast metrics plus portfolio comparison |
| `README.md` | Source-linked result table and selected native portfolio figures |
| `<candidate>/forecast/` | Byte-preserved forecast CSV and explicit replay metadata adapter |
| `<candidate>/backtest/portfolio.csv` | Native daily gross returns, costs, benchmark, turnover and account fields |
| `<candidate>/backtest/native_risk.csv` | Native Qlib additive-return risk analysis |
| `<candidate>/backtest/positions.json.gz` | Numerical daily holdings, cash and account values |
| `<candidate>/account_audit.json` | Daily reconciliation of cash plus holdings and compounded net returns to native account values |
| `<candidate>/backtest/source_gap_holdings.json` | Actual exposure to positions beyond the last source close |
| `<candidate>/backtest/replay_manifest.json` | Native replay input/output checksums and source identity |
| `<candidate>/qlib/report.html` | Self-contained interactive Qlib figures |
| `<candidate>/qlib/*.png` | Static exports of the same native figures |
| `<candidate>/qlib/*.json` | Native Plotly figure data |
| `<candidate>/qlib/manifest.json` | Chart inputs, functions, omitted diagnostics and file hashes |
| `manifest.json` | Complete backtest artifact checksums |

The figures use `qlib.contrib.report.analysis_position` and `analysis_model`:
portfolio returns/costs/turnover/drawdowns, daily IC and Rank IC, risk analysis,
monthly diagnostics, score-quintile returns and score autocorrelation. An
undefined or degenerate diagnostic is disclosed as an omission rather than
filled with fabricated values.

## Read the numbers correctly

The summary table compounds daily returns. Its maximum drawdown uses compounded
NAV and includes initial capital. Net-minus-benchmark total return is a
percentage-point difference between two compounded totals.

Mean daily turnover averages Qlib's total buy-and-sell value divided by the
preceding account value. It includes the initial purchases and the final
valuation session; it is a two-sided traded-value measure.

Qlib's native portfolio figures instead **sum daily returns**. Its native risk
analysis uses **238 sessions per year** in the installed version. Those figures
are labeled as additive returns, not relabeled as compounded NAV or CAGR.
Score-quintile charts are equal-weight label-return diagnostics before costs;
their long-short spread is not an executed short-selling strategy.

These short, previously inspected historical simulations do not establish
prospective profitability. The execution model has no liquidity or market
impact component; its price-limit rule is a proxy. Revised adjusted prices
and historical membership are not certified point-in-time data. Review the
actual source-gap holdings audit for terminated-series exposure before
interpreting a positive simulated return.

## Optional native transaction audit

To retain submitted simulator orders without modifying a completed backtest:

```bash
python scripts/audit_qlib_transactions.py \
  --backtest reports/backtests/stage2_20261201 \
  --provider .data/cn \
  --output reports/backtests/stage2_transactions_20261201
```

This additive audit repeats the fixed native replay and records the executor's
actual order-result tuples. It requires exact equality of daily holdings,
adjusted quantities, marked prices and holding durations. Daily portfolio sums
must match within explicit floating-point tolerances, with every maximum
difference disclosed. It also reconciles daily trade values, fees and cash
flows. Each candidate's `orders.csv` contains the order direction, requested and
filled adjusted quantities, native adjustment factor, adjusted execution price,
trade value, fee and cash flow. `daily_reconciliation.csv` and `audit.json` retain
the numerical checks. These are simulated executions in Qlib's adjusted units;
the strategy can filter untradable stocks before submitting an order.

## Qlib sources

- Xiao Yang et al., *Qlib: An AI-oriented Quantitative Investment Platform*,
  [arXiv:2009.11189](https://arxiv.org/abs/2009.11189).
- [Official strategy and backtesting documentation](https://qlib.readthedocs.io/en/latest/component/strategy.html).
- [Official graphical analysis documentation](https://qlib.readthedocs.io/en/latest/component/report.html),
  including its additive accumulated-return convention.

The implementation pins Qlib 0.9.7 and records the actual installed package
versions in each replay. Documentation labeled `latest` may describe newer
development versions; the retained outputs identify the implementation used.
