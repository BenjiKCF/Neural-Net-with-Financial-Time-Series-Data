# MIRA — native Qlib backtest of locked research forecasts

Validation-selected candidate: **trial-0029**. The portfolio recipe was fixed before replay; portfolio returns do not change model selection.

| Forecast | Gross total return | Net total return | CSI300 total return | Net minus CSI300 | Compounded net max drawdown | Mean daily turnover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| trial-0029 (validation-selected) | -4.798% | -5.575% | -14.128% | +8.553 pp | -6.118% | 21.161% |
| incumbent (control) | -21.352% | -21.997% | -14.128% | -7.869 pp | -21.997% | 21.195% |

Top50/Drop5; 95% target exposure; RMB100 million initial simulated account; next-close execution; 5bps entry/15bps exit; RMB5 minimum fee; 100-share lots; the existing 9.5% price-limit proxy; suspensions blocked. CSI300 (`SH000300`) is the benchmark. Prices and benchmark observations come from the exact registered provider, never from labels. Final positions are marked to market, without forced liquidation.

The table compounds daily returns and includes initial NAV in drawdown. Native Qlib figures instead accumulate daily returns additively, and its risk reports use 238 sessions/year. The plots are labeled accordingly. Forecast quintile returns are label diagnostics before costs, not executed long-short strategies.

This is a short, previously inspected historical simulation. No liquidity/market-impact model is included; historical membership and adjusted prices are not certified point-in-time snapshots. Inspect each source-gap holdings audit for actual terminated-series exposure. The result does not establish prospective profitability.

## Native figures and retained evidence

### trial-0029

[Offline interactive Qlib report](trial-0029/qlib/report.html) · [Chart provenance](trial-0029/qlib/manifest.json) · [Daily portfolio](trial-0029/backtest/portfolio.csv) · [Native risk](trial-0029/backtest/native_risk.csv) · [Positions](trial-0029/backtest/positions.json.gz) · [Account reconciliation](trial-0029/account_audit.json) · [Replay receipt](trial-0029/backtest/replay_manifest.json) · [Source-gap holdings](trial-0029/backtest/source_gap_holdings.json)

![Native Qlib portfolio report](trial-0029/qlib/portfolio.png)

### incumbent

[Offline interactive Qlib report](incumbent/qlib/report.html) · [Chart provenance](incumbent/qlib/manifest.json) · [Daily portfolio](incumbent/backtest/portfolio.csv) · [Native risk](incumbent/backtest/native_risk.csv) · [Positions](incumbent/backtest/positions.json.gz) · [Account reconciliation](incumbent/account_audit.json) · [Replay receipt](incumbent/backtest/replay_manifest.json) · [Source-gap holdings](incumbent/backtest/source_gap_holdings.json)

![Native Qlib portfolio report](incumbent/qlib/portfolio.png)

[Protocol](protocol.json) · [Numerical comparison](result.json) · [File manifest](manifest.json)

Qlib sources: [backtest and strategy documentation](https://qlib.readthedocs.io/en/latest/component/strategy.html), [native analysis/report documentation](https://qlib.readthedocs.io/en/latest/component/report.html).
