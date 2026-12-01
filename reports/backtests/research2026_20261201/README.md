# MIRA — native Qlib backtest of locked research forecasts

Validation-selected candidate: **reference_initial_mixer**. The portfolio recipe was fixed before replay; portfolio returns do not change model selection.

| Forecast | Gross total return | Net total return | CSI300 total return | Net minus CSI300 | Compounded net max drawdown | Mean daily turnover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| reference_initial_mixer (validation-selected) | -9.906% | -10.646% | -14.128% | +3.482 pp | -10.646% | 21.268% |
| incumbent (control) | -21.352% | -21.997% | -14.128% | -7.869 pp | -21.997% | 21.195% |
| reference_stage2_moe (control) | -4.798% | -5.575% | -14.128% | +8.553 pp | -6.118% | 21.161% |

Top50/Drop5; 95% target exposure; RMB100 million initial simulated account; next-close execution; 5bps entry/15bps exit; RMB5 minimum fee; 100-share lots; the existing 9.5% price-limit proxy; suspensions blocked. CSI300 (`SH000300`) is the benchmark. Prices and benchmark observations come from the exact registered provider, never from labels. Final positions are marked to market, without forced liquidation.

The table compounds daily returns and includes initial NAV in drawdown. Native Qlib figures instead accumulate daily returns additively, and its risk reports use 238 sessions/year. The plots are labeled accordingly. Forecast quintile returns are label diagnostics before costs, not executed long-short strategies.

This is a short, previously inspected historical simulation. No liquidity/market-impact model is included; historical membership and adjusted prices are not certified point-in-time snapshots. Inspect each source-gap holdings audit for actual terminated-series exposure. The result does not establish prospective profitability.

## Native figures and retained evidence

### reference_initial_mixer

[Offline interactive Qlib report](reference_initial_mixer/qlib/report.html) · [Chart provenance](reference_initial_mixer/qlib/manifest.json) · [Daily portfolio](reference_initial_mixer/backtest/portfolio.csv) · [Native risk](reference_initial_mixer/backtest/native_risk.csv) · [Positions](reference_initial_mixer/backtest/positions.json.gz) · [Account reconciliation](reference_initial_mixer/account_audit.json) · [Replay receipt](reference_initial_mixer/backtest/replay_manifest.json) · [Source-gap holdings](reference_initial_mixer/backtest/source_gap_holdings.json)

![Native Qlib portfolio report](reference_initial_mixer/qlib/portfolio.png)

### incumbent

[Offline interactive Qlib report](incumbent/qlib/report.html) · [Chart provenance](incumbent/qlib/manifest.json) · [Daily portfolio](incumbent/backtest/portfolio.csv) · [Native risk](incumbent/backtest/native_risk.csv) · [Positions](incumbent/backtest/positions.json.gz) · [Account reconciliation](incumbent/account_audit.json) · [Replay receipt](incumbent/backtest/replay_manifest.json) · [Source-gap holdings](incumbent/backtest/source_gap_holdings.json)

![Native Qlib portfolio report](incumbent/qlib/portfolio.png)

### reference_stage2_moe

[Offline interactive Qlib report](reference_stage2_moe/qlib/report.html) · [Chart provenance](reference_stage2_moe/qlib/manifest.json) · [Daily portfolio](reference_stage2_moe/backtest/portfolio.csv) · [Native risk](reference_stage2_moe/backtest/native_risk.csv) · [Positions](reference_stage2_moe/backtest/positions.json.gz) · [Account reconciliation](reference_stage2_moe/account_audit.json) · [Replay receipt](reference_stage2_moe/backtest/replay_manifest.json) · [Source-gap holdings](reference_stage2_moe/backtest/source_gap_holdings.json)

![Native Qlib portfolio report](reference_stage2_moe/qlib/portfolio.png)

[Protocol](protocol.json) · [Numerical comparison](result.json) · [File manifest](manifest.json)

Qlib sources: [backtest and strategy documentation](https://qlib.readthedocs.io/en/latest/component/strategy.html), [native analysis/report documentation](https://qlib.readthedocs.io/en/latest/component/report.html).
