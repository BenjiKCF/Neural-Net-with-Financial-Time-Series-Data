# Paper comparison protocols

Reviewed **4 December 2026**. The papers do not share one time split or one task.
Use StockMamba's Chinese equity periods for the financial comparison, and each
other paper's own datasets for a claim of reproducing that paper. A stock-return
adaptation of SEMixer or EliMoE is an **inspired control**.

The machine-readable source ledger is
[`configs/paper_comparison_protocols.json`](../configs/paper_comparison_protocols.json).
The observed-session resolver is
[`src/financial_ts/paper_protocols.py`](../src/financial_ts/paper_protocols.py).

## 1. Financial comparison: StockMamba and MASTER

| Partition | StockMamba China: inclusive nominal calendar dates |
|---|---|
| Training | 2008-01-01–2020-03-31 |
| Validation | 2020-04-01–2020-06-30 |
| Test | 2020-07-01–2022-12-31 |

These expand the quarters in [StockMamba §4.1.1](https://www.mdpi.com/2227-7390/14/11/1859).
Its CSI300/CSI800 experiments use eight observed sessions, a stated five-day
target, 158 stock factors plus 63 market descriptors, and seeds 0–4. Metrics are
IC, ICIR, RankIC and RankICIR. The default training-loss stopping threshold is
0.92. The article offers full code on reasonable request; no linked authenticated
public implementation was found. Its exact label expression and boundary purge
are unspecified. Section 4.8 separately gives S&P500 training 2017–2019,
validation first-half 2020, and the same test period. That validation conflicts
with the text's claim of being identical to China; preserve the discrepancy.

### The label ambiguity must remain visible

The [official MASTER public YAML](https://github.com/SJTU-DMTai/MASTER/blob/de8f58557096abde4216a701b35fc4368158d111/qlib-update/workflow_config_master_Alpha158.yaml)
specifies:

```text
Ref($close, -5) / Ref($close, -1) - 1
```

That is `close[t+5]/close[t+1]-1`: five sessions ahead is the last endpoint, but
the return spans **four** close-to-close intervals. This is verified for that
MASTER configuration; it does not prove StockMamba used the same expression.

The ledger therefore exposes two explicit, incompatible resolutions:

| Registered label | Denominator | Numerator | Meaning |
|---|---:|---:|---|
| `master_public_t1_t5` | t+1 | t+5 | Pinned public MASTER configuration |
| `next_close_five_intervals_t1_t6` | t+1 | t+6 | Declared MIRA five-return-interval interpretation |

Use the first for the public MASTER matched experiment. Keep the second as a
separately named sensitivity experiment. Never mix either experiment's scores
with the other, or describe either assumption as verified StockMamba code.

### Reconstructing the feature and inference contract

The [pinned MASTER README](https://github.com/SJTU-DMTai/MASTER/blob/de8f58557096abde4216a701b35fc4368158d111/README.md)
provides the 63 expressions. For **sh000300, sh000905, sh000906** respectively,
include one daily close return and, over 5/10/20/30/60 sessions, mean/std returns
and mean/std monetary amount divided by current amount. That is 21 features per
index. `master_market_feature_expressions()` emits that ordered specification;
combine it with the pinned Qlib Alpha158 definition. Substituting share volume
or CSI100 changes the benchmark. Check actual close/amount field coverage before
construction; dimension 221 alone does not establish correctness.

Use training-fitted robust scaling, clipping and missing-feature filling.
Training labels drop NaNs and both 2.5% tails, followed by cross-sectional
standardization. Validation/test inference includes the full eligible stock
universe; label NaNs are excluded only for scoring. The official README reports
errors in older processed validation/test dumps and differences between company
and public providers. Do not use those truncated dumps as equivalence evidence.
The [public model's train/test processing](https://github.com/SJTU-DMTai/MASTER/blob/de8f58557096abde4216a701b35fc4368158d111/qlib-update/pytorch_master_ts.py)
also distinguishes learning and inference views.

### Nominal periods and safe endpoints are different objects

```python
from financial_ts.paper_protocols import resolve_paper_splits

receipt = resolve_paper_splits(
    observed_calendar,
    label_definition="master_public_t1_t5",
    purge_policy="contained",
    feature_history_sessions=60,
    label_availability_lag_sessions=0,
)
```

`observed_calendar` must be the pinned provider's sorted, unique exchange
sessions, including prehistory and future target coverage. The 60-session
feature-history setting accounts for ROC60 and the oldest lagged return used by
the market context; the cache builder verifies the native expression history
requirement. Zero availability
lag is a declared retrospective convention, not actual arrival evidence.

The receipt always preserves the three nominal intervals. It separately records
observed and eligible bounds, every eligible date, exclusion dates, target
endpoints, and a calendar hash. It never manufactures weekdays as exchange
sessions. The mandatory purge decision has these meanings:

| Policy | Admission rule |
|---|---|
| `contained` | Target endpoint plus declared availability lag stays inside its own nominal period, including test. |
| `before_next` | Training/validation targets are available before the next period's first session; test may use observed target data after its nominal end. |
| `none` | Preserve available unpurged targets and disclose overlap; never mark this boundary-safe. |

Earlier *input history* may cross a split boundary. Later labels may not cross
the declared cutoff under the selected safe rule. A calendar audit cannot prove
point-in-time corporate-action correctness, per-stock availability, universe
membership, or actual data-arrival times; those require the existing data and
prospective evidence contracts. Report this purge as our declared convention
because the paper does not specify it.

For a fair comparison, rerun all models with one provider hash, the same
historical universe, feature order, target formula, eligible dates and metrics.
Freeze the test predictions only after selection using training/validation.
Report seed-wise paired results, means/dispersion and resource budgets. A match
in dates alone does not authorize comparing our IC to a published IC obtained
from a different provider or target.

## 2. SEMixer: long-horizon datasets

[SEMixer §4.1 and Appendix A.1](https://arxiv.org/html/2602.16220v3) evaluate
ETTh1/2, ETTm1/2, Weather, Electricity, SolarEnergy, Exchange, ILI and Traffic
with MSE/MAE. Main forecasting horizons are 96/192/336/720 observations. The
official implementation is public. Its time axes and target units do not match
the equity ranking task.

The [pinned loader](https://github.com/Meteor-Stars/SEMixer/blob/973c619ee4c380791bd70e6f71f6202ec274ce8e/data_provider/data_loader.py)
uses the following zero-based, half-open **target-period** row ranges:

| Data | Train | Validation | Test |
|---|---|---|---|
| ETTh1/ETTh2 | [0,8640) | [8640,11520) | [11520,14400) |
| ETTm1/ETTm2 | [0,34560) | [34560,46080) | [46080,57600) |

Reading those boundary rows in all four [original ETT CSVs](https://github.com/zhouhaoyi/ETDataset/tree/main/ETT-small)
gives train **2016-07-01–2017-06-25**, validation
**2017-06-26–2017-10-23**, test **2017-10-24–2018-02-20**. Each interval starts at
00:00 and ends at 23:00 for hourly data or 23:45 for 15-minute data. These dates
are a **code-plus-data derivation**. The loader uses 30-day blocks; describing
them as ordinary calendar months changes the boundaries. Verify input-copy
hashes before claiming exact replication.

The custom loader uses `train=floor(.7N)`, `test=floor(.2N)`, and the remainder
for validation. The solar loader separately floors .7/.1/.2, with a possible
residual-row gap. Validation/test windows take past context from the preceding
partition; the scaler fits training rows only. The pinned factory shuffles
validation and drops its incomplete last batch, unlike test. Preserve these
details for a literal replication, or declare any corrected protocol.

## 3. EliMoE: Monash release splits

[EliMoE §4.1, Table 2 and Appendix C](https://arxiv.org/html/2605.10330v4) use
lagged targets, MAE/RMSE/MASE and ten random runs. No authenticated public model
repository was located. The fixed-scheme validation calendar is not specified.
Rolling Saugeen explicitly reserves the last 30 observations for test and the
preceding 30 for validation.

The [official Monash reference evaluator](https://github.com/rakshitha123/TSForecasting/blob/d187b057af25a203f8b321ad52edf11bc3c8b619/experiments/deep_learning_experiments.py)
trains on each series except its last H observations and tests on those final H,
without a separate validation set. The following dates are **release-derived
reconstructions of that reference protocol**, not independently verified
EliMoE implementation dates. All five official release archives were read and
their SHA256 hashes recorded in the JSON ledger.

| Selected release | Lags / H | Training and test under the reference split |
|---|---:|---|
| [Electricity weekly](https://zenodo.org/records/4656141) | 65 / 8 weeks | 148 training stamps, 2012-01-01–2014-10-26; test stamps 2014-11-02–2014-12-21. |
| [M4 hourly](https://zenodo.org/records/4656589) | 210 / 48 hours | 414 series, lengths 748–1008; each holds out its last 48. There is no one shared calendar cutoff. |
| [Saugeen daily](https://zenodo.org/records/4656058) | 9 / 30 days | Fixed training 1915-01-01–1979-12-01; test 1979-12-02–1979-12-31. Rolling validation is 1979-11-02–1979-12-01. |
| [Tourism monthly](https://zenodo.org/records/4656096) | 15 / 24 months | 366 series, lengths 91–333; each holds out its last 24. There is no one shared calendar cutoff. |
| [Car parts, zero-imputed](https://zenodo.org/records/4656021) | 15 / 12 months | Training January 1998–March 2001; test April 2001–March 2002. |

The selected M4 hourly and Tourism monthly release counts are 414 and 366;
their complete multi-frequency families are larger. The release metadata and
actual rows, not the paper's full-family counts, identify runnable datasets.
Do not invent a single calendar train/validation/test split for these collections.

## 4. M²FMoE and reporting claims

See the separately audited
[M²FMoE reproduction protocol](m2fmoe-protocol.md) for its actual
hydrological releases and split issues. Do not transplant that split into an
equity benchmark.

Keep three distinct result labels in tables: **published paper result**,
**official implementation reproduced on its native protocol**, and
**independent financial inspired control**. The ledger and resolver establish a
reviewable comparison contract. They do not themselves produce performance
evidence or establish a state-of-the-art or novelty claim.
