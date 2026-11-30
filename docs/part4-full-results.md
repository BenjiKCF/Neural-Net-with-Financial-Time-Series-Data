# MIRA Part 4: completed matched comparison

**Validation selected `mixer_adamw_matched`.** All nine declared variants completed 2 folds × 5 seeds × 12 epochs on the frozen 26 November 2026 Qlib provider.

![Matched neural comparison](assets/part4/full-comparison.svg)

| Variant | Validation Rank IC, mean ± SD | Historical test Rank IC | Test RMSE | Parameters |
| --- | ---: | ---: | ---: | ---: |
| `mixer_adamw_matched` | 0.071121 ± 0.043812 | 0.020172 | 0.025776 | 10,137 |
| `looped_mixer` | 0.071105 ± 0.043915 | 0.020181 | 0.025775 | 10,137 |
| `mixer_muon` | 0.071089 ± 0.043816 | 0.020194 | 0.025776 | 10,137 |
| `mixer_rank_01` | 0.070966 ± 0.040972 | 0.026211 | 0.025759 | 10,137 |
| `mixer_moe` | 0.070453 ± 0.044817 | 0.016024 | 0.025796 | 12,808 |
| `mixer_multihorizon` | 0.070019 ± 0.044146 | 0.018447 | 0.025789 | 11,461 |
| `mixer_rank_03` | 0.070017 ± 0.036288 | 0.034526 | 0.025735 | 10,137 |
| `combined` | 0.064590 ± 0.047273 | 0.032282 | 0.025743 | 16,780 |
| `transformer` | 0.058718 ± 0.046582 | 0.029669 | 0.025623 | 30,561 |

SD describes variation across the registered fold/seed pairs; it is not a confidence interval for the mean. Selection averages the individual validation fits equally. Historical test forecasts average the 5 final-fold seeds in original return units.

Test signal dates: **2026-09-09 to 2026-11-11**, with **11,953** observed one-day labels over **40** sessions. The common zero-return forecast has RMSE **0.025694**.

The highest observed one-day test Rank IC belongs to `mixer_rank_03`; the lowest test RMSE belongs to `transformer`. These observations do not replace the model chosen and locked using validation.

## Paired one-day ablations

Each difference is the left variant's daily Rank IC minus the right variant's, on the same test dates.

| Comparison | Mean Rank IC difference | Exploratory 95% interval |
| --- | ---: | ---: |
| `mixer_muon` − `mixer_adamw_matched` | +0.000022 | [-0.000010, +0.000049] |
| `mixer_moe` − `mixer_muon` | -0.004170 | [-0.011935, +0.002080] |
| `looped_mixer` − `mixer_muon` | -0.000013 | [-0.000283, +0.000252] |
| `mixer_rank_01` − `mixer_muon` | +0.006017 | [-0.004718, +0.018132] |
| `mixer_rank_03` − `mixer_muon` | +0.014333 | [-0.010494, +0.043205] |
| `mixer_multihorizon` − `mixer_muon` | -0.001746 | [-0.005816, +0.001703] |
| `combined` − `mixer_muon` | +0.012088 | [-0.000127, +0.024208] |

The predeclared circular block bootstrap uses 11 sessions per block and 2,000 draws. **7 of 7 intervals include zero.** These intervals are not adjusted for multiple comparisons or reuse of the historical evaluation period.

## Joint forecast heads

| Variant | Horizon | Test Rank IC | Test RMSE | Zero-return RMSE | Available labels |
| --- | --- | ---: | ---: | ---: | ---: |
| `mixer_multihorizon` | return_1d | 0.018447 | 0.025789 | 0.025694 | 11,953 |
| `mixer_multihorizon` | return_5d | 0.124802 | 0.057515 | 0.058355 | 11,948 |
| `mixer_multihorizon` | return_10d | 0.179161 | 0.079583 | 0.083004 | 11,951 |
| `combined` | return_1d | 0.032282 | 0.025743 | 0.025694 | 11,953 |
| `combined` | return_5d | 0.100536 | 0.058125 | 0.058355 | 11,948 |
| `combined` | return_10d | 0.179173 | 0.081072 | 0.083004 | 11,951 |

## Interpretation and evidence

Model selection used validation only. Every test result belongs to a predeclared comparison, and the selected model was not reranked using test performance. Long-horizon values concern different targets and are not directly comparable with one-day forecast metrics. Separate five-day and ten-day single-task controls were not included, so these heads do not establish that joint training improves long-horizon forecasting over single-task training.

Original worker protocols, fit receipts, numerical checkpoints and source snapshots remain intact. Aggregation checks the immutable provider bytes and source identity while retaining each worker's distinct acquisition timestamps.

This is exploratory evidence on a previously inspected historical period. Forecast metrics do not establish net portfolio profitability, and no model is promoted to the prospective pilot or live trading.

[Complete numerical results](../reports/part4/full_20261130/result.json) · [Registered evidence](../reports/part4/full_20261130/protocol.json) · [Selection lock](../reports/part4/full_20261130/selection_lock.json) · [Independent training audit](../reports/part4/training_receipt_audit.json) · [Code validation](../reports/part4/implementation_validation.json)

Verification result:

```json
{
  "status": "verified",
  "kind": "financial_ts.part4_shards.v1",
  "files": 707,
  "fits": 90,
  "original_protocols": 9,
  "selected": "mixer_adamw_matched",
  "protocol_sha256": "f8386efd6ed2c51234dc370d408709c6e9beeaef0ce676c19660d0cab4d7602e"
}
```
