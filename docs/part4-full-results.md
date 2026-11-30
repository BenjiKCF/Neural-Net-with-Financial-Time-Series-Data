# Part 4: completed matched comparison

**Validation selected `mixer_adamw_matched`.** All nine declared variants completed 2 folds × 5 seeds × 12 epochs on the frozen 26 November 2026 Qlib provider.

![Matched neural comparison](assets/part4/full-comparison.svg)

| Variant | Mean validation Rank IC | Historical test Rank IC | Test RMSE | Parameters |
| --- | ---: | ---: | ---: | ---: |
| `mixer_adamw_matched` | 0.071121 | 0.020172 | 0.025776 | 10,137 |
| `looped_mixer` | 0.071105 | 0.020181 | 0.025775 | 10,137 |
| `mixer_muon` | 0.071089 | 0.020194 | 0.025776 | 10,137 |
| `mixer_rank_01` | 0.070966 | 0.026211 | 0.025759 | 10,137 |
| `mixer_moe` | 0.070453 | 0.016024 | 0.025796 | 12,808 |
| `mixer_multihorizon` | 0.070019 | 0.018447 | 0.025789 | 11,461 |
| `mixer_rank_03` | 0.070017 | 0.034526 | 0.025735 | 10,137 |
| `combined` | 0.064590 | 0.032282 | 0.025743 | 16,780 |
| `transformer` | 0.058718 | 0.029669 | 0.025623 | 30,561 |

## Joint forecast heads

| Variant | Horizon | Test Rank IC | Test RMSE | Available labels |
| --- | --- | ---: | ---: | ---: |
| `mixer_multihorizon` | return_1d | 0.018447 | 0.025789 | 11,953 |
| `mixer_multihorizon` | return_5d | 0.124802 | 0.057515 | 11,948 |
| `mixer_multihorizon` | return_10d | 0.179161 | 0.079583 | 11,951 |
| `combined` | return_1d | 0.032282 | 0.025743 | 11,953 |
| `combined` | return_5d | 0.100536 | 0.058125 | 11,948 |
| `combined` | return_10d | 0.179173 | 0.081072 | 11,951 |

## Interpretation and evidence

Model selection used validation only. Every test result belongs to a predeclared comparison, and the selected model was not reranked using test performance. Long-horizon values concern different targets and are not directly comparable with one-day forecast metrics.

Original worker protocols, fit receipts, numerical checkpoints and source snapshots remain intact. Aggregation checks the immutable provider bytes and source identity while retaining each worker's distinct acquisition timestamps.

This is exploratory evidence on a previously inspected historical period. Forecast metrics do not establish net portfolio profitability, and no model is promoted to the prospective pilot or live trading.

[Complete numerical results](../reports/part4/full_20261130/result.json) · [Registered evidence](../reports/part4/full_20261130/protocol.json) · [Selection lock](../reports/part4/full_20261130/selection_lock.json)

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
