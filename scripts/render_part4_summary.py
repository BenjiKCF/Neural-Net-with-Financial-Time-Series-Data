"""Write a concise, source-linked summary of verified completed shard evidence."""

import argparse
import json
from pathlib import Path

from financial_ts.part4_shards import verify_part4_shards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit = verify_part4_shards(args.evidence)
    result = json.loads((args.evidence / "result.json").read_text())
    protocol = json.loads((args.evidence / "protocol.json").read_text())
    cfg = protocol["config"]
    rows = ["# MIRA Part 4: completed matched comparison", "",
            f"**Validation selected `{result['selected']}`.** All nine declared variants completed "
            f"{cfg['validation_folds']} folds × {len(cfg['seeds'])} seeds × {cfg['epochs']} epochs "
            "on the frozen 26 November 2026 Qlib provider.", "",
            "![Matched neural comparison](assets/part4/full-comparison.svg)", "",
            "| Variant | Validation Rank IC, mean ± SD | Historical test Rank IC | Test RMSE | Parameters |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for row in result["validation_ranking"]:
        name = row.get("arm", row.get("candidate"))
        test = result["test"][name]
        rows.append(f"| `{name}` | {row['mean_validation_rank_ic']:.6f} ± "
                    f"{row['std_fold_seed_rank_ic']:.6f} | "
                    f"{test['rank_ic']:.6f} | {test['rmse']:.6f} | {row['parameter_count']:,} |")
    selected_metrics = result["test"][result["selected"]]
    best_test_rank = max(result["test"], key=lambda name: result["test"][name]["rank_ic"])
    best_test_rmse = min(result["test"], key=lambda name: result["test"][name]["rmse"])
    rows += ["", "SD describes variation across the registered fold/seed pairs; it is not a "
             "confidence interval for the mean. Selection averages the individual validation "
             f"fits equally. Historical test forecasts average the {len(cfg['seeds'])} final-fold seeds in "
             "original return units.", "",
             f"Test signal dates: **{' to '.join(result['test_period'])}**, with "
             f"**{selected_metrics['evaluated_count']:,}** observed one-day labels over "
             f"**{selected_metrics['rank_ic_days']}** sessions. The common zero-return forecast "
             f"has RMSE **{selected_metrics['zero_return_rmse']:.6f}**.", "",
             f"The highest observed one-day test Rank IC belongs to `{best_test_rank}`; "
             f"the lowest test RMSE belongs to `{best_test_rmse}`. These observations do not "
             "replace the model chosen and locked using validation.", "",
             "## Paired one-day ablations", "",
             "Each difference is the left variant's daily Rank IC minus the right variant's, "
             "on the same test dates.", "",
             "| Comparison | Mean Rank IC difference | Exploratory 95% interval |",
             "| --- | ---: | ---: |"]
    intervals = result["paired_test_rank_ic_intervals"]
    for pair in intervals.values():
        rows.append(f"| `{pair['left']}` − `{pair['right']}` | "
                    f"{pair['mean_difference']:+.6f} | "
                    f"[{pair['lower_95']:+.6f}, {pair['upper_95']:+.6f}] |")
    first = next(iter(intervals.values()))
    includes_zero = sum(pair["lower_95"] <= 0 <= pair["upper_95"]
                        for pair in intervals.values())
    rows += ["", f"The predeclared circular block bootstrap uses {first['block_sessions']} "
             f"sessions per block and {first['draws']:,} draws. **{includes_zero} of "
             f"{len(intervals)} intervals include zero.** These intervals are not adjusted "
             "for multiple comparisons or reuse of the historical evaluation period."]
    rows += ["", "## Joint forecast heads", "",
             "| Variant | Horizon | Test Rank IC | Test RMSE | Zero-return RMSE | Available labels |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for name in ("mixer_multihorizon", "combined"):
        for horizon, metrics in result["test"][name]["per_horizon"].items():
            rows.append(f"| `{name}` | {horizon} | {metrics['rank_ic']:.6f} | "
                        f"{metrics['rmse']:.6f} | {metrics['zero_return_rmse']:.6f} | "
                        f"{metrics['evaluated_count']:,} |")
    rows += ["", "## Interpretation and evidence", "",
             "Model selection used validation only. Every test result belongs to a predeclared "
             "comparison, and the selected model was not reranked using test performance. "
             "Long-horizon values concern different targets and are not directly comparable "
             "with one-day forecast metrics. Separate five-day and ten-day single-task "
             "controls were not included, so these heads do not establish that joint "
             "training improves long-horizon forecasting over single-task training.", "",
             "Original worker protocols, fit receipts, numerical checkpoints and source snapshots "
             "remain intact. Aggregation checks the immutable provider bytes and source identity "
             "while retaining each worker's distinct acquisition timestamps.", "",
             "This is exploratory evidence on a previously inspected historical period. "
             "Forecast metrics do not establish net portfolio profitability, and no model "
             "is promoted to the prospective pilot or live trading.", "",
             "[Complete numerical results](../reports/part4/full_20261130/result.json) · "
             "[Registered evidence](../reports/part4/full_20261130/protocol.json) · "
             "[Selection lock](../reports/part4/full_20261130/selection_lock.json) · "
             "[Independent training audit](../reports/part4/training_receipt_audit.json) · "
             "[Code validation](../reports/part4/implementation_validation.json)", "",
             "Verification result:", "", "```json", json.dumps(audit, indent=2), "```", ""]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(rows))


if __name__ == "__main__":
    main()
