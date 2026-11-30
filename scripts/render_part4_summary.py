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
    rows = ["# Part 4: completed matched comparison", "",
            f"**Validation selected `{result['selected']}`.** All nine declared variants completed "
            f"{cfg['validation_folds']} folds × {len(cfg['seeds'])} seeds × {cfg['epochs']} epochs "
            "on the frozen 26 November 2026 Qlib provider.", "",
            "![Matched neural comparison](assets/part4/full-comparison.svg)", "",
            "| Variant | Mean validation Rank IC | Historical test Rank IC | Test RMSE | Parameters |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for row in result["validation_ranking"]:
        name = row.get("arm", row.get("candidate"))
        test = result["test"][name]
        rows.append(f"| `{name}` | {row['mean_validation_rank_ic']:.6f} | "
                    f"{test['rank_ic']:.6f} | {test['rmse']:.6f} | {row['parameter_count']:,} |")
    rows += ["", "## Joint forecast heads", "",
             "| Variant | Horizon | Test Rank IC | Test RMSE | Available labels |",
             "| --- | --- | ---: | ---: | ---: |"]
    for name in ("mixer_multihorizon", "combined"):
        for horizon, metrics in result["test"][name]["per_horizon"].items():
            rows.append(f"| `{name}` | {horizon} | {metrics['rank_ic']:.6f} | "
                        f"{metrics['rmse']:.6f} | {metrics['evaluated_count']:,} |")
    rows += ["", "## Interpretation and evidence", "",
             "Model selection used validation only. Every test result belongs to a predeclared "
             "comparison, and the selected model was not reranked using test performance. "
             "Long-horizon values concern different targets and are not directly comparable "
             "with one-day forecast metrics.", "",
             "Original worker protocols, fit receipts, numerical checkpoints and source snapshots "
             "remain intact. Aggregation checks the immutable provider bytes and source identity "
             "while retaining each worker's distinct acquisition timestamps.", "",
             "This is exploratory evidence on a previously inspected historical period. "
             "Forecast metrics do not establish net portfolio profitability, and no model "
             "is promoted to the prospective pilot or live trading.", "",
             "[Complete numerical results](../reports/part4/full_20261130/result.json) · "
             "[Registered evidence](../reports/part4/full_20261130/protocol.json) · "
             "[Selection lock](../reports/part4/full_20261130/selection_lock.json)", "",
             "Verification result:", "", "```json", json.dumps(audit, indent=2), "```", ""]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(rows))


if __name__ == "__main__":
    main()
