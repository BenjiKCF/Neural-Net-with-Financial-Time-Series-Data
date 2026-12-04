"""Export native Qlib figures from the retained, unmodified official run CSVs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from financial_ts.qlib_visuals import export_qlib_figures


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def verify_inputs(root):
    manifest = json.loads((root / "manifest.json").read_text())
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("Require the original completed run manifest")
    for relative, expected in manifest.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or digest(path) != expected:
            raise ValueError(f"Original run integrity differs: {relative}")
    result = json.loads((root / "result.json").read_text())
    if result["status"] != "COMPLETED" or not result["provider_unchanged"]:
        raise ValueError("Require a completed official run with an unchanged provider")
    return manifest


def export(run_dir, output, *, export_png=True):
    run, output = Path(run_dir).resolve(), Path(output).resolve()
    if output == run or output.is_relative_to(run) or run.is_relative_to(output):
        raise ValueError("Figure output must be separate from the manifested original run")
    inputs = verify_inputs(run)
    arguments = {"parse_dates": ["datetime"], "dtype": {"instrument": str},
                 "float_precision": "round_trip"}
    predictions = pd.read_csv(run / "predictions.csv.gz", **arguments).set_index(
        ["datetime", "instrument"]
    ).sort_index()
    labels = pd.read_csv(run / "labels.csv.gz", **arguments).set_index(
        ["datetime", "instrument"]
    ).sort_index()
    if (list(predictions.columns) != ["score"] or list(labels.columns) != ["LABEL0"]
            or not predictions.index.is_unique or not labels.index.is_unique
            or not predictions.index.equals(labels.index)):
        raise ValueError("Require matching unique original forecast and raw-label rosters")
    # SignalRecord's exported labels are inference/raw returns. No prediction
    # rescaling or normalized learning labels enter these diagnostics.
    joined = predictions.join(labels.rename(columns={"LABEL0": "label"}), validate="one_to_one")
    portfolio = pd.read_csv(run / "portfolio_daily.csv", index_col=0,
                            parse_dates=True, float_precision="round_trip")
    manifest = export_qlib_figures(
        joined, portfolio, output,
        model_name="Official LightGBM / Alpha158",
        dataset_label="CSI300 · 2017-01-03 to 2020-07-31 · Frozen 2026-11-26 data",
        export_png=export_png,
    )
    if verify_inputs(run) != inputs:
        raise ValueError("Original run changed during figure export")
    receipt = {
        "status": "COMPLETED", "source_run": run.name,
        "source_run_manifest_sha256": digest(run / "manifest.json"),
        "source_files_verified": len(inputs), "original_run_unchanged": True,
        "source_prediction_sha256": inputs["predictions.csv.gz"],
        "source_raw_label_sha256": inputs["labels.csv.gz"],
        "source_portfolio_sha256": inputs["portfolio_daily.csv"],
        "figure_manifest_sha256": digest(output / "manifest.json"),
        "chart_count": len(manifest["charts"]), "omissions": manifest["omissions"],
        "score_units": "Official normalized-label forecasts; IC uses raw inference labels",
        "return_convention": manifest["inputs"]["return_convention"],
    }
    (output / "input_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--no-png", action="store_true")
    args = parser.parse_args()
    print(json.dumps(export(args.run_dir, args.output, export_png=not args.no_png), indent=2))


if __name__ == "__main__":
    main()
