#!/usr/bin/env python3
"""Recompute a descriptive paired comparison of two completed HPO forecasts.

Uses retained predictions only. This is not a matched-training-budget experiment
or a replacement for either study's original validation selection and audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_study(root):
    root = Path(root)
    protocol = json.loads((root / "protocol.json").read_text())
    result = json.loads((root / "result.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    selected = result["selected"]
    prediction_file = f"test-{selected}.csv.gz"
    hashes = {
        name: sha(root / name)
        for name in ("manifest.json", "protocol.json", "result.json", prediction_file)
    }
    for name, checksum in hashes.items():
        if name != "manifest.json" and manifest["files"][name]["sha256"] != checksum:
            raise ValueError(f"Retained input differs from its manifest: {root / name}")
    frame = pd.read_csv(
        root / prediction_file, parse_dates=["datetime"], dtype={"instrument": str}
    ).set_index(["datetime", "instrument"])
    if not frame.index.is_unique or not np.isfinite(frame.score).all():
        raise ValueError("Prediction endpoints must be unique with finite scores")
    if np.isinf(frame.label).any():
        raise ValueError("Infinite labels are invalid")
    finite = frame.dropna(subset=["label"])
    daily = finite.groupby(level="datetime").apply(
        lambda day: day.score.corr(day.label, method="spearman")
    )
    if daily.isna().any():
        raise ValueError("Every compared day must have a defined RankIC")
    rmse = float(np.sqrt(np.mean((finite.score - finite.label) ** 2)))
    for actual, expected in (
        (daily.mean(), result["test"][selected]["rank_ic"]),
        (rmse, result["test"][selected]["rmse"]),
    ):
        if not np.isclose(actual, expected, rtol=2e-7, atol=2e-9):
            raise ValueError("Saved forecast metrics do not reproduce")
    receipt = {
        "evidence_directory": root.as_posix(),
        "selected": selected,
        "architecture": result["best_config"]["architecture"],
        "optimizer": result["best_config"]["optimizer"],
        "confirmation_epochs": protocol["config"]["confirmation_epochs"],
        "confirmation_seeds": protocol["config"]["confirmation_seeds"],
        "source_commit": protocol["source_commit"],
        "protocol_identity_sha256": protocol["identity_sha256"],
        "input_sha256": hashes,
        "rank_ic": float(daily.mean()),
        "rmse": rmse,
    }
    return protocol, frame, daily, receipt


def compare(left, right, *, seed=913, draws=2000, block=5):
    lp, lf, ld, lr = load_study(left)
    rp, rf, rd, rr = load_study(right)
    if lp["label"] != rp["label"] or lp["provider"] != rp["provider"]:
        raise ValueError("Comparison requires the same target and provider fingerprint")
    if not lf.index.equals(rf.index) or not ld.index.equals(rd.index):
        raise ValueError("Comparison requires identical ordered endpoint/date rosters")
    if not np.array_equal(lf.label.to_numpy(), rf.label.to_numpy(), equal_nan=True):
        raise ValueError("Comparison requires identical retained labels")
    if not isinstance(block, int) or not 1 <= block <= len(ld) or draws < 1:
        raise ValueError("Invalid bootstrap settings")
    delta = (rd - ld).to_numpy()
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(delta), size=(draws, int(np.ceil(len(delta) / block))))
    indices = ((starts[:, :, None] + np.arange(block)) % len(delta)).reshape(draws, -1)
    samples = delta[indices[:, : len(delta)]].mean(axis=1)
    return {
        "schema_version": 1,
        "kind": "financial_ts_hpo_cross_study_comparison",
        "direction": "right_minus_left",
        "left": lr,
        "right": rr,
        "alignment": {
            "identical_ordered_endpoints": True,
            "identical_labels_including_missing": True,
            "prediction_count": len(lf),
            "evaluated_count": int(lf.label.notna().sum()),
            "unavailable_label_count": int(lf.label.isna().sum()),
            "days": len(ld),
            "test_period": [str(ld.index.min().date()), str(ld.index.max().date())],
            "label": lp["label"],
            "provider": lp["provider"],
        },
        "rank_ic_difference_block_bootstrap": {
            "method": "paired circular date-block bootstrap of daily cross-sectional RankIC",
            "mean_difference": float(delta.mean()),
            "lower_95": float(np.quantile(samples, 0.025)),
            "upper_95": float(np.quantile(samples, 0.975)),
            "block_sessions": block,
            "draws": draws,
            "seed": seed,
        },
        "rmse_difference": rr["rmse"] - lr["rmse"],
        "right_rmse_reduction_vs_left_pct": 100 * (lr["rmse"] - rr["rmse"]) / lr["rmse"],
        "interpretation": "Post-hoc descriptive comparison of validation-selected forecasts "
        "on the same previously inspected historical dates. Training budgets and ensemble "
        "sizes differ. This interval is not adjusted for search or historical reuse, and "
        "does not isolate an architectural or optimizer effect.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.left, args.right)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "output": args.output.as_posix(),
                "rank_ic_difference": result["rank_ic_difference_block_bootstrap"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
