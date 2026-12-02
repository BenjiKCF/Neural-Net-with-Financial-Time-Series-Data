"""Finalize the retained five-day evidence without repeating a single fit."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from financial_ts.hpo import _paired_interval, _score
from run_panel_five_day import restore, save, sha, verify


def forecasts(path):
    df = pd.read_csv(path, parse_dates=["datetime"], dtype={"instrument": str})
    df = df.set_index(["datetime", "instrument"])
    if df.index.has_duplicates or not np.isfinite(df.score).all():
        raise ValueError(f"Invalid forecasts: {path}")
    return df


def same_labels(left, right):
    if not left.index.equals(right.index) or not np.array_equal(
        left.to_numpy(), right.to_numpy(), equal_nan=True
    ):
        raise ValueError("Common endpoint/label roster differs")


def close(a, b):
    if not np.isclose(a, b, atol=1e-9, rtol=1e-7, equal_nan=True):
        raise ValueError(f"Metric mismatch: {a} vs {b}")


def check_daily(computed, path):
    retained = pd.read_csv(path, index_col=0, parse_dates=True)
    pd.testing.assert_index_equal(retained.index, computed.index)
    pd.testing.assert_frame_equal(retained, computed, check_dtype=False, atol=1e-8, rtol=1e-7)


def recover(root, source_sha256):
    if (root / "result.json").exists() or (root / "manifest.json").exists():
        raise ValueError("Do not overwrite an existing finalized result")
    protocol = json.loads((root / "protocol.json").read_text())
    cfg = protocol["config"]
    rows = pd.read_csv(root / "validation.csv")
    expected = {(fold["id"], name, seed) for fold in protocol["folds"]
                for name in cfg["candidates"] for seed in cfg["seeds"]}
    actual = set(rows[["fold", "model", "seed"]].itertuples(index=False, name=None))
    if actual != expected or len(rows) != len(expected):
        raise ValueError("Incomplete or duplicate fit roster")
    common = {}
    for row in rows.itertuples():
        recipe = cfg["candidates"][row.model]
        folder = root / "fits" / row.fold / row.model / str(row.seed)
        receipt = json.loads((folder / "fit.json").read_text())
        model, _, _ = restore(folder, recipe, cfg)
        if receipt["seed"] != row.seed or row.parameters != sum(p.numel() for p in model.parameters()):
            raise ValueError("Fit identity or parameter count differs")
        if len(receipt["history"]) != cfg["epochs"]:
            raise ValueError("Incomplete epoch history")
        best = max(receipt["history"], key=lambda e: e["metrics"]["rank_ic"])
        if receipt["best"] != best:
            raise ValueError("Checkpoint selection differs")
        df = forecasts(folder / "validation.csv.gz")
        if row.fold in common:
            same_labels(df.label, common[row.fold])
        else:
            common[row.fold] = df.label
        metrics, daily, _ = _score(df.score, df.label)
        close(metrics["rank_ic"], row.rank_ic)
        close(metrics["rank_ic"], best["metrics"]["rank_ic"])
        check_daily(daily, folder / "validation-daily.csv")
    ranking = rows.groupby("model").agg(
        validation_rank_ic=("rank_ic", "mean"), parameters=("parameters", "first")
    ).reset_index().sort_values(["validation_rank_ic", "parameters", "model"],
                                ascending=[False, True, True]).to_dict("records")
    lock = json.loads((root / "selection_lock.json").read_text())
    if lock["selected"] != ranking[0]["model"] or lock["seeds"] != cfg["seeds"]:
        raise ValueError("Selection lock differs")
    if len(lock["ranking"]) != len(ranking):
        raise ValueError("Ranking length differs")
    for old, current in zip(lock["ranking"], ranking, strict=True):
        if old["model"] != current["model"] or old["parameters"] != current["parameters"]:
            raise ValueError("Ranking identity differs")
        close(old["validation_rank_ic"], current["validation_rank_ic"])
    results, daily_scores, reference = {}, {}, None
    for name in cfg["candidates"]:
        df = forecasts(root / f"{name}-test.csv.gz")
        if reference is not None:
            same_labels(df.label, reference)
        else:
            reference = df.label
        metrics, daily, _ = _score(df.score, df.label)
        check_daily(daily, root / f"{name}-daily.csv")
        results[name], daily_scores[name] = metrics, daily.rank_ic
    zero, _, _ = _score(pd.Series(0., index=reference.index), reference)
    results["zero_return"] = zero
    result = {"selected": lock["selected"], "metrics": results, "validation": ranking,
              "paired_vs_moe": {name: _paired_interval(series, daily_scores["moe"])
                                for name, series in daily_scores.items()},
              "test_dates": protocol["folds"][-1]["segments"]["test"],
              "label": protocol["label"], "feature_contract": protocol["feature_contract"],
              "scope": protocol["test_scope"]}
    save(root / "result.json", result)
    save(root / "recovery.json", {
        "source_zip_sha256": source_sha256, "source_run": 46643405097,
        "source_artifact": 15488435604, "fits_verified": len(expected),
        "forecast_sets_verified": len(cfg["candidates"]), "retrained": False,
        "scope": "Recovered final result and manifest from preserved forecasts and receipts"
    })
    save(root / "manifest.json", {str(p.relative_to(root)): sha(p)
                                  for p in sorted(root.rglob("*")) if p.is_file()
                                  and "mlruns" not in p.parts and p.name != "manifest.json"})
    verify(root)
    print("Recovered panel finalization without retraining")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-zip", type=Path, required=True)
    args = parser.parse_args()
    digest = hashlib.sha256(args.source_zip.read_bytes()).hexdigest()
    if digest != "26fc8f74bb8ec44fa9cc3a07b8f647d9931a3c61a4c2afaedfc774aed703cd17":
        raise ValueError("Source archive digest differs")
    recover(args.root, digest)


if __name__ == "__main__":
    main()
