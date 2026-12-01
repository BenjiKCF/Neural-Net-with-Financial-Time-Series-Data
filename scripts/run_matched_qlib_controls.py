"""Matched historical Qlib-feature controls against the retained H2 endpoint roster."""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from qlib.data.dataset.handler import DataHandlerLP
from sklearn.linear_model import Ridge

from financial_ts.hpo import _labels, _paired_interval, _score, prepare_dataset
from financial_ts.workflow import _provider_fingerprint


def frame(dataset, segment, learning):
    # Qlib's list-of-groups selection is incompatible with the pinned
    # pandas MultiIndex path. Single groups are the supported flat view.
    key = DataHandlerLP.DK_L if learning else DataHandlerLP.DK_I
    features = dataset.handler.fetch(dataset.segments[segment], col_set="feature", data_key=key)
    if not features.index.is_unique:
        raise ValueError("Duplicate control endpoints")
    if not learning:
        return features
    labels = dataset.handler.fetch(dataset.segments[segment], col_set="label", data_key=key)
    if not labels.index.is_unique or not labels.index.equals(features.index):
        raise ValueError("Control features and labels have different ordered endpoints")
    return pd.concat({"feature": features, "label": labels}, axis=1)


def align(score, reference):
    if not score.index.is_unique or not reference.index.is_unique:
        raise ValueError("Duplicate forecast endpoints")
    if not reference.index.isin(score.index).all():
        raise ValueError("Control misses retained MIRA endpoints")
    return score.reindex(reference.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    protocol = json.loads((args.reference / "protocol.json").read_text())
    result = json.loads((args.reference / "result.json").read_text())
    if _provider_fingerprint(args.provider) != protocol["provider"]:
        raise ValueError("Provider differs from H2")
    fold = protocol["folds"][-1]
    dataset = prepare_dataset(args.provider, fold, root)
    train, valid = (frame(dataset, s, True) for s in ("train", "valid"))
    x, y = train["feature"], train["label"].iloc[:, 0]
    vx, vy = valid["feature"], valid["label"].iloc[:, 0]
    if not np.isfinite(x.to_numpy()).all() or not np.isfinite(vx.to_numpy()).all():
        raise ValueError("Nonfinite training factors")
    if not np.isfinite(y).all() or not np.isfinite(vy).all():
        raise ValueError("Nonfinite training labels")
    models = {}
    # Fixed LightGBM recipe, validation L2 early stopping; not the official
    # Alpha158 leaderboard workflow, and not equal-FLOP to neural training.
    tree = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=31,
                             min_child_samples=30, n_jobs=2, random_state=42,
                             verbosity=-1, deterministic=True, force_col_wise=True)
    tree.fit(x, y, eval_set=[(vx, vy)], callbacks=[lgb.early_stopping(30, verbose=False)])
    models["lightgbm"] = tree
    # Choose ridge shrinkage solely on the final registered validation panel.
    candidates = []
    for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
        ridge = Ridge(alpha=alpha).fit(x, y)
        metrics, _, _ = _score(pd.Series(ridge.predict(vx), index=vx.index), vy)
        candidates.append((float(metrics["rank_ic"]), alpha, ridge))
    best = max(candidates, key=lambda item: (item[0], -item[1]))
    models["ridge"] = best[2]
    lock = {"fold": fold, "lightgbm_best_iteration": tree.best_iteration_,
            "ridge_alpha": best[1],
            "ridge_validation": [{"rank_ic": a, "alpha": b} for a, b, _ in candidates]}
    (root / "selection.json").write_text(json.dumps(lock, indent=2) + "\n")
    # Do not load evaluation features until both recipes have been fixed.
    del dataset, train, valid, x, y, vx, vy
    evaluation = prepare_dataset(args.provider, fold, root, evaluation=True)
    test = frame(evaluation, "test", False)
    labels = _labels(evaluation, "test")
    name = result["selected"]
    reference = pd.read_csv(args.reference / f"test-{name}.csv.gz",
                            parse_dates=["datetime"], dtype={"instrument": str})
    reference = reference.set_index(["datetime", "instrument"])
    observed = labels.reindex(reference.index)
    if not np.allclose(observed.to_numpy(), reference.label.to_numpy(),
                       rtol=1e-7, atol=1e-10, equal_nan=True):
        raise ValueError("Retained labels differ")
    base_metrics, base_daily, _ = _score(reference.score, observed)
    summary = {"provider": protocol["provider"], "label": protocol["label"],
               "test_segments": fold["segments"], "reference": name,
               "scope": "Same H2 provider, final fold, labels and test endpoint roster; "
                        "157 factors, not official full Alpha158. H2 ensemble versus single "
                        "fixed tree and selected ridge; not matched compute or fresh test.",
               "metrics": {"mira_h2": base_metrics}, "comparisons": {},
               "inference_rows": len(test), "reference_rows": len(reference)}
    for key, model in models.items():
        scores = align(pd.Series(model.predict(test), index=test.index), reference)
        metrics, daily, joined = _score(scores, observed)
        joined.to_csv(root / f"{key}-predictions.csv.gz", compression="gzip")
        daily.to_csv(root / f"{key}-daily.csv")
        summary["metrics"][key] = metrics
        summary["comparisons"][key] = _paired_interval(base_daily.rank_ic, daily.rank_ic)
    (root / "result.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
