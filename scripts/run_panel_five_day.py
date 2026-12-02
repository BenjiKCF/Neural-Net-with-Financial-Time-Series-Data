"""Independent common-roster five-day panel comparison on the frozen MIRA provider."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from qlib.data.dataset.handler import DataHandlerLP
from torch.nn import functional as F

from financial_ts.architectures.financial import (
    MultiScaleResidualMixerEncoder,
    RegimeLinearMoEEncoder,
)
from financial_ts.architectures.panel_regime import (
    MultiscaleLinear,
    PanelRegimeForecaster,
    rank_position_loss,
)
from financial_ts.hpo import _paired_interval, _score
from financial_ts.model import _Windows
from financial_ts.part4_data import make_part4_folds, prepare_part4_dataset
from financial_ts.workflow import _provider_fingerprint, _read_calendar, _json_ready


def save(path, value):
    path.write_text(json.dumps(_json_ready(value), indent=2, allow_nan=False, default=str) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel(dataset, segment, cfg):
    sampler = dataset.prepare(segment, col_set="feature", data_key=DataHandlerLP.DK_I,
                              dtype=np.float32)
    sampler.config(fillna_type="none")
    idx = sampler.get_index()
    if idx.has_duplicates or "datetime" not in idx.names:
        raise ValueError("Invalid panel endpoints")
    windows = _Windows(sampler, cfg["d_feat"])
    x = torch.empty((len(idx), cfg["sequence_length"], cfg["d_feat"]))
    padding = torch.empty(x.shape[:2], dtype=torch.bool)
    for i in range(len(idx)):
        x[i], padding[i] = windows[i]
    labels = dataset.handler.fetch(dataset.segments[segment], col_set="label",
                                   data_key=DataHandlerLP.DK_I)
    if labels.index.has_duplicates or "return_5d" not in labels:
        raise ValueError("Expected explicitly named five-day labels")
    y = labels["return_5d"].reindex(idx).rename("label")
    dates = idx.get_level_values("datetime")
    groups = [np.flatnonzero(dates == day) for day in dates.unique()]
    return x, padding, y, groups


def network(recipe, cfg):
    arch = recipe["architecture"]
    if arch == "linear":
        return MultiscaleLinear(cfg["d_feat"])
    if arch in {"mixer", "moe"}:
        cls = MultiScaleResidualMixerEncoder if arch == "mixer" else RegimeLinearMoEEncoder
        return cls(d_feat=cfg["d_feat"], d_model=recipe["width"], num_layers=recipe["depth"],
                   nhead=2, dropout=0.0)
    kwargs = {k: v for k, v in recipe.items() if k not in {"architecture", "loss"}}
    return PanelRegimeForecaster(d_feat=cfg["d_feat"], mode=arch, **kwargs)


def predict(model, data, mean, scale):
    x, padding, labels, groups = data
    values = np.empty(len(labels), dtype=np.float64)
    model.eval()
    with torch.inference_mode():
        for ids in groups:
            values[ids] = model(x[ids], padding[ids]).numpy() * scale + mean
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite inference")
    return pd.Series(values, index=labels.index, name="score")


def fit(train, valid, recipe, cfg, seed, folder):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = network(recipe, cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])
    x, padding, labels, groups = train
    raw = labels.to_numpy()
    finite = np.isfinite(raw)
    mean, scale = float(raw[finite].mean()), float(raw[finite].std())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid train target scale")
    targets = torch.tensor((raw - mean) / scale, dtype=torch.float32)
    best, history, best_state = None, [], None
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        steps = 0
        for p in rng.permutation(len(groups)):
            ids = groups[p]
            # Keep all stocks in the forward pass; labels only mask the loss.
            mask = torch.isfinite(targets[ids])
            if not mask.any():
                continue
            optimizer.zero_grad(set_to_none=True)
            pred = model(x[ids], padding[ids])[mask]
            target = targets[ids][mask]
            loss = (rank_position_loss(pred, target, cfg["tail_weight"], cfg["ic_weight"])
                    if recipe["loss"] == "rank" else F.mse_loss(pred, target))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            steps += 1
        prediction = predict(model, valid, mean, scale)
        metrics, _, _ = _score(prediction, valid[2])
        rank = metrics["rank_ic"]
        if rank is None or not np.isfinite(rank):
            raise ValueError("Undefined validation Rank IC")
        history.append({"epoch": epoch, "optimizer_steps": steps, "metrics": metrics})
        if best is None or rank > best["metrics"]["rank_ic"]:
            best = history[-1]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    folder.mkdir(parents=True, exist_ok=False)
    _, daily, joined = _score(predict(model, valid, mean, scale), valid[2])
    joined.to_csv(folder / "validation.csv.gz", compression="gzip")
    daily.to_csv(folder / "validation-daily.csv")
    np.savez_compressed(folder / "weights.npz", **{k: v.numpy() for k, v in best_state.items()})
    receipt = {"recipe": recipe, "seed": seed, "target_mean": mean, "target_scale": scale,
               "best": best, "history": history, "parameters": sum(p.numel() for p in model.parameters()),
               "weights_sha256": sha(folder / "weights.npz")}
    save(folder / "fit.json", receipt)
    return receipt


def restore(folder, recipe, cfg):
    receipt = json.loads((folder / "fit.json").read_text())
    if receipt["recipe"] != recipe or sha(folder / "weights.npz") != receipt["weights_sha256"]:
        raise ValueError("Fit identity or checkpoint hash differs")
    model = network(recipe, cfg)
    with np.load(folder / "weights.npz", allow_pickle=False) as arrays:
        expected = model.state_dict()
        if set(arrays.files) != set(expected):
            raise ValueError("Weight keys differ")
        state = {}
        for key, value in expected.items():
            arr = arrays[key]
            if arr.shape != tuple(value.shape) or not np.isfinite(arr).all():
                raise ValueError("Invalid weight array")
            state[key] = torch.from_numpy(arr)
        model.load_state_dict(state)
    return model, receipt["target_mean"], receipt["target_scale"]


def run(provider, root, cfg, reference):
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(cfg["num_threads"])
    torch.use_deterministic_algorithms(True)
    old = json.loads(reference.read_text())
    fingerprint = _provider_fingerprint(provider)
    if fingerprint != old["provider"] or cfg["release"] != old["config"]["release"]:
        raise ValueError("Provider does not match the frozen H2 snapshot")
    folds = make_part4_folds(_read_calendar(provider), cfg)
    config = {**cfg, "output_dir": str(root)}
    protocol = {"config": cfg, "provider": fingerprint, "folds": folds,
                "label": "Ref($close, -6) / Ref($close, -1) - 1",
                "feature_contract": "157 OHLCV factors; local panel-derived context; not paper Alpha158+63",
                "selection": "Mean validation daily Rank IC across folds/seeds; test never reranks",
                "test_scope": "Previously inspected historical dates; exploratory, not prospective",
                "torch": torch.__version__}
    save(root / "protocol.json", protocol)
    rows = []
    for fold in folds:
        dataset, task = prepare_part4_dataset(provider, fold, config)
        save(root / (fold["id"] + "-tuning-task.json"), task)
        train, valid = (panel(dataset, name, cfg) for name in ("train", "valid"))
        for name, recipe in cfg["candidates"].items():
            for seed in cfg["seeds"]:
                folder = root / "fits" / fold["id"] / name / str(seed)
                fit_result = fit(train, valid, recipe, cfg, seed, folder)
                rows.append({"fold": fold["id"], "model": name, "seed": seed,
                             "rank_ic": fit_result["best"]["metrics"]["rank_ic"],
                             "parameters": fit_result["parameters"]})
                print(name, fold["id"], seed, rows[-1]["rank_ic"], flush=True)
        del dataset, train, valid
    ranking = pd.DataFrame(rows).groupby("model").agg(
        validation_rank_ic=("rank_ic", "mean"), parameters=("parameters", "first")
    ).reset_index().sort_values(["validation_rank_ic", "parameters", "model"],
                                ascending=[False, True, True])
    selected = ranking.iloc[0]["model"]
    save(root / "selection_lock.json", {"selected": selected, "ranking": ranking.to_dict("records"),
                                       "seeds": cfg["seeds"]})
    pd.DataFrame(rows).to_csv(root / "validation.csv", index=False)
    final = folds[-1]
    dataset, task = prepare_part4_dataset(provider, final, config, evaluation=True)
    save(root / "evaluation-task.json", task)
    test = panel(dataset, "test", cfg)
    results, daily_scores = {}, {}
    for name, recipe in cfg["candidates"].items():
        predictions = []
        for seed in cfg["seeds"]:
            model, mean, scale = restore(root / "fits" / final["id"] / name / str(seed), recipe, cfg)
            predictions.append(predict(model, test, mean, scale))
        ensemble = pd.concat(predictions, axis=1).mean(1)
        metrics, daily, joined = _score(ensemble, test[2])
        joined.to_csv(root / (name + "-test.csv.gz"), compression="gzip")
        daily.to_csv(root / (name + "-daily.csv"))
        results[name], daily_scores[name] = metrics, daily.rank_ic
    zero, _, _ = _score(pd.Series(0.0, index=test[2].index), test[2])
    results["zero_return"] = zero
    summary = {"selected": selected, "metrics": results, "validation": ranking.to_dict("records"),
               "paired_vs_moe": {name: _paired_interval(series, daily_scores["moe"])
                                  for name, series in daily_scores.items()},
               "test_dates": final["segments"]["test"], "label": protocol["label"],
               "feature_contract": protocol["feature_contract"], "scope": protocol["test_scope"]}
    save(root / "result.json", summary)
    save(root / "manifest.json", {str(p.relative_to(root)): sha(p)
                                for p in sorted(root.rglob("*")) if p.is_file()
                                and "mlruns" not in p.parts and p.name != "manifest.json"})
    verify(root)
    print(json.dumps(_json_ready(summary), indent=2, allow_nan=False), flush=True)


def verify(root):
    manifest = json.loads((root / "manifest.json").read_text())
    for name, checksum in manifest.items():
        if sha(root / name) != checksum:
            raise ValueError(f"Artifact hash differs: {name}")
    result = json.loads((root / "result.json").read_text())
    lock = json.loads((root / "selection_lock.json").read_text())
    protocol = json.loads((root / "protocol.json").read_text())
    cfg = protocol["config"]
    rows = pd.read_csv(root / "validation.csv")
    if len(rows) != len(cfg["seeds"]) * len(cfg["candidates"]) * len(protocol["folds"]):
        raise ValueError("Incomplete validation fit roster")
    if rows.duplicated(["fold", "model", "seed"]).any():
        raise ValueError("Duplicate validation fit")
    rank = rows.groupby("model").rank_ic.mean()
    params = rows.groupby("model").parameters.first()
    expected = sorted(rank.index, key=lambda n: (-rank[n], params[n], n))[0]
    if lock["selected"] != expected or result["selected"] != expected:
        raise ValueError("Validation-only selection does not reproduce")
    reference = None
    daily = {}
    for name in cfg["candidates"]:
        df = pd.read_csv(root / (name + "-test.csv.gz"), parse_dates=["datetime"],
                         dtype={"instrument": str}).set_index(["datetime", "instrument"])
        if df.index.has_duplicates or not np.isfinite(df.score).all():
            raise ValueError("Invalid evaluation endpoint or forecast")
        if reference is None:
            reference = df.label
        elif not df.index.equals(reference.index) or not np.array_equal(
            df.label.to_numpy(), reference.to_numpy(), equal_nan=True
        ):
            raise ValueError("Models have different test labels or endpoints")
        metrics, day, _ = _score(df.score, df.label)
        daily[name] = day.rank_ic
        for key in ("ic", "rank_ic", "rmse", "mae"):
            if not np.isclose(metrics[key], result["metrics"][name][key], rtol=1e-7, atol=1e-10):
                raise ValueError(f"Metric did not reproduce: {name} {key}")
    for name, series in daily.items():
        paired = _paired_interval(series, daily["moe"])
        for key in ("mean_difference", "lower_95", "upper_95"):
            if not np.isclose(paired[key], result["paired_vs_moe"][name][key], atol=1e-9):
                raise ValueError("Paired comparison does not reproduce")
    print("Verified complete panel evidence, prediction metrics, selection and common roster")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path(
        "reports/hyperparameter_search/stage2_20261130/protocol.json"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(args.output)
    else:
        if args.provider is None or args.config is None:
            parser.error("--provider and --config are required for training")
        run(args.provider, args.output, json.loads(args.config.read_text()), args.reference)


if __name__ == "__main__":
    main()
