#!/usr/bin/env python3
"""Train official M²FMoE or the registered MIRA innovation model on one full reservoir roster.

Requires MIRA commit ca28389a858c164e53d8a6ac769eaf9dbbaf4ac0 on PYTHONPATH
and the authors' local source tree at commit f306df4f186594dfedd2f856b2d8a67ab8e678c8.
Use one invocation per reservoir. A restart with the same arguments keeps completed
seed results. An incomplete seed restarts from its initial weights.
"""
import argparse
import hashlib
import importlib.util
import inspect
import json
import platform
import random
from pathlib import Path

import numpy as np
import pywt
import torch
from filelock import FileLock
from torch.nn import functional as F

from financial_ts import hydrology_protocol as hydro
from financial_ts import m2f_experiment as experiment


MIRA_COMMIT = "ca28389a858c164e53d8a6ac769eaf9dbbaf4ac0"
CORE_SHA256 = "8ca3ecce489bfd0c6faa8858436dc47d0b755fcb990f7f46bc71a1c9e790ff83"
EXPERIMENT_SHA256 = "2077a9e2535311a8f07ee866275cc1bfc0c54dde15ab48a2344d3086a10bf4a3"
HYDRO_SHA256 = "997fb12c53fc14c7b41839d4d3fd2c973a76fdc69c97a969129eee58544650bf"
# Appendix C, Table 5. Columns are hidden width, alignment/consistency, diversity.
SETTINGS = {
    "Almaden": (64, .05, .05), "Coyote": (64, .10, .10), "Lexington": (64, .50, .10),
    "Stevens_Creek": (256, .05, .05), "Vasona": (64, .05, .05),
}
BATCH = 48
FIRST_ELIGIBLE_EPOCH = 20  # zero-based in the public trainer


INNOVATION_SHA256 = "2a87090cf9e1fd39133939cf25f710cd63f1ce7a7b41d0c9182bfb00869a0136"
FINANCIAL_SHA256 = "8bc39bb74d44a12f9511dd6ed1e6e5642f5e00832ef72ad22a0d444a284867fb"
CANDIDATE_CONFIG = {"width": 32, "scales": [12, 24, 72, 360]}
BASELINE = "official_m2fmoe"


def load_source(root, model_name=BASELINE):
    sources = [(experiment.__file__, EXPERIMENT_SHA256), (hydro.__file__, HYDRO_SHA256)]
    if model_name == BASELINE:
        core = root / "model" / "M2FMoE.py"
        sources.append((core, CORE_SHA256))
    else:
        from financial_ts.architectures import financial, innovation
        sources.extend([(inspect.getfile(innovation.InnovationRouterEncoder), INNOVATION_SHA256),
                        (financial.__file__, FINANCIAL_SHA256)])
    for path, digest in sources:
        if hydro.sha256_file(path) != digest:
            raise ValueError(f"File differs from the pinned source: {path}")
    if model_name != BASELINE:
        return None  # The PR's registered builder instantiates the checked architecture.
    spec = importlib.util.spec_from_file_location("official_m2fmoe", core)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.M2FMoE


class FullRoster:
    """Duck-typed adapter for the PR's disk-backed CWT cache."""
    def __init__(self, path, digest):
        self.data = hydro.load_prepared(path, expected_sha256=digest)
        self.artifact_sha256 = digest
        self.metadata = self.data.metadata
        name = self.metadata["reservoir"]
        spec = hydro.RESERVOIRS[name]
        if (self.metadata["profile"] != "paper_reconstructed"
                or self.metadata["dataset_zip_sha256"] != hydro.DATASET_SHA256
                or self.metadata["m2fmoe_code_commit"] != hydro.M2FMOE_COMMIT
                or self.metadata["sampling"]["normal_samples"] != spec.normal_samples
                or self.metadata["sampling"]["oversampling_percent"] != spec.paper_oversampling_percent
                or len(self.origins("train")) != self.metadata["sampling"]["total_samples"]
                or len(self.origins("valid")) != 60 or len(self.origins("test")) != 1086):
            raise ValueError("Expected the complete paper_reconstructed reservoir artifact")
        for split in ("train", "valid", "test"):
            digest = hashlib.sha256(self.origins(split).astype("<i8").tobytes()).hexdigest()
            if digest != self.metadata["origin_audit"][split]["origin_array_sha256"]:
                raise ValueError(f"Unexpected {split} origin roster")
    def batch(self, split, indices):
        return self.data.windows(split, indices)
    def origins(self, split):
        return self.data.origins(split)


def cache_for(roster, split, location, model_name=BASELINE):
    if model_name != BASELINE:
        return None
    location.mkdir(parents=True, exist_ok=True)
    with FileLock(str(location / f"{roster.artifact_sha256}-{split}.lock")):
        return experiment.ensure_cwt_cache(roster, split, location, BATCH)[:2]


def batches(roster, split, cache, device, batch_size):
    if cache is not None:
        power, frequencies = cache
        freq = torch.as_tensor(frequencies, dtype=torch.float32, device=device)
    for first in range(0, len(roster.origins(split)), batch_size):
        select = slice(first, first + batch_size)
        x, y = roster.batch(split, select)
        power_batch, frequency_batch = None, None
        if cache is not None:
            power_batch = torch.from_numpy(np.array(power[select], copy=True)).to(device)
            frequency_batch = freq.expand(len(x), -1, -1)
        yield torch.from_numpy(x).to(device), power_batch, frequency_batch, torch.from_numpy(y).to(device)


@torch.no_grad()
def forecast(model, roster, split, cache, device, model_name=BASELINE):
    model.eval()
    truth, estimated = [], []
    for x, power, freq, y in batches(roster, split, cache, device, 1 if split == "test" else BATCH):
        predicted = experiment._forward(model, model_name, x, power, freq)[0]
        if predicted.shape != y.shape or not torch.isfinite(predicted).all():
            raise ValueError(f"Invalid {split} forecast")
        # The released scaler denormalizes float32 tensors before returning numpy.
        estimated.append((predicted * roster.data.scaler_std + roster.data.scaler_mean).cpu().numpy())
        truth.append((y * roster.data.scaler_std + roster.data.scaler_mean).cpu().numpy())
    return np.concatenate(estimated), np.concatenate(truth)


def score_and_save(path, roster, split, prediction, target):
    origins = roster.origins(split)
    np.savez_compressed(path, prediction=prediction, target=target, origins=origins,
                        timestamps=roster.data.timestamps[origins])
    return {f"{hours}h": hydro.rolling_metrics(prediction, target, hours) for hours in (8, 72)}


def train_seed(cls, roster, train_cache, valid_cache, args, seed, out):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    width, alignment_weight, diversity_weight = SETTINGS[roster.metadata["reservoir"]]
    if args.model == BASELINE:
        model = cls(seq_len=360, enc_in=1, pre_len=72, dec_in=1, dropout_rate=args.dropout,
                    expert_num=3, num_scales=16, resolution_size=[12, 24], use_revin=False,
                    hidden_dim=width, moe_hidden_dim=1, ts_ratio=.1)
    else:
        model = experiment.build_model("innovation", seed, {"candidate": CANDIDATE_CONFIG}, None)
    model = model.to(args.device, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    best, best_epoch, stale = float("inf"), None, 0
    checkpoint = out / "best.pt"
    history = []
    for epoch in range(args.epochs):
        model.train()
        loss_total = torch.zeros((), device=args.device, dtype=torch.float64)
        for x, power, freq, y in batches(roster, "train", train_cache, args.device, BATCH):
            optimizer.zero_grad()
            prediction, alignment, diversity = experiment._forward(model, args.model, x, power, freq)
            loss = F.mse_loss(prediction, y, reduction="sum")
            if args.model == BASELINE:
                loss = loss + alignment_weight * alignment + diversity_weight * diversity
            loss.backward()
            optimizer.step()
            loss_total += loss.detach()
        raw, target = forecast(model, roster, "valid", valid_cache, args.device, args.model)
        clamped = np.maximum(raw, 0)
        # Same float32 summed selection loss as the release; no test-based selection.
        val_sse = float(torch.sum((torch.from_numpy(clamped - target).to(args.device)) ** 2).item())
        if not np.isfinite(val_sse) or not np.isfinite(loss_total.item()):
            raise FloatingPointError("Nonfinite epoch statistic")
        history.append({"epoch": epoch + 1, "train_loss_sum": loss_total.item(),
                        "validation_sse": val_sse, "lr": optimizer.param_groups[0]["lr"]})
        experiment.write_json(out / "history.json", history)
        print(json.dumps({"reservoir": roster.metadata["reservoir"], "seed": seed, **history[-1]}),
              flush=True)
        if epoch >= FIRST_ELIGIBLE_EPOCH:
            if val_sse < best:
                best, best_epoch = val_sse, epoch + 1
                torch.save(model.state_dict(), out / "best.partial.pt")
                (out / "best.partial.pt").replace(checkpoint)
            stale = stale + 1 if val_sse > best else 0
            if args.patience and stale >= args.patience:
                break
        # Upstream type4 is applied after an epoch with epoch+1 as argument.
        optimizer.param_groups[0]["lr"] = args.learning_rate * .98 ** epoch
    model.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=True))
    raw, target = forecast(model, roster, "valid", valid_cache, args.device, args.model)
    validation = score_and_save(out / "valid.npz", roster, "valid", np.maximum(raw, 0), target)
    test_cache = cache_for(roster, "test", args.cache_dir, args.model)
    raw, target = forecast(model, roster, "test", test_cache, args.device, args.model)
    test = score_and_save(out / "test.npz", roster, "test", raw, target)
    return {"model": args.model, "seed": seed, "best_epoch": best_epoch, "best_validation_sse": best,
            "epochs_completed": len(history), "validation": validation, "test": test,
            "file_sha256": {p: hydro.sha256_file(out / p) for p in
                            ("best.pt", "history.json", "valid.npz", "test.npz")}}


def run(args):
    torch.set_num_threads(args.threads)
    cls = load_source(args.official_source, args.model)
    roster = FullRoster(args.prepared, args.prepared_sha256)
    name = roster.metadata["reservoir"]
    config = {"model": args.model, "reservoir": name, "mira_commit": MIRA_COMMIT,
              "source_commit": hydro.M2FMOE_COMMIT if args.model == BASELINE else MIRA_COMMIT,
              "core_sha256": CORE_SHA256 if args.model == BASELINE else INNOVATION_SHA256, "runner_sha256": hydro.sha256_file(__file__),
              "prepared_sha256": args.prepared_sha256, "data_metadata": roster.metadata,
              "epochs": args.epochs,
              "patience": args.patience, "dropout": args.dropout, "learning_rate": args.learning_rate,
              "optimizer": "Adam", "batch_size": BATCH, "shuffle": False,
              "schedule": "upstream type4 post-epoch", "seeds": args.seeds,
              "first_eligible_epoch_one_based": FIRST_ELIGIBLE_EPOCH + 1,
              "evaluation": "original float32 units; validation clipped at zero; test raw; prefixes 8,72",
              "device": args.device, "threads": args.threads, "python": platform.python_version(),
              "torch": str(torch.__version__), "cuda": torch.version.cuda, "numpy": np.__version__,
              "pywavelets": pywt.__version__, "device_name": torch.cuda.get_device_name(args.device)
              if torch.device(args.device).type == "cuda" else "CPU"}
    if args.model == BASELINE:
        config["paper_table5_width_alignment_diversity"] = list(SETTINGS[name])
    else:
        config["candidate"] = dict(CANDIDATE_CONFIG, detrend="affine", routing="dynamic",
                                   value_mode="raw", layers=1, dropout=0., auxiliary_losses=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output_dir / "run.lock"), timeout=0):
        protocol = args.output_dir / "protocol.json"
        if protocol.exists() and json.loads(protocol.read_text()) != config:
            raise ValueError("Existing output records a different protocol; select another directory")
        experiment.write_json(protocol, config)
        train_cache = cache_for(roster, "train", args.cache_dir, args.model)
        valid_cache = cache_for(roster, "valid", args.cache_dir, args.model)
        results = []
        for seed in args.seeds:
            out = args.output_dir / f"seed-{seed}"
            out.mkdir(exist_ok=True)
            receipt = out / "result.json"
            if receipt.exists():
                result = json.loads(receipt.read_text())
                if (result["seed"] != seed or any(
                        hydro.sha256_file(out / file) != digest
                        for file, digest in result["file_sha256"].items())):
                    raise ValueError(f"Existing result evidence changed for seed {seed}")
            else:
                result = train_seed(cls, roster, train_cache, valid_cache, args, seed, out)
                experiment.write_json(receipt, result)
            results.append(result)
        metrics = {split: {horizon: {metric: float(np.mean([
            result[split][horizon][metric] for result in results]))
            for metric in ("rmse", "mape")} for horizon in ("8h", "72h")}
            for split in ("validation", "test")}
        experiment.write_json(args.output_dir / "summary.json",
                              {"model": args.model, "reservoir": name, "seeds": args.seeds, "arithmetic_mean": metrics,
                               "results": results, "protocol_sha256": hydro.sha256_file(protocol)})
        return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[BASELINE, "mira_innovation"], default=BASELINE)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--prepared-sha256", required=True, help="Full NPZ hash from preparation manifest")
    parser.add_argument("--official-source", type=Path, help="Pinned M²FMoE checkout for the official baseline")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, help="Disk cache for the official CWT inputs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1010, 1011, 1012, 1013, 1014],
                        help="Declared run seeds; the release hardcodes 1010 and the paper omits its list")
    parser.add_argument("--epochs", type=int, default=60,
                        help="Public code default 60. The paper allows up to 100.")
    parser.add_argument("--patience", type=int, default=0,
                        help="0 disables early stopping as in the default release")
    parser.add_argument("--learning-rate", type=float, choices=[.001, .0005], default=.001)
    parser.add_argument("--dropout", type=float, choices=[0., .1, .2], default=0.)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=1)
    options = parser.parse_args()
    if options.model == BASELINE and (options.official_source is None or options.cache_dir is None):
        parser.error("official_m2fmoe requires --official-source and --cache-dir")
    if options.model == "mira_innovation" and options.dropout != 0.0:
        parser.error("The registered MIRA innovation architecture uses dropout 0")
    if not 21 <= options.epochs <= 100 or options.patience < 0 or options.threads < 1:
        parser.error("epochs must be 21–100, patience nonnegative and threads positive")
    if len(set(options.seeds)) != len(options.seeds) or any(s < 0 or s >= 2**32 for s in options.seeds):
        parser.error("seeds must be unique 32-bit unsigned integers")
    print(json.dumps(run(options), indent=2))
