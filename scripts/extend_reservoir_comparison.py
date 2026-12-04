"""Replay a frozen reservoir recipe on a later calendar period without updating it."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import audit_reservoir_modal as audit
import numpy as np
import pandas as pd
import run_official_reservoir as official
import run_reservoir_math as campaign
import torch
from financial_ts.hydrology_protocol import (
    RESERVOIRS,
    rolling_metrics,
    sha256_file,
    verify_archive,
)
from financial_ts.reservoir_bootstrap import synchronized_rmse_ratios
from threadpoolctl import threadpool_limits

START = np.datetime64("2019-07-01T00:30:00", "s")
END = np.datetime64("2020-06-22T23:30:00", "s")
SEED = 1010
EXPECTED_ORIGINS = 1066


def period(archive, name, prepared):
    spec = RESERVOIRS[name]
    with ZipFile(archive) as source:
        content = source.read(spec.member)
    if hashlib.sha256(content).hexdigest() != spec.member_sha256:
        raise ValueError(f"Wrong sensor bytes for {name}")
    frame = pd.read_csv(io.BytesIO(content), sep="\t")
    times = pd.to_datetime(frame["TSC_TSTAMP_UTC"]).to_numpy(dtype="datetime64[s]")
    subset = (times >= prepared.timestamps[0]) & (times <= END)
    values = frame["TSC_VALUE_F"].to_numpy(dtype=np.float64)[subset]
    times = times[subset]
    if not (times[-1] == END and np.all(np.diff(times) == np.timedelta64(1, "h"))
            and np.array_equal(times[:len(prepared.values)], prepared.timestamps)
            and np.array_equal(values[:len(prepared.values)], prepared.values)):
        raise ValueError(f"Source calendar changed for {name}")
    first = int(np.searchsorted(times, START))
    origins = np.arange(first, len(values) - 72 + 1, 8, dtype=np.int64)
    if not (len(origins) == EXPECTED_ORIGINS and times[origins[0]] == START
            and times[origins[-1] + 71] == END):
        raise ValueError("Forward replication calendar differs")
    observed = values[origins[:, None] + np.arange(-360, 0)]
    truth = values[origins[:, None] + np.arange(72)]
    if not np.isfinite(observed).all() or not np.isfinite(truth).all():
        raise ValueError("Nonfinite forward window")
    return origins, times[origins], observed, truth


def canonical(raw, prepared):
    scaled = ((raw - prepared.scaler_mean) / prepared.scaler_std).astype(np.float32)
    return (torch.from_numpy(scaled) * prepared.scaler_std + prepared.scaler_mean).numpy()


def get_official(path, expected_digest, site, source, roster):
    if sha256_file(path) != expected_digest:
        raise ValueError("Official archive differs from its independent GitHub artifact digest")
    with ZipFile(path) as archive:
        record = json.loads(archive.read("verified/verification.json"))
        protocol = json.loads(archive.read("verified/protocol.json"))
        for filename, value in record["published_files"].items():
            if hashlib.sha256(archive.read("verified/" + filename)).hexdigest() != value:
                raise ValueError("Official archive member digest differs for " + filename)
        if not (record["verified"] and record["model"] == official.BASELINE
                and record["budget"]["reservoir"] == site and record["budget"]["seeds"] == [SEED]
                and protocol["core_sha256"] == official.CORE_SHA256
                and protocol["epochs"] == 60
                and record["paired"]["train_origins"] == roster["train"]
                and record["paired"]["valid_origins"] == roster["valid"]
                and record["paired"]["test_origins"] == roster["test"]
                and record["paired"]["dataset_values"] == roster["values"]):
            raise ValueError("Wrong independently verified official checkpoint or split")
        with np.load(io.BytesIO(archive.read("verified/test_forecasts.npz"))) as data:
            reference = {key: data[key] for key in data}
        state = torch.load(io.BytesIO(archive.read("verified/best.pt")), map_location="cpu", weights_only=True)
    width = official.SETTINGS[site][0]
    cls = official.load_source(source)
    model = cls(seq_len=360, enc_in=1, pre_len=72, dec_in=1, dropout_rate=protocol["dropout"],
                expert_num=3, num_scales=16, resolution_size=[12, 24], use_revin=False,
                hidden_dim=width, moe_hidden_dim=1, ts_ratio=.1)
    model.load_state_dict(state, strict=True)
    model.eval()
    meta = {"archive_sha256": expected_digest, "run_id": record["run_id"], "checkout": record["checkout"],
            "weights_sha256": record["published_files"]["best.pt"], "selected_epoch": record["best_epoch"]}
    return model, meta, reference


@torch.inference_mode()
def official_forecast(model, raw, prepared):
    estimated = []
    for first in range(0, len(raw), official.BATCH):
        normalized = ((raw[first:first + official.BATCH] - prepared.scaler_mean)
                      / prepared.scaler_std).astype(np.float32)
        x = torch.from_numpy(normalized[..., None])
        power, frequencies = official.experiment.cwt_features(x)
        power = torch.from_numpy(power)
        frequencies = torch.from_numpy(frequencies)[None]
        # The original official runner predicts test windows with batch size one.
        for i in range(len(x)):
            forecast = official.experiment._forward(model, official.BASELINE, x[i:i+1],
                                                    power[i:i+1], frequencies)[0]
            estimated.append((forecast[0, :, 0] * prepared.scaler_std + prepared.scaler_mean).numpy())
    return np.stack(estimated)


def compare_old(forecast, prepared, ref):
    if not (np.array_equal(ref["origins"], prepared.test_origins)
            and np.array_equal(ref["timestamps"], prepared.timestamps[prepared.test_origins])):
        raise ValueError("Published original-period coordinates differ")
    original = audit.matrix(ref["prediction"])
    if forecast.shape != original.shape or not np.allclose(forecast, original, atol=.002, rtol=0):
        raise ValueError(f"Old prediction replay failed: maximum absolute discrepancy {np.max(abs(forecast-original))}")
    return float(np.max(np.abs(forecast - original)))


def forecasts_metrics(pred, truth):
    return {str(h): rolling_metrics(pred, truth, h) for h in (8, 72)}


def evaluate(args):
    verify_archive(args.archive)
    digest = sha256_file(args.lock)
    lock = json.loads(args.lock.read_text())
    if digest != args.lock_sha256 or lock["sources"] != campaign.source_identity():
        raise ValueError("Frozen recipe or sources differ")
    confirm = None
    if args.confirmation_lock is not None:
        from register_reservoir_confirmation import fit_confirmation, read_lock

        confirm = read_lock(args.confirmation_lock, args.confirmation_lock_sha256)
    weights = {key: weight for key, weight in lock["weights"].items() if weight}
    controls = {site: (Path(path), checksum) for site, path, checksum in args.official}
    if len(controls) != len(args.official) or not controls.keys() <= RESERVOIRS.keys():
        raise ValueError("Invalid official site list")
    summary = {"period": [str(START), str(END)], "stride_hours": 8, "seed": SEED,
               "stage1_lock_sha256": digest, "confirmation_lock_sha256": args.confirmation_lock_sha256,
               "primary": "confirmation" if confirm is not None else "stage1",
               "official_sites": list(controls), "source_archive_sha256": lock["archive_sha256"], "sites": {}}
    if args.old_parity_only:
        if not controls:
            raise ValueError("Supply at least one official artifact for old-period parity")
        args.output.mkdir(parents=True, exist_ok=True)
        for site, (path, checksum) in controls.items():
            p, identity = campaign.read_site(args.data_dir, site)
            if identity != lock["sites"][site]:
                raise ValueError("Roster differs from frozen recipe")
            model, meta, prior = get_official(path, checksum, site, args.official_source, identity)
            obs = p.values[p.test_origins[:, None] + np.arange(-360, 0)]
            estimated = official_forecast(model, obs, p)
            meta["old_origins_compared"] = len(obs)
            meta["max_absolute_error_old"] = compare_old(estimated, p, prior)
            campaign.dump(args.output / f"{site}-original-parity.json", meta)
        return
    original_receipt = json.loads((args.original_forecasts / f"seed-{SEED}.json").read_text())
    if original_receipt["lock_sha256"] != digest or original_receipt["seed"] != SEED:
        raise ValueError("Original seed receipt differs from frozen recipe")
    args.output.mkdir(parents=True, exist_ok=True)
    receipt_path = args.output / "summary.json"
    if receipt_path.exists():
        previous = json.loads(receipt_path.read_text())
        fields = ("period", "stride_hours", "seed", "stage1_lock_sha256", "confirmation_lock_sha256",
                  "primary", "source_archive_sha256")
        if any(previous[field] != summary[field] for field in fields):
            raise ValueError("A different experiment already uses this output directory")
        summary["sites"] = previous["sites"]
    for site in RESERVOIRS:
        p, identity = campaign.read_site(args.data_dir, site)
        if identity != lock["sites"][site]:
            raise ValueError("Training roster differs from frozen recipe")
        origins, timestamps, new_x, raw_truth = period(args.archive, site, p)
        old_x = p.values[p.test_origins[:, None] + np.arange(-360, 0)]
        prior = summary["sites"].get(site)
        cache = args.output / f"{site}-{SEED}.npz"
        if prior is not None:
            if sha256_file(cache) != prior["forecast_file_sha256"]:
                raise ValueError("Cached target-free forecasts differ from their original receipt")
            if site not in controls:
                continue
            if "official_fit" in prior:
                if controls[site][1] != prior["official_fit"]["archive_sha256"]:
                    raise ValueError("An official control digest has changed")
                continue
            with np.load(cache, allow_pickle=False) as data:
                estimates = {key: data[key] for key in data}
            if not (np.array_equal(estimates["timestamps"], timestamps)
                    and np.array_equal(estimates["origins"], origins)):
                raise ValueError("Later-period cached origins differ")
            result = dict(prior)
            stage1 = estimates["stage1_prediction"]
            prediction = estimates.get("confirmation_prediction", stage1)
        else:
            history = np.concatenate([old_x, new_x]).astype(np.float32)
            train_x, train_y = p.windows("train", scaled=False)
            outputs = campaign.predict_components(train_x[..., 0], train_y[..., 0], history, SEED, weights)
            all_predictions = sum(weights[k] * outputs[k] for k in weights)
            del train_x, train_y, outputs
            original_path = args.original_forecasts / f"{site}-{SEED}.npz"
            if sha256_file(original_path) != original_receipt["sites"][site]["sha256"]:
                raise ValueError("Original forecast receipt differs")
            n = len(old_x)
            with np.load(original_path, allow_pickle=False) as ref:
                replay = compare_old(all_predictions[:n], p, ref)
            stage1 = all_predictions[n:]
            estimates = {"stage1_prediction": stage1, "origins": origins, "timestamps": timestamps}
            prediction = stage1
            if confirm is not None:
                fitted = fit_confirmation(site, p, confirm)
                prediction = np.asarray(fitted.predict(new_x.astype(np.float32)), dtype=np.float64)
                if prediction.shape != stage1.shape or not np.isfinite(prediction).all():
                    raise ValueError("Confirmation prediction has an invalid shape or nonfinite values")
                estimates["confirmation_prediction"] = prediction
                del fitted
            result = {"origins": len(origins), "original_candidate_replay_max_abs": replay}
        if site in controls:
            model, meta, old = get_official(*controls[site], site, args.official_source, identity)
            old_predictions = official_forecast(model, old_x, p)
            result["original_official_replay_max_abs"] = compare_old(old_predictions, p, old)
            result["official_fit"] = meta
            estimates["official_prediction"] = official_forecast(model, new_x, p)
        # Only now score the forward period, after the old-period parity check.
        truth = canonical(raw_truth, p)
        result["stage1"] = forecasts_metrics(stage1, truth)
        if confirm is not None:
            result["confirmation"] = forecasts_metrics(prediction, truth)
        result["persistence"] = forecasts_metrics(np.broadcast_to(new_x[:, -1:], truth.shape), truth)
        result["targets_sha256_float32"] = audit.array_digest(truth, "<f4")
        if site in controls:
            ref_prediction = estimates["official_prediction"]
            result["official"] = forecasts_metrics(ref_prediction, truth)
            result["stage1_paired_intervals"] = {str(k): audit.paired_intervals(stage1, ref_prediction, truth, k)
                                                 for k in audit.BLOCKS}
            if confirm is not None:
                result["confirmation_paired_intervals"] = {
                    str(k): audit.paired_intervals(prediction, ref_prediction, truth, k) for k in audit.BLOCKS
                }
        outfile = args.output / f"{site}-{SEED}.npz"
        np.savez_compressed(outfile, **estimates)
        result["forecast_file_sha256"] = sha256_file(outfile)
        summary["sites"][site] = result
        campaign.dump(args.output / "summary.json", summary)
        print(f"Completed {site}: {len(origins)} later origins", flush=True)
    available = {site for site, result in summary["sites"].items() if "official_fit" in result}
    summary["official_sites"] = sorted(available)
    summary["decision"] = {"status": "incomplete", "missing_official": sorted(RESERVOIRS.keys() - available)}
    if available == RESERVOIRS.keys() and confirm is not None:
        candidates, references, truths = [], [], []
        common_clock = None
        for site in RESERVOIRS:
            prepared, _ = campaign.read_site(args.data_dir, site)
            origins, timestamps, _, raw_truth = period(args.archive, site, prepared)
            with np.load(args.output / f"{site}-{SEED}.npz", allow_pickle=False) as forecasts:
                if (not np.array_equal(timestamps, forecasts["timestamps"])
                        or not np.array_equal(origins, forecasts["origins"])
                        or (common_clock is not None and not np.array_equal(timestamps, common_clock))):
                    raise ValueError("Joint bootstrap requires a shared forecast calendar")
                common_clock = timestamps
                candidates.append(forecasts["confirmation_prediction"])
                references.append(forecasts["official_prediction"])
            truth = canonical(raw_truth, prepared)
            if audit.array_digest(truth, "<f4") != summary["sites"][site]["targets_sha256_float32"]:
                raise ValueError("Joint bootstrap and site evaluation targets differ")
            truths.append(truth)
        summary["synchronized_paired_intervals"] = {
            str(block): synchronized_rmse_ratios(candidates, references, truths, block,
                                                 replicates=audit.REPLICATES, seed=audit.SEED)
            for block in audit.BLOCKS
        }
        decisions = {}
        for horizon in ("8", "72"):
            ratios = [result["confirmation"][horizon]["rmse"] / result["official"][horizon]["rmse"]
                      for result in summary["sites"].values()]
            geometric = float(np.exp(np.mean(np.log(ratios))))
            wins = sum(ratio < 1 for ratio in ratios)
            decisions[horizon] = {"geometric_rmse_ratio": geometric, "site_wins": wins,
                                  "pass": geometric < 1 and wins >= 3}
        summary["decision"] = {"status": "complete", "horizons": decisions,
                               "pass": all(record["pass"] for record in decisions.values())}
    campaign.dump(args.output / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("archive", "data-dir", "original-forecasts", "output", "lock", "official-source"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--confirmation-lock", type=Path)
    parser.add_argument("--confirmation-lock-sha256")

    parser.add_argument("--old-parity-only", action="store_true",
                        help="Replay official weights on original observations; skip the entire later period")
    parser.add_argument("--official", action="append", nargs=3, default=[],
                        metavar=("SITE", "VERIFIED_ZIP", "GITHUB_SHA256"))
    torch.set_num_threads(1)
    with threadpool_limits(1):
        args = parser.parse_args()
        if bool(args.confirmation_lock) != bool(args.confirmation_lock_sha256):
            parser.error("Supply both confirmation lock path and SHA-256")
        evaluate(args)
