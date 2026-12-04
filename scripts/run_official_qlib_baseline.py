"""Run Microsoft's unmodified LightGBM/Alpha158/TopkDropout workflow.

The recipe is pinned separately from the data.  No MIRA handler, scorer,
prediction ranking, timestamp shift, or portfolio strategy enters this run.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "official_qlib"
CONFIG_PATH = CONFIG_DIR / "workflow_config_lightgbm_Alpha158.yaml"
PROVENANCE_PATH = CONFIG_DIR / "provenance.json"


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (dt.datetime, dt.date)):
        return value.isoformat()
    if hasattr(value, "item"):
        return json_ready(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    path.write_text(json.dumps(json_ready(value), indent=2, allow_nan=False) + "\n")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_blob_sha1(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def load_official_config(path=CONFIG_PATH, provenance_path=PROVENANCE_PATH):
    provenance = json.loads(provenance_path.read_text())
    raw = path.read_bytes()
    if git_blob_sha1(raw) != provenance["workflow_git_blob_sha1"]:
        raise ValueError("Vendored official workflow differs from the pinned upstream blob")
    return yaml.safe_load(raw), provenance


def checked_segments(value):
    """Accept explicit chronological segments, without silently inventing dates."""
    if not isinstance(value, dict) or set(value) != {"train", "valid", "test"}:
        raise ValueError("segments must contain exactly train, valid and test")
    parsed = {}
    previous_end = None
    for name in ("train", "valid", "test"):
        bounds = value[name]
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError(f"{name} needs [start, end]")
        start, end = (dt.date.fromisoformat(str(bound)) for bound in bounds)
        if start > end or (previous_end is not None and previous_end >= start):
            raise ValueError("segments must be chronological and nonoverlapping")
        parsed[name] = [start.isoformat(), end.isoformat()]
        previous_end = end
    return parsed


def build_run_config(original, provider, output, threads=2, kernels=1, segments=None):
    if threads < 1 or kernels < 1:
        raise ValueError("threads and kernels must be positive")
    config = copy.deepcopy(original)
    overrides = []

    def record(path, before, after, reason):
        if before != after:
            overrides.append({"path": path, "upstream": before, "effective": after,
                              "reason": reason})

    initialization = config["qlib_init"]
    for key, value in {
        "provider_uri": str(provider.resolve()),
        "kernels": kernels,
        "joblib_backend": "threading",
        "expression_cache": None,
        "dataset_cache": None,
        "exp_manager": {
            "class": "MLflowExpManager", "module_path": "qlib.workflow.expm",
            "kwargs": {"uri": (output / "mlruns").resolve().as_uri(),
                       "default_exp_name": "official_qlib_lightgbm_alpha158"},
        },
    }.items():
        record(f"qlib_init.{key}", initialization.get(key, "<runtime default>"), value,
               "Local provider, bounded feature workers, and local artifact storage")
        initialization[key] = value
    model_kwargs = config["task"]["model"]["kwargs"]
    record("task.model.kwargs.num_threads", model_kwargs["num_threads"], threads,
           "Bound CPU and memory use; predictive hyperparameters unchanged")
    model_kwargs["num_threads"] = threads
    if segments is not None:
        segments = checked_segments(segments)
        dataset_kwargs = config["task"]["dataset"]["kwargs"]
        record("task.dataset.kwargs.segments", dataset_kwargs["segments"], segments,
               "Explicit matched chronological comparison, not the canonical date recipe")
        dataset_kwargs["segments"] = segments
        handler = dataset_kwargs["handler"]["kwargs"]
        for key, value in {
            "start_time": segments["train"][0], "end_time": segments["test"][1],
            "fit_start_time": segments["train"][0], "fit_end_time": segments["train"][1],
        }.items():
            record(f"data_handler_config.{key}", handler[key], value, "Matched segments")
            handler[key] = value
        # The original YAML shares this mapping with the PortAnaRecord config.
        backtest = config["port_analysis_config"]["backtest"]
        for key, value in zip(("start_time", "end_time"), segments["test"]):
            record(f"port_analysis_config.backtest.{key}", backtest[key], value,
                   "Matched test interval")
            backtest[key] = value
    return config, overrides


def provider_fingerprint(provider):
    """Same content/path digest contract used by the MIRA workflow."""
    paths = sorted(set(provider.glob("calendars/*.txt"))
                   | set(provider.glob("instruments/*.txt"))
                   | set(provider.glob("features/*/*.day.bin")))
    if not (provider / "calendars/day.txt").is_file() or not paths:
        raise ValueError("Provider lacks its daily calendar and feature files")
    if not (provider / "instruments/csi300.txt").is_file():
        raise ValueError("The official CSI300 recipe requires instruments/csi300.txt")
    digest = hashlib.sha256()
    size = 0
    for path in paths:
        digest.update(path.relative_to(provider).as_posix().encode() + b"\0")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(block)
                size += len(block)
    return {"sha256": digest.hexdigest(), "file_count": len(paths), "bytes": size}


def validate_calendar(provider, config, matched):
    """Report canonical boundary reuse; enforce label separation for new folds."""
    import numpy as np
    import pandas as pd

    calendar = pd.DatetimeIndex(pd.to_datetime(
        (provider / "calendars/day.txt").read_text().splitlines()))
    if calendar.empty or not calendar.is_monotonic_increasing or not calendar.is_unique:
        raise ValueError("Provider trading calendar must be sorted, nonempty and unique")
    segments = config["task"]["dataset"]["kwargs"]["segments"]
    positions = {}
    for name, (start, end) in segments.items():
        first, last = np.searchsorted(calendar, [pd.Timestamp(start), pd.Timestamp(end)],
                                      side="left")
        last = int(calendar.searchsorted(pd.Timestamp(end), side="right")) - 1
        first = int(first)
        if first > last or first >= len(calendar) or last < 0:
            raise ValueError(f"No provider trading sessions for {name}")
        if pd.Timestamp(start) < calendar[0] or pd.Timestamp(end) > calendar[-1]:
            raise ValueError(f"Provider does not cover the requested {name} date bounds")
        if last + 2 >= len(calendar):
            raise ValueError(f"{name} lacks the two later sessions required by Alpha158 labels")
        positions[name] = (first, last)
    overlaps = []
    for left, right in (("train", "valid"), ("valid", "test")):
        if positions[left][1] + 2 >= positions[right][0]:
            overlaps.append(f"{left} label maturity reaches {right} feature dates")
    if matched and overlaps:
        raise ValueError("Matched folds need two-session label purges: " + "; ".join(overlaps))
    return {
        "calendar_start": str(calendar[0].date()), "calendar_end": str(calendar[-1].date()),
        "label": "Ref($close, -2)/Ref($close, -1) - 1",
        "canonical_boundary_notes": overlaps,
        "boundary_policy": "Preserve official dates verbatim" if not matched else
                           "Require complete label maturity before the next segment",
        "trade_signal_lag_sessions": 1,
        "prediction_timestamp_pre_shift": False,
        "rank_transform_before_backtest": False,
    }


def runtime_evidence(provenance):
    version = importlib.metadata.version("pyqlib")
    if version != provenance["runtime_release"]:
        raise ValueError(f"Expected official pyqlib {provenance['runtime_release']}, got {version}")
    root = Path(importlib.util.find_spec("qlib").origin).parent
    source_files = {}
    for path, expected in provenance["release_source_git_blobs"].items():
        local_path = root / Path(path).relative_to("qlib")
        raw = local_path.read_bytes()
        actual = git_blob_sha1(raw)
        source_files[path] = {"git_blob_sha1": actual, "sha256": hashlib.sha256(raw).hexdigest(),
                              "matches_pinned_release": actual == expected}
        if actual != expected:
            raise ValueError(f"Installed Qlib source differs from pinned official release: {path}")
    versions = {}
    for package in ("pyqlib", "lightgbm", "numpy", "pandas", "scipy", "mlflow", "PyYAML",
                    "scikit-learn", "psutil"):
        versions[package] = importlib.metadata.version(package)
    revision = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
    return {"python": sys.version, "platform": platform.platform(), "packages": versions,
            "qlib_release_sources": source_files, "mira_commit": revision,
            "runner_sha256": sha256_file(Path(__file__)),
            "thread_environment": {key: os.environ.get(key) for key in
                                   ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}


class MemoryMonitor:
    """Record peak process-tree RSS and stop this run before exhausting its budget."""

    def __init__(self, output, limit_gib):
        self.output, self.limit = output, int(limit_gib * 1024**3)
        self.peak = 0
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._monitor, daemon=True)

    def _monitor(self):
        import psutil

        process = psutil.Process()
        while not self.stop_event.is_set():
            try:
                processes = [process] + process.children(recursive=True)
                rss = sum(child.memory_info().rss for child in processes if child.is_running())
                self.peak = max(self.peak, rss)
                if rss > self.limit:
                    write_json(self.output / "failure.json", {
                        "status": "RESOURCE_LIMIT", "utc": utc_now(),
                        "process_tree_rss_bytes": rss, "limit_bytes": self.limit,
                        "reason": "Official workflow exceeded its explicit memory budget",
                    })
                    os._exit(137)
            except psutil.Error:
                pass
            self.stop_event.wait(0.5)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join(timeout=2)


def export_signal_frame(predictions, path):
    """Export original scores/index verbatim; ties and timestamps remain intact."""
    if not predictions.index.is_unique:
        raise ValueError("Official predictions contain duplicate instrument/date endpoints")
    if list(predictions.index.names) != ["datetime", "instrument"]:
        raise ValueError("Unexpected official prediction index contract")
    predictions.to_csv(path, compression="gzip")


def export_results(recorder, output):
    import pandas as pd

    # Download the official pickles instead of reconstructing portfolio reports.
    artifacts = output / "official_artifacts"
    artifacts.mkdir()
    for name in ("pred.pkl", "label.pkl", "sig_analysis", "portfolio_analysis", "params.pkl"):
        recorder.download_artifact(name, str(artifacts))
    predictions = recorder.load_object("pred.pkl")
    export_signal_frame(predictions, output / "predictions.csv.gz")
    labels = recorder.load_object("label.pkl")
    labels.to_csv(output / "labels.csv.gz", compression="gzip")
    ic = recorder.load_object("sig_analysis/ic.pkl")
    ric = recorder.load_object("sig_analysis/ric.pkl")
    pd.concat({"ic": ic, "rank_ic": ric}, axis=1).to_csv(output / "daily_signal_metrics.csv")
    report = recorder.load_object("portfolio_analysis/report_normal_1day.pkl")
    report.to_csv(output / "portfolio_daily.csv")
    risk = recorder.load_object("portfolio_analysis/port_analysis_1day.pkl")
    risk.to_csv(output / "official_risk_analysis.csv")
    positions = recorder.load_object("portfolio_analysis/positions_normal_1day.pkl")
    daily, holdings = [], []
    for date, position in sorted(positions.items()):
        total = position.calculate_value()
        weights = position.get_stock_weight_dict()
        daily.append({"datetime": date, "holdings": len(weights), "nav": total,
                      "cash": position.get_cash(include_settle=True),
                      "gross_exposure": sum(abs(weight) for weight in weights.values()),
                      "net_exposure": sum(weights.values())})
        holdings.extend({"datetime": date, "instrument": instrument, "weight": weight,
                         "amount": position.get_stock_amount(instrument),
                         "close": position.get_stock_price(instrument)}
                        for instrument, weight in sorted(weights.items()))
    exposure = pd.DataFrame(daily).set_index("datetime")
    exposure.to_csv(output / "exposure_daily.csv")
    pd.DataFrame(holdings).to_csv(output / "holdings.csv.gz", index=False, compression="gzip")
    daily_costs = report[["return", "bench", "cost", "turnover"]].copy()
    daily_costs["net_return"] = daily_costs["return"] - daily_costs["cost"]
    daily_costs["net_excess_return"] = daily_costs["net_return"] - daily_costs["bench"]
    daily_costs.to_csv(output / "costs_and_returns.csv")
    return {
        "official_metrics": recorder.list_metrics(),
        "prediction_rows": len(predictions), "backtest_days": len(report),
        "mean_daily_turnover": report["turnover"].mean(),
        "sum_daily_cost_rates": report["cost"].sum(),
        "mean_gross_exposure": exposure["gross_exposure"].mean(),
        "mean_holdings": exposure["holdings"].mean(),
        "cumulative_portfolio_net_return": (1 + daily_costs["net_return"]).prod() - 1,
        "cumulative_benchmark_return": (1 + report["bench"]).prod() - 1,
        "metric_note": "Official annualized excess-return risk statistics are arithmetic; "
                       "cumulative returns here compound daily returns separately.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--kernels", type=int, default=1)
    parser.add_argument("--memory-limit-gib", type=float, default=8.0)
    parser.add_argument("--segments", type=Path,
                        help="Optional JSON/YAML train/valid/test segments; labels need 2-session purges")
    args = parser.parse_args()
    if not 0 < args.memory_limit_gib <= 8.5:
        parser.error("memory-limit-gib must be positive and no greater than 8.5")
    # Set these before importing numpy/LightGBM/Qlib.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    output, provider = args.output.resolve(), args.provider.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    try:
        original, provenance = load_official_config()
        segments = None
        if args.segments:
            raw_segments = yaml.safe_load(args.segments.read_text())
            segments = raw_segments.get("segments", raw_segments)
        config, overrides = build_run_config(original, provider, output, args.threads,
                                             args.kernels, segments)
        evidence = runtime_evidence(provenance)
        calendar = validate_calendar(provider, config, matched=segments is not None)
        print("Hashing frozen Qlib provider...", flush=True)
        fingerprint = provider_fingerprint(provider)
        scope = "canonical_official_dates" if segments is None else "matched_chronological_dates"
        protocol = {
            "status": "REGISTERED", "started_utc": utc_now(), "scope": scope,
            "upstream": provenance, "environment": evidence, "provider": fingerprint,
            "provider_path": str(provider), "provider_claim": "User-provided frozen snapshot; "
                "not asserted identical to the data behind Qlib's published benchmark",
            "overrides": overrides, "chronology": calendar,
            "memory_limit_gib": args.memory_limit_gib,
        }
        write_json(output / "protocol.json", protocol)
        (output / "effective_workflow.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        (output / "upstream_workflow.yaml").write_bytes(CONFIG_PATH.read_bytes())
        import qlib
        from qlib.model.trainer import task_train

        with MemoryMonitor(output, args.memory_limit_gib) as memory:
            qlib.init(**config["qlib_init"])
            print("Executing official Qlib task_train: LGBModel -> SignalRecord -> "
                  "SigAnaRecord -> PortAnaRecord", flush=True)
            recorder = task_train(config["task"],
                                  experiment_name="official_qlib_lightgbm_alpha158",
                                  recorder_name=scope)
            write_json(output / "recorder.json", recorder.info)
            result = export_results(recorder, output)
        after = provider_fingerprint(provider)
        if after != fingerprint:
            raise RuntimeError("Provider changed while the official baseline was running")
        result.update({"status": "COMPLETED", "scope": scope, "finished_utc": utc_now(),
                       "elapsed_seconds": time.monotonic() - started,
                       "peak_process_tree_rss_bytes": memory.peak,
                       "provider_unchanged": True, "provider": fingerprint,
                       "recorder_id": recorder.id})
        write_json(output / "result.json", result)
        manifest = {str(path.relative_to(output)): sha256_file(path)
                    for path in sorted(output.rglob("*"))
                    if path.is_file() and "mlruns" not in path.relative_to(output).parts}
        write_json(output / "manifest.json", manifest)
        print(json.dumps(json_ready(result), indent=2, allow_nan=False), flush=True)
    except BaseException as exc:
        write_json(output / "failure.json", {"status": "FAILED", "utc": utc_now(),
                   "exception": repr(exc), "traceback": traceback.format_exc(),
                   "elapsed_seconds": time.monotonic() - started})
        raise


if __name__ == "__main__":
    main()
