"""Atomic, shared-row Alpha158+63 cache for the explicit paper-period contract."""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from financial_ts.paper_protocols import (
    master_market_feature_expressions,
    resolve_paper_splits,
)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fit_robust_scaler(values: np.ndarray, fit_mask: np.ndarray) -> dict:
    """Match Qlib's float32 median/(MAD+EPS)*1.4826 training-only estimator."""
    values = np.asarray(values, dtype=np.float32)
    fit_mask = np.asarray(fit_mask, dtype=bool)
    if values.ndim != 2 or fit_mask.shape != (len(values),) or not fit_mask.any():
        raise ValueError("Scaler needs a nonempty training-row mask and a feature matrix.")
    medians = np.empty(values.shape[1], dtype=np.float32)
    scales = np.empty_like(medians)
    counts = np.empty(values.shape[1], dtype=np.int64)
    for column in range(values.shape[1]):
        selected = values[fit_mask, column]
        if np.isinf(selected).any():
            raise ValueError("Infinite raw training features are not silently imputed.")
        counts[column] = np.isfinite(selected).sum()
        if counts[column] == 0:
            raise ValueError(f"Feature {column} has no observed training values.")
        medians[column] = np.nanmedian(selected)
        mad = np.nanmedian(np.abs(selected - medians[column]))
        scales[column] = (mad + np.float32(1e-12)) * np.float32(1.4826)
    return {"median": medians, "scale": scales, "finite_counts": counts}


def build_history_index(
    index: pd.MultiIndex, observed_calendar, valid_close: np.ndarray, lookback: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Index exact calendar positions; membership holes and invalid bars stay zero."""
    if index.names != ["datetime", "instrument"] or not index.is_unique:
        raise ValueError("History needs unique datetime/instrument rows.")
    calendar = pd.DatetimeIndex(observed_calendar)
    if not calendar.is_unique or not calendar.is_monotonic_increasing:
        raise ValueError("Observed calendar must be sorted and unique.")
    valid_close = np.asarray(valid_close, dtype=bool)
    if valid_close.shape != (len(index),) or lookback < 1:
        raise ValueError("Invalid observation mask or lookback.")
    dates = index.get_level_values("datetime")
    date_ids = calendar.get_indexer(dates)
    if (date_ids < 0).any():
        raise ValueError("Panel contains dates outside the observed calendar.")
    names = sorted(index.get_level_values("instrument").unique().astype(str).tolist())
    instrument_ids = pd.Index(names).get_indexer(index.get_level_values("instrument"))
    if (instrument_ids < 0).any() or len(index) >= np.iinfo(np.int32).max:
        raise ValueError("Invalid instrument codes or cache exceeds int32 capacity.")
    grid = np.zeros((len(calendar), len(names)), dtype=np.int32)
    rows = np.arange(1, len(index) + 1, dtype=np.int32)
    grid[date_ids[valid_close], instrument_ids[valid_close]] = rows[valid_close]
    history = np.zeros((len(index), lookback), dtype=np.int32)
    for column, lag in enumerate(range(lookback - 1, -1, -1)):
        available = date_ids >= lag
        history[available, column] = grid[
            date_ids[available] - lag, instrument_ids[available]
        ]
    return history, instrument_ids.astype(np.int32), names


def write_panel_cache(
    features: pd.DataFrame,
    labels: pd.Series,
    close: pd.Series,
    observed_calendar,
    split_contract: dict,
    output: str | Path,
    *,
    provenance: dict | None = None,
) -> dict:
    """Write complete cache via sibling staging directory and final atomic rename.

    Feature row zero is padding. All other arrays have N entries; history and
    split indices index those N endpoint rows, while history *values* address
    the N+1 feature rows. Label NaNs remain in every inference endpoint group.
    """
    started = time.monotonic()
    output = Path(output).absolute()
    if output.exists():
        raise FileExistsError(f"Cache already exists: {output}")
    if (
        not isinstance(features.index, pd.MultiIndex)
        or features.index.names != ["datetime", "instrument"]
        or not features.index.is_unique or not features.columns.is_unique
    ):
        raise ValueError("Features need unique datetime/instrument rows and feature names.")
    if not features.index.equals(labels.index) or not features.index.equals(close.index):
        raise ValueError("Feature, label and close row identities must match exactly.")
    if not features.index.is_monotonic_increasing:
        raise ValueError("Rows must be sorted by datetime then instrument.")
    calendar = pd.DatetimeIndex(observed_calendar)
    dates = pd.DatetimeIndex(features.index.get_level_values("datetime"))
    values = features.to_numpy(dtype=np.float32, copy=False)
    valid_close = np.isfinite(close.to_numpy()) & (close.to_numpy() > 0)
    if np.isinf(values[valid_close]).any():
        raise ValueError("Infinite observed raw factors require explicit source investigation.")
    train_start, train_end = map(pd.Timestamp, split_contract["nominal_segments"]["train"])
    fit_mask = np.asarray((dates >= train_start) & (dates <= train_end)) & valid_close
    scaler = fit_robust_scaler(values, fit_mask)
    history, instrument_ids, instruments = build_history_index(
        features.index, calendar, valid_close, split_contract["lookback_sessions"]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        array = np.lib.format.open_memmap(
            stage / "features.npy", mode="w+", dtype=np.float32,
            shape=(len(features) + 1, len(features.columns)),
        )
        array[0] = 0
        missing = np.zeros(values.shape[1], dtype=np.int64)
        for first in range(0, len(values), 32768):
            last = min(first + 32768, len(values))
            block = values[first:last].copy()
            observed = valid_close[first:last]
            missing += np.isnan(block[observed]).sum(axis=0)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                block -= scaler["median"]
                block /= scaler["scale"]
            np.clip(block, -3, 3, out=block)
            np.nan_to_num(block, copy=False, nan=0.0)
            block[~observed] = 0
            if not np.isfinite(block).all():
                raise ValueError("Nonfinite normalized feature block.")
            array[first + 1:last + 1] = block
        array.flush()
        del array
        np.save(stage / "labels.npy", labels.to_numpy(dtype=np.float32))
        np.save(stage / "history.npy", history)
        np.save(stage / "dates.npy", dates.to_numpy(dtype="datetime64[D]"))
        np.save(stage / "instrument_ids.npy", instrument_ids)
        np.save(stage / "observed.npy", valid_close)
        np.save(stage / "calendar.npy", calendar.to_numpy(dtype="datetime64[D]"))
        np.savez(stage / "preprocessing.npz", **scaler)
        _json(stage / "instruments.json", {"instruments": instruments})
        _json(stage / "features.json", {"names": features.columns.astype(str).tolist()})
        _json(stage / "split-contract.json", split_contract)
        _json(stage / "provenance.json", provenance or {})
        splits = {}
        for name, partition in split_contract["partitions"].items():
            eligible = pd.DatetimeIndex(partition["eligible_dates"])
            rows = np.flatnonzero(dates.isin(eligible)).astype(np.int32)
            selected_dates = dates[rows]
            unique_dates, counts = np.unique(selected_dates.to_numpy(), return_counts=True)
            if not pd.DatetimeIndex(unique_dates).equals(eligible):
                raise ValueError(f"{name} is missing whole eligible dates from the universe.")
            offsets = np.r_[0, np.cumsum(counts)].astype(np.int64)
            np.save(stage / f"{name}_indices.npy", rows)
            np.save(stage / f"{name}_group_offsets.npy", offsets)
            np.save(stage / f"{name}_group_dates.npy", unique_dates.astype("datetime64[D]"))
            splits[name] = {
                "rows": len(rows), "groups": len(unique_dates),
                "min_stocks": int(counts.min()), "max_stocks": int(counts.max()),
                "finite_labels": int(np.isfinite(labels.to_numpy()[rows]).sum()),
                "invalid_current_bars": int((~valid_close[rows]).sum()),
                "input_padding_slots": int((history[rows] == 0).sum()),
            }
        manifest = {
            "schema_version": 1,
            "status": "complete",
            "claim_status": "matched independent financial protocol; not StockMamba reproduction",
            "rows": len(features),
            "features": len(features.columns),
            "features_shape": [len(features) + 1, len(features.columns)],
            "history_shape": list(history.shape),
            "instruments": len(instruments),
            "splits": splits,
            "preprocessing": {
                "fit_nominal_bounds": [str(train_start.date()), str(train_end.date())],
                "fit_rows": int(fit_mask.sum()),
                "estimator": "float32 nanmedian and (MAD+1e-12)*1.4826, clip[-3,3]",
                "fit_observation_policy": "Only historical-membership rows with finite positive close",
                "feature_nan_policy": "Fill individual missing factors with zero after scaling",
                "missing_factor_counts": missing.tolist(),
                "bar_policy": "Missing membership rows or invalid close map to sentinel; no bar fill",
                "label_policy": "Raw labels, including NaNs, retained; no cross-sectional filtering",
                "market_weighting": "Market rows repeated over stock rows before fitting normalization",
            },
            "index_contract": {
                "endpoint_indices": "Zero-based rows of labels/history/dates/instrument_ids/observed",
                "history_values": "Indices into features.npy; 0 is padding; endpoint row r uses feature row r+1",
                "group_offsets": "Offsets into each split's indices array, one contiguous slice per date",
            },
            "files": {
                path.name: {"sha256": file_sha256(path), "bytes": path.stat().st_size}
                for path in sorted(stage.iterdir()) if path.is_file()
            },
            "runtime_seconds": time.monotonic() - started,
        }
        _json(stage / "manifest.json", manifest)
        stage.rename(output)
        return manifest
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def prepare_paper_financial_data(
    provider: str | Path,
    output: str | Path,
    *,
    field_audit: str | Path,
    kernels: int = 2,
) -> dict:
    """Extract pinned native Qlib factors and write the complete CSI300 cache."""
    import qlib
    from qlib.contrib.data.loader import Alpha158DL
    from qlib.data import D
    from qlib.data.data import ExpressionD
    from qlib.data.dataset.processor import RobustZScoreNorm
    from qlib.data.ops import Mask

    from financial_ts import paper_protocols
    from financial_ts.workflow import _provider_fingerprint, _read_calendar

    started = time.monotonic()
    provider, output, field_audit = map(Path, (provider, output, field_audit))
    if output.exists():
        raise FileExistsError(f"Cache already exists: {output}")
    if kernels not in (1, 2):
        raise ValueError("This preparation is limited to one or two Qlib kernels.")
    metadata = json.loads((provider / "metadata.json").read_text())
    audit = json.loads(field_audit.read_text())
    vwap = audit["vwap_range_consistency"]
    if vwap["eligible"] < 1 or any(vwap[key] for key in (
        "missing_vwap", "vwap_below_low", "vwap_above_high",
    )):
        raise ValueError("Native VWAP consistency audit did not pass.")
    calendar = _read_calendar(provider)
    calendar = calendar[calendar <= pd.Timestamp(metadata["end_date"])]
    contract = resolve_paper_splits(
        calendar, label_definition="master_public_t1_t5", purge_policy="contained",
        feature_history_sessions=60, label_availability_lag_sessions=0,
    )
    qlib.init(
        provider_uri=str(provider.resolve()), region="cn", kernels=kernels,
        expression_cache=None, dataset_cache=None,
    )
    stock_fields, stock_names = Alpha158DL.get_feature_config()
    market_fields, market_names = master_market_feature_expressions()
    if len(stock_fields) != 158 or len(market_fields) != 63:
        raise ValueError("Native Alpha158 or market feature dimensionality changed.")
    native_history = max(
        ExpressionD.get_expression_instance(field).get_extended_window_size()[0]
        for field in [*stock_fields, *market_fields]
    )
    if native_history != contract["feature_history_sessions"]:
        raise ValueError("Native feature raw-history requirement differs from the declaration.")
    print(json.dumps({"stage": "extracting_alpha158", "kernels": kernels}), flush=True)
    label_expression = contract["label_definition"]["qlib_expression"]
    raw = D.features(
        D.instruments("csi300"), [*stock_fields, "$close", label_expression],
        start_time="2007-10-01", end_time="2022-12-31", freq="day",
    )
    raw = raw.reorder_levels(["datetime", "instrument"]).sort_index()
    raw.columns = [*stock_names, "__close", "__label"]
    print(json.dumps({"stage": "extracting_market_context", "rows": len(raw)}), flush=True)
    market = D.features(
        ["sh000300"], market_fields, start_time="2007-10-01", end_time="2022-12-31",
        freq="day",
    ).droplevel("instrument")
    market = market.reindex(raw.index.get_level_values("datetime"))
    matrix = np.empty((len(raw), 221), dtype=np.float32)
    matrix[:, :158] = raw.loc[:, stock_names].to_numpy()
    matrix[:, 158:] = market.to_numpy()
    features = pd.DataFrame(matrix, index=raw.index, columns=[*stock_names, *market_names])
    labels = raw["__label"].copy()
    close = raw["__close"].copy()
    del raw, market
    gc.collect()
    print(json.dumps({"stage": "fingerprinting_provider_and_normalizing"}), flush=True)
    source_paths = {
        "cache_implementation": Path(__file__),
        "split_implementation": Path(paper_protocols.__file__),
        "alpha158_runtime_source": Path(inspect.getfile(Alpha158DL)),
        "processor_runtime_source": Path(inspect.getfile(RobustZScoreNorm)),
        "mask_runtime_source": Path(inspect.getfile(Mask)),
        "protocol_registry": Path(__file__).resolve().parents[2] / "configs" / "paper_comparison_protocols.json",
        "preparation_entrypoint": Path(__file__).resolve().parents[2] / "scripts" / "prepare_paper_financial_data.py",
        "field_audit": field_audit,
    }
    source_commit = metadata["validation"]["manifest"]["investment_data_commit"]
    provenance = {
        "provider": _provider_fingerprint(provider),
        "metadata": metadata,
        "field_audit": audit,
        "qlib_runtime_version": qlib.__version__,
        "kernels": kernels,
        "universe": "Historical CSI300 membership intervals; not a point-in-time guarantee",
        "extraction_bounds": ["2007-10-01", "2022-12-31"],
        "feature_expressions": [*stock_fields, *market_fields],
        "native_raw_history_sessions": int(native_history),
        "market_evaluation": "Qlib Mask expressions evaluated once per date and broadcast to stock rows",
        "source_files": {
            name: {"path": str(path.resolve()), "sha256": file_sha256(path)}
            for name, path in source_paths.items()
        },
        "native_units": {
            "vwap": "Use native adjusted $vwap; never reconstruct as amount/volume without units",
            "export_definition": "select *, amount / volume * 10 as vwap from final_a_stock_eod_price",
            "export_source": f"https://github.com/chenditc/investment_data/blob/{source_commit}/qlib/dump_all_to_qlib_source.py",
            "normalization": "VWAP included among adjusted price fields; monetary amount preserved",
            "normalization_source": f"https://github.com/chenditc/investment_data/blob/{source_commit}/qlib/normalize.py",
        },
        "selection": "No training, validation selection or test scoring performed by preparation",
    }
    manifest = write_panel_cache(
        features, labels, close, calendar, contract, output, provenance=provenance,
    )
    print(json.dumps({
        "stage": "complete", "path": str(output), "shape": manifest["features_shape"],
        "splits": manifest["splits"], "total_runtime_seconds": time.monotonic() - started,
    }), flush=True)
    return manifest
