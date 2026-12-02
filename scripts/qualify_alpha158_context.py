"""Read-only Alpha158 and index-context coverage qualification on pinned Qlib data."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from qlib.contrib.data.loader import Alpha158DL

from financial_ts.part4_data import make_part4_folds
from financial_ts.workflow import _provider_fingerprint, _read_calendar

INDEX_SYMBOLS = {"CSI300": "sh000300", "CSI500": "sh000905", "CSI800": "sh000906"}
INDEX_FIELDS = ("open", "high", "low", "close", "volume", "amount")


def observed(path, length):
    """Align a Qlib float32 binary to day.txt; never use the future calendar."""
    if not path.is_file():
        return np.full(length, np.nan)
    if path.stat().st_size % 4:
        raise ValueError(f"Invalid binary length: {path}")
    raw = np.fromfile(path, dtype="<f4")
    if len(raw) < 2 or not np.isfinite(raw[0]) or raw[0] != int(raw[0]):
        raise ValueError(f"Invalid calendar offset: {path}")
    start = int(raw[0])
    if start < 0 or start + len(raw) - 1 > length or np.isinf(raw[1:]).any():
        raise ValueError(f"Invalid observed range or infinite field: {path}")
    data = np.full(length, np.nan)
    data[start:start + len(raw) - 1] = raw[1:]
    return data


def membership(provider, calendar, start, end):
    """Union intervals; overlapping memberships are counted once."""
    dates = np.asarray(calendar, dtype="datetime64[D]")
    scope = (dates >= np.datetime64(start)) & (dates <= np.datetime64(end))
    masks = {}
    for line in (provider / "instruments/csi300.txt").read_text().splitlines():
        symbol, first, last = line.split("\t")
        mask = scope & (dates >= np.datetime64(first)) & (dates <= np.datetime64(last))
        if mask.any():
            key = symbol.lower()
            masks[key] = masks.get(key, np.zeros(len(dates), dtype=bool)) | mask
    if not masks:
        raise ValueError("No CSI300 membership in the registered study span")
    return masks, scope


def qualify(provider, config, reference):
    identity = json.loads(reference.read_text())
    fingerprint = _provider_fingerprint(provider)
    if fingerprint != identity["provider"] or config["release"] != identity["config"]["release"]:
        raise ValueError("Provider differs from the retained H2 identity")
    calendar = _read_calendar(provider)
    folds = make_part4_folds(calendar, config)
    start, end = min(f["data_start"] for f in folds), folds[-1]["evaluation_data_end"]
    masks, scope = membership(provider, calendar, start, end)
    expressions, names = Alpha158DL.get_feature_config()
    if len(expressions) != 158 or len(set(names)) != 158:
        raise ValueError("Unexpected upstream Alpha158 feature contract")
    fields = sorted(set(re.findall(r"\$([a-zA-Z_][a-zA-Z_0-9]*)", " ".join(expressions))))
    if "vwap" not in fields:
        raise ValueError("Expected full Alpha158 to require native VWAP")
    counts = {field: {"missing_files": 0, "finite_on_observed_close": 0,
                      "missing_on_observed_close": 0} for field in fields}
    endpoints = 0
    for symbol, mask in masks.items():
        folder = provider / "features" / symbol
        close = observed(folder / "close.day.bin", len(calendar))
        eligible = mask & np.isfinite(close) & (close > 0)
        endpoints += int(eligible.sum())
        for field in fields:
            path = folder / (field + ".day.bin")
            counts[field]["missing_files"] += int(not path.is_file())
            value = observed(path, len(calendar))
            finite = np.isfinite(value) & eligible
            counts[field]["finite_on_observed_close"] += int(finite.sum())
            counts[field]["missing_on_observed_close"] += int((eligible & ~finite).sum())
    if not endpoints:
        raise ValueError("No observed-close membership endpoints")
    index = {}
    for name, symbol in INDEX_SYMBOLS.items():
        folder = provider / "features" / symbol
        index[name] = {"symbol": symbol, "fields": {}}
        for field in INDEX_FIELDS:
            path = folder / (field + ".day.bin")
            value = observed(path, len(calendar))
            index[name]["fields"][field] = {"file_present": path.is_file(),
                                              "finite_sessions": int((np.isfinite(value) & scope).sum()),
                                              "required_sessions": int(scope.sum())}
    return {"provider": fingerprint, "release": config["release"],
            "span": [start, end], "membership_instruments": len(masks),
            "observed_close_endpoints": endpoints, "alpha158_feature_count": len(names),
            "alpha158_required_fields": fields, "stock_field_coverage": counts,
            "native_field_coverage_complete": all(
                v["missing_on_observed_close"] == 0 for v in counts.values()),
            "indices": index,
            "index_close_coverage_complete": all(
                v["fields"]["close"]["finite_sessions"] == int(scope.sum())
                for v in index.values()),
            "full_alpha158_and_index_context_qualified": False,
            "qualification": "Native finite-field coverage only. VWAP economic provenance, index field units, and exact 63 paper descriptors require separate verification; no fabricated VWAP, synthetic index or external data."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/panel_five_day.json"))
    parser.add_argument("--reference", type=Path, default=Path(
        "reports/hyperparameter_search/stage2_20261130/protocol.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = qualify(args.provider, json.loads(args.config.read_text()), args.reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
