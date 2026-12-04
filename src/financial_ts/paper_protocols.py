"""Source-backed paper boundaries and explicit observed-session eligibility.

This module does not claim that an independently resolved label reproduces the
unreleased StockMamba implementation. Nominal published periods are retained in
every receipt; an eligibility filter must never rewrite the published split.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

_PARTITIONS = ("train", "valid", "test")
_PURGE_POLICIES = ("contained", "before_next", "none")


def load_paper_protocols(path: str | Path | None = None) -> dict:
    """Read the checked-in ledger, or an explicitly supplied ledger copy."""
    source = Path(path) if path is not None else (
        Path(__file__).resolve().parents[2] / "configs" / "paper_comparison_protocols.json"
    )
    result = json.loads(source.read_text(encoding="utf-8"))
    if result.get("schema_version") != 1:
        raise ValueError("Unsupported paper protocol registry schema.")
    return result


def master_market_feature_expressions() -> tuple[list[str], list[str]]:
    """Return the 63 public MASTER market expressions, in documented order.

    The indices are CSI300, CSI500 and CSI800. Amount means traded monetary
    amount, not share volume. Scaling must be fitted on training observations.
    """
    fields, names = [], []
    for instrument in ("sh000300", "sh000905", "sh000906"):
        fields.append(f'Mask($close/Ref($close,1)-1, "{instrument}")')
        names.append(f"{instrument}_return_1")
        for window in (5, 10, 20, 30, 60):
            for operator in ("Mean", "Std"):
                fields.append(
                    f'Mask({operator}($close/Ref($close,1)-1,{window}), "{instrument}")'
                )
                names.append(f"{instrument}_return_{operator.lower()}_{window}")
            for operator in ("Mean", "Std"):
                fields.append(f'Mask({operator}($amount,{window})/$amount, "{instrument}")')
                names.append(f"{instrument}_amount_{operator.lower()}_{window}")
    return fields, names


def resolve_paper_splits(
    observed_calendar,
    *,
    label_definition: str,
    purge_policy: str,
    protocol_id: str = "stockmamba_cn",
    nominal_segments: dict | None = None,
    lookback_sessions: int | None = None,
    feature_history_sessions: int = 0,
    label_availability_lag_sessions: int = 0,
    registry_path: str | Path | None = None,
) -> dict:
    """Resolve published dates without inventing trading sessions or labels.

    ``label_definition`` and ``purge_policy`` are mandatory named decisions.
    ``contained`` admits a target only if its endpoint plus declared publication
    lag is inside that same nominal partition. ``before_next`` instead requires
    availability strictly before the next partition's first observed session;
    its final test targets may extend beyond the nominal test end. ``none`` is
    an explicit unpurged audit, and is never labelled leakage-safe.

    Feature windows may use earlier partitions' *past* observations. Each window
    ends on its feature date and needs ``lookback_sessions - 1`` earlier sessions.
    ``feature_history_sessions`` is additional raw-data history required before
    the earliest feature in that window (e.g. a rolling feature's warm-up).
    This only audits calendar availability, not individual stock NaNs, universe
    membership, provider revisions or actual information-arrival timestamps.
    """
    registry = load_paper_protocols(registry_path)
    if label_definition not in registry["label_definitions"]:
        raise ValueError(f"Unknown explicit label definition: {label_definition!r}.")
    if purge_policy not in _PURGE_POLICIES:
        raise ValueError(f"purge_policy must be one of {_PURGE_POLICIES}.")
    protocol = registry["protocols"][protocol_id]
    label = dict(registry["label_definitions"][label_definition])
    lookback = protocol["lookback_sessions"] if lookback_sessions is None else lookback_sessions
    for value, name, minimum in (
        (lookback, "lookback_sessions", 1),
        (feature_history_sessions, "feature_history_sessions", 0),
        (label_availability_lag_sessions, "label_availability_lag_sessions", 0),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")

    calendar = pd.DatetimeIndex(observed_calendar)
    if (
        calendar.empty or calendar.hasnans or calendar.tz is not None
        or not calendar.is_unique or not calendar.is_monotonic_increasing
        or not calendar.equals(calendar.normalize())
    ):
        raise ValueError("Calendar must contain sorted, unique, naive daily observed sessions.")
    nominal = protocol["nominal_segments"] if nominal_segments is None else nominal_segments
    if set(nominal) != set(_PARTITIONS):
        raise ValueError("Nominal segments must contain exactly train, valid and test.")
    bounds = {}
    for name in _PARTITIONS:
        if len(nominal[name]) != 2:
            raise ValueError("Every nominal segment needs two inclusive calendar dates.")
        start, end = map(pd.Timestamp, nominal[name])
        if (
            pd.isna(start) or pd.isna(end) or start.tz is not None or end.tz is not None
            or start != start.normalize() or end != end.normalize() or start > end
        ):
            raise ValueError("Nominal bounds must be ordered naive calendar dates.")
        bounds[name] = (start, end)
    for left, right in zip(_PARTITIONS, _PARTITIONS[1:]):
        if bounds[left][1] >= bounds[right][0]:
            raise ValueError("Nominal partitions must be chronological and non-overlapping.")
    if calendar[0] > bounds["train"][0] or calendar[-1] < bounds["test"][1]:
        raise ValueError("Observed calendar does not cover all nominal periods.")

    positions = {
        name: np.flatnonzero((calendar >= start) & (calendar <= end))
        for name, (start, end) in bounds.items()
    }
    if any(not len(values) for values in positions.values()):
        raise ValueError("Every nominal partition must contain observed sessions.")
    start_offset = label["denominator_offset_sessions"]
    end_offset = label["numerator_offset_sessions"]
    if not 0 <= start_offset < end_offset:
        raise ValueError("Label offsets must describe a strictly forward return.")
    required_history = lookback - 1 + feature_history_sessions
    details, eligible_segments = {}, {}
    for part_index, name in enumerate(_PARTITIONS):
        index = positions[name]
        future_index = index + end_offset
        available_index = future_index + label_availability_lag_sessions
        history_ok = index >= required_history
        future_ok = available_index < len(calendar)
        nominal_limit = index[-1]
        if purge_policy == "contained":
            limit = nominal_limit
        elif purge_policy == "before_next" and part_index < len(_PARTITIONS) - 1:
            limit = positions[_PARTITIONS[part_index + 1]][0] - 1
        else:
            limit = len(calendar) - 1
        boundary_ok = available_index <= limit
        eligible = history_ok & future_ok & boundary_ok
        retained = index[eligible]
        if not len(retained):
            raise ValueError(f"No eligible {name} sessions remain under the declared contract.")

        def dates(values):
            return calendar[values].strftime("%Y-%m-%d").tolist()

        detail = {
            "nominal_bounds": [str(value.date()) for value in bounds[name]],
            "observed_bounds": dates(index[[0, -1]]),
            "observed_session_count": len(index),
            "eligible_bounds": dates(retained[[0, -1]]),
            "eligible_session_count": len(retained),
            "eligible_dates": dates(retained),
            "first_input_date": str(calendar[retained[0] - lookback + 1].date()),
            "last_label_start_date": str(calendar[retained[-1] + start_offset].date()),
            "last_label_end_date": str(calendar[retained[-1] + end_offset].date()),
            "last_label_available_session": str(
                calendar[retained[-1] + end_offset + label_availability_lag_sessions].date()
            ),
            "exclusions": {
                "insufficient_history": dates(index[~history_ok]),
                "unavailable_future": dates(index[~future_ok]),
                "crosses_declared_boundary": dates(index[future_ok & ~boundary_ok]),
            },
            "retained_labels_crossing_nominal_end": int(
                np.count_nonzero(available_index[eligible] > nominal_limit)
            ),
        }
        details[name] = detail
        eligible_segments[name] = detail["eligible_bounds"]

    return {
        "schema_version": 1,
        "protocol_id": protocol_id,
        "nominal_segments": {
            name: [str(value.date()) for value in bounds[name]] for name in _PARTITIONS
        },
        "eligible_segments": eligible_segments,
        "label_definition_id": label_definition,
        "label_definition": label,
        "purge_policy": purge_policy,
        "boundary_safe_by_construction": purge_policy != "none",
        "lookback_sessions": lookback,
        "feature_history_sessions": feature_history_sessions,
        "label_availability_lag_sessions": label_availability_lag_sessions,
        "calendar_sha256": hashlib.sha256(
            "\n".join(calendar.strftime("%Y-%m-%d")).encode("utf-8")
        ).hexdigest(),
        "calendar_bounds": [str(calendar[0].date()), str(calendar[-1].date())],
        "calendar_session_count": len(calendar),
        "partitions": details,
        "claim_status": "matched_independent_protocol; unreleased_StockMamba_not_reproduced",
        "limitations": [
            "Calendar boundary audit does not establish point-in-time data availability.",
            "Per-instrument missing values and historical membership require separate audits.",
            "StockMamba exact label expression and purge convention remain unverified.",
        ],
    }
