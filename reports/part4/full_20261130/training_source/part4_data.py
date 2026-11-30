"""Independent multi-horizon data contract for the Part 4 neural experiments.

Features through observed close ``t`` predict returns from close ``t+1`` to
close ``t+h+1``. Every arm shares the same fully observed evaluation dates and
eleven-session split purges, including single-horizon controls. The provider's
future calendar is never used to manufacture label coverage.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd

from financial_ts.workflow import _read_calendar, resolve_segments

HORIZONS = (1, 5, 10)
LABEL_COLUMNS = tuple(f"return_{horizon}d" for horizon in HORIZONS)
LABEL_EXPRESSIONS = tuple(
    f"Ref($close, -{horizon + 1}) / Ref($close, -1) - 1" for horizon in HORIZONS
)
MAX_LABEL_ENDPOINT = max(HORIZONS) + 1


def _observed_calendar(calendar) -> pd.DatetimeIndex:
    try:
        cal = pd.DatetimeIndex(calendar)
    except (TypeError, ValueError) as error:
        raise ValueError("Expected an observed daily trading calendar") from error
    if cal.empty or cal.hasnans or not cal.is_unique or not cal.is_monotonic_increasing:
        raise ValueError("The observed calendar must be nonempty, sorted and unique")
    if cal.tz is not None or not (cal == cal.normalize()).all():
        raise ValueError("The observed calendar requires timezone-naive daily dates")
    return cal


def _integer(config: dict, key: str, *, minimum: int = 1, default=None) -> int:
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{key} must be an integer greater than or equal to {minimum}")
    return value


def _daily_date(value, key: str) -> pd.Timestamp:
    try:
        date = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{key} must be a canonical YYYY-MM-DD date") from error
    if (
        pd.isna(date)
        or date.tz is not None
        or date != date.normalize()
        or not isinstance(value, str)
        or date.strftime("%Y-%m-%d") != value
    ):
        raise ValueError(f"{key} must be a canonical YYYY-MM-DD date")
    return date


def make_part4_folds(calendar, config: dict) -> list[dict]:
    """Resolve common observed dates, then purge every split for the longest label.

    ``calendar`` must contain actual observed sessions only. If the requested
    last signal date lacks eleven subsequent observations, move every arm's
    test interval back together. Non-session requests resolve to the preceding
    observed session. Both decisions are recorded rather than silently applied.
    """
    if not isinstance(config, dict):
        raise ValueError("Part 4 config must be a mapping")
    cal = _observed_calendar(calendar)
    sizes = {
        key: _integer(config, key)
        for key in ("train_sessions", "valid_sessions", "test_sessions", "validation_folds")
    }
    warmup = _integer(config, "warmup_sessions", minimum=0)
    requested = _daily_date(config.get("test_end_requested"), "test_end_requested")
    if len(cal) <= MAX_LABEL_ENDPOINT:
        raise ValueError("Not enough observed sessions for the eleven-session label endpoint")
    requested_position = int(cal.searchsorted(requested, side="right")) - 1
    if requested_position < 0:
        raise ValueError("test_end_requested precedes the observed calendar")
    latest_position = len(cal) - MAX_LABEL_ENDPOINT - 1
    end = min(requested_position, latest_position)
    resolved = cal[end].strftime("%Y-%m-%d")
    if requested_position > latest_position:
        reason = "insufficient_future_observed_sessions_for_10d_target"
    elif cal[end] != requested:
        reason = "requested_date_not_an_observed_session"
    else:
        reason = "requested_date_has_complete_horizon_coverage"
    adjustment = {
        "requested": requested.strftime("%Y-%m-%d"),
        "resolved": resolved,
        "observed_calendar_end": cal[-1].strftime("%Y-%m-%d"),
        "latest_fully_observed_signal_date": cal[latest_position].strftime("%Y-%m-%d"),
        "adjusted": requested != cal[end],
        "reason": reason,
    }
    targets = {
        "horizons": list(HORIZONS),
        "label_columns": list(LABEL_COLUMNS),
        "label_expressions": list(LABEL_EXPRESSIONS),
        "entry_delay_sessions": 1,
        "max_label_endpoint": MAX_LABEL_ENDPOINT,
        "purge_sessions": MAX_LABEL_ENDPOINT,
        "test_end_requested": adjustment["requested"],
        "test_end_resolved": resolved,
        "test_end_adjustment": adjustment,
    }
    test_start = end - sizes["test_sessions"] + 1
    valid_end = test_start - MAX_LABEL_ENDPOINT - 1
    folds = []
    for _ in range(sizes["validation_folds"]):
        valid_start = valid_end - sizes["valid_sessions"] + 1
        train_end = valid_start - MAX_LABEL_ENDPOINT - 1
        train_start = train_end - sizes["train_sessions"] + 1
        data_start = train_start - warmup
        if data_start < 0:
            raise ValueError("Not enough observed history for all folds, warmup and label purges")
        segments = resolve_segments(
            cal,
            {
                "train": [
                    cal[train_start].strftime("%Y-%m-%d"),
                    cal[train_end].strftime("%Y-%m-%d"),
                ],
                "valid": [
                    cal[valid_start].strftime("%Y-%m-%d"),
                    cal[valid_end].strftime("%Y-%m-%d"),
                ],
                "test": [cal[test_start].strftime("%Y-%m-%d"), resolved],
            },
            horizon=MAX_LABEL_ENDPOINT,
        )
        folds.append(
            {
                "segments": segments,
                "data_start": cal[data_start].strftime("%Y-%m-%d"),
                "tuning_data_end": cal[valid_end + MAX_LABEL_ENDPOINT].strftime("%Y-%m-%d"),
                "evaluation_data_end": cal[end + MAX_LABEL_ENDPOINT].strftime("%Y-%m-%d"),
                **copy.deepcopy(targets),
            }
        )
        valid_end = valid_start - MAX_LABEL_ENDPOINT - 1
    return [{"id": f"fold-{i}", **fold} for i, fold in enumerate(reversed(folds))]


def build_part4_task(calendar, fold: dict, config: dict, *, evaluation: bool = False) -> dict:
    """Build a Qlib dataset without fitting it; useful for protocol inspection.

    Only factors are normalized, using training dates. Labels stay raw in every
    handler view, including missing long-horizon values; the trainer applies a
    separate finite mask and training-fitted target scale for each horizon.
    """
    cal = _observed_calendar(calendar)
    if type(evaluation) is not bool:
        raise ValueError("evaluation must be boolean")
    sequence_length = _integer(config, "sequence_length", default=32)
    segments = resolve_segments(cal, fold["segments"], horizon=MAX_LABEL_ENDPOINT)
    for key in ("data_start", "tuning_data_end", "evaluation_data_end"):
        value = _daily_date(fold[key], key)
        if value not in cal:
            raise ValueError(f"{key} must be an observed calendar session")
    train_start = cal.get_loc(pd.Timestamp(segments["train"][0]))
    valid_end = cal.get_loc(pd.Timestamp(segments["valid"][1]))
    test_end = cal.get_loc(pd.Timestamp(segments["test"][1]))
    if cal.get_loc(pd.Timestamp(fold["data_start"])) > train_start:
        raise ValueError("data_start must retain the training feature history")
    for key, endpoint in (
        ("tuning_data_end", valid_end + MAX_LABEL_ENDPOINT),
        ("evaluation_data_end", test_end + MAX_LABEL_ENDPOINT),
    ):
        if pd.Timestamp(fold[key]) != cal[endpoint]:
            raise ValueError(f"{key} does not match the longest declared label endpoint")
    if pd.Timestamp(fold["tuning_data_end"]) >= pd.Timestamp(segments["test"][0]):
        raise ValueError("Tuning data must end strictly before the test signal interval")
    active_segments = {key: value for key, value in segments.items() if evaluation or key != "test"}
    handler = {
        "class": "OHLCVAlpha158",
        "module_path": "financial_ts.handler",
        "kwargs": {
            "instruments": config.get("instruments", "csi300"),
            "start_time": fold["data_start"],
            "end_time": fold["evaluation_data_end" if evaluation else "tuning_data_end"],
            "fit_start_time": segments["train"][0],
            "fit_end_time": segments["train"][1],
            "label": (list(LABEL_EXPRESSIONS), list(LABEL_COLUMNS)),
            "infer_processors": [
                {"class": "FiniteFeatures", "module_path": "financial_ts.handler"},
                {
                    "class": "RobustZScoreNorm",
                    "kwargs": {"fields_group": "feature", "clip_outlier": True},
                },
                {"class": "Fillna", "kwargs": {"fields_group": "feature"}},
            ],
            "learn_processors": [],
        },
    }
    return {
        "dataset": {
            "class": "SharedTSDatasetH",
            "module_path": "financial_ts.shared_panel",
            "kwargs": {
                "handler": handler,
                "segments": active_segments,
                "step_len": sequence_length,
            },
        },
        "targets": {
            "horizons": list(HORIZONS),
            "columns": list(LABEL_COLUMNS),
            "expressions": list(LABEL_EXPRESSIONS),
            "max_label_endpoint": MAX_LABEL_ENDPOINT,
            "missing_labels": "Preserved; finite masks applied independently per horizon",
        },
    }


def prepare_part4_dataset(provider, fold: dict, config: dict, *, evaluation: bool = False):
    """Initialize the pinned provider and return ``(dataset, inspectable_task)``.

    No label-dependent filter changes the factor context. During development,
    the dataset exposes train and validation segments only. The caller remains
    responsible for the registered provider fingerprint and selection lock.
    """
    import qlib
    from qlib.utils import init_instance_by_config

    provider = Path(provider).expanduser().resolve()
    calendar = _observed_calendar(_read_calendar(provider))
    metadata_path = provider / "metadata.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        observed_end = metadata.get("target_trade_date", metadata.get("end_date"))
        if observed_end is not None and calendar[-1] > _daily_date(observed_end, "observed_end"):
            raise ValueError("The provider calendar contains unobserved future dates")
    task = build_part4_task(calendar, fold, config, evaluation=evaluation)
    output = Path(config.get("output_dir", "runs/part4-data")).expanduser().resolve()
    qlib.init(
        provider_uri=str(provider),
        region="cn",
        kernels=1,
        expression_cache=None,
        dataset_cache=None,
        exp_manager={
            "class": "MLflowExpManager",
            "module_path": "qlib.workflow.expm",
            "kwargs": {"uri": (output / "mlruns").as_uri(), "default_exp_name": "part4"},
        },
    )
    dataset = init_instance_by_config(task["dataset"])
    dataset.part4_label_horizons = HORIZONS
    dataset.part4_label_columns = LABEL_COLUMNS
    return dataset, task
