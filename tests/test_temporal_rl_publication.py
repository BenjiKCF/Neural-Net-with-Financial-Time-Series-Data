"""Reject changed comparison cohorts and unverified paired-statistic summaries."""
import copy
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def publisher(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("publish_temporal_rl_results")


@pytest.fixture
def forecasts():
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2025-01-02", "2025-01-03"]), ["A", "B", "C"]],
        names=["datetime", "instrument"],
    )
    return pd.DataFrame(
        {"score": [0.5, 0.2, -0.1, 0.2, 0.4, -0.2],
         "label": [0.01, np.nan, -0.02, 0.03, 0.04, -0.01]}, index=index,
    )


def test_matched_cohort_permits_only_exporter_precision_and_unrestricted_scores(publisher, forecasts):
    official = forecasts.assign(score=forecasts.score * 100, label=forecasts.label + 7e-9)
    publisher.verify_forecast_cohort(forecasts, official)


@pytest.mark.parametrize("change", ["drop_row", "change_stock", "future_missingness", "target"])
def test_matched_cohort_rejects_endpoint_filtering_or_different_raw_target(
    publisher, forecasts, change,
):
    candidate = forecasts.copy()
    if change == "drop_row":
        candidate = candidate.iloc[1:]
    elif change == "change_stock":
        candidate = candidate.rename(index={"A": "D"}, level="instrument")
    elif change == "future_missingness":
        candidate.iloc[1, candidate.columns.get_loc("label")] = 0.0
    else:
        candidate["label"] *= 100
    with pytest.raises(ValueError, match="Matched forecast"):
        publisher.verify_forecast_cohort(forecasts, candidate)


@pytest.fixture
def paired(publisher):
    dates = pd.bdate_range("2025-01-02", periods=20)
    mixer = pd.Series(np.sin(np.arange(20)) * 0.1, index=dates)
    moe = pd.Series(np.cos(np.arange(20)) * 0.1, index=dates)
    interval = publisher.temporal._paired_interval(mixer, moe)
    return [{"fold": "2025", "mixer_minus_moe_daily_rank_ic": interval}]


def test_paired_interval_accepts_recomputed_evidence_and_tiny_roundoff(publisher, paired):
    recorded = copy.deepcopy(paired)
    recorded[0]["mixer_minus_moe_daily_rank_ic"]["mean_difference"] += 1e-14
    publisher.verify_paired_comparisons(recorded, paired)


@pytest.mark.parametrize("field", ["mean_difference", "lower_95", "upper_95", "days", "seed"])
def test_paired_interval_rejects_changed_statistic_or_bootstrap_contract(publisher, paired, field):
    recorded = copy.deepcopy(paired)
    recorded[0]["mixer_minus_moe_daily_rank_ic"][field] += 1
    with pytest.raises(ValueError, match="[Pp]aired|Recomputed result"):
        publisher.verify_paired_comparisons(recorded, paired)


def test_paired_interval_rejects_missing_or_reassigned_windows(publisher, paired):
    with pytest.raises(ValueError, match="fold roster"):
        publisher.verify_paired_comparisons([], paired)
    recorded = copy.deepcopy(paired)
    recorded[0]["fold"] = "2023"
    with pytest.raises(ValueError, match="fold roster"):
        publisher.verify_paired_comparisons(recorded, paired)


def test_paired_interval_rejects_missing_interval_fields(publisher, paired):
    recorded = copy.deepcopy(paired)
    del recorded[0]["mixer_minus_moe_daily_rank_ic"]["lower_95"]
    with pytest.raises(ValueError, match="fields differ"):
        publisher.verify_paired_comparisons(recorded, paired)


def test_regenerated_comparison_accepts_observed_cpu_reduction_roundoff(publisher):
    recorded = {"forecast_rows": [{"year": "2023", "ic": 0.006402623230013562}],
                "forecaster_fits": 40, "complete": True, "missing": None}
    computed = copy.deepcopy(recorded)
    computed["forecast_rows"][0]["ic"] = 0.006402623230013528
    publisher.verify_regenerated_comparison(computed, recorded)


@pytest.mark.parametrize("change", [
    "metric", "count", "boolean_type", "integer_type", "string", "field", "length", "order",
])
def test_regenerated_comparison_rejects_changed_results_and_structure(publisher, change):
    recorded = {"forecast_rows": [{"year": "2023", "ic": 0.0064},
                                  {"year": "2025", "ic": 0.03}],
                "forecaster_fits": 40, "complete": True}
    computed = copy.deepcopy(recorded)
    if change == "metric":
        computed["forecast_rows"][0]["ic"] += 1e-8
    elif change == "count":
        computed["forecaster_fits"] += 1
    elif change == "boolean_type":
        computed["complete"] = 1
    elif change == "integer_type":
        computed["forecaster_fits"] = 40.0
    elif change == "string":
        computed["forecast_rows"][0]["year"] = "2021"
    elif change == "field":
        del computed["complete"]
    elif change == "length":
        computed["forecast_rows"].pop()
    else:
        computed["forecast_rows"].reverse()
    with pytest.raises(ValueError, match=r"comparison(?:\.|\[|$)"):
        publisher.verify_regenerated_comparison(computed, recorded)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_regenerated_comparison_rejects_nonfinite_statistics(publisher, value):
    with pytest.raises(ValueError, match="invalid float: comparison.ic"):
        publisher.verify_regenerated_comparison({"ic": value}, {"ic": value})
