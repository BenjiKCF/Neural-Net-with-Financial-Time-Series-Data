"""Boundary counterexamples for independently resolved paper comparisons."""

import copy

import pandas as pd
import pytest

from financial_ts.paper_protocols import (
    load_paper_protocols,
    master_market_feature_expressions,
    resolve_paper_splits,
)


@pytest.fixture
def calendar():
    # Declared observations contain a missing Monday and a weekend at a boundary.
    return pd.bdate_range("2019-12-02", "2020-03-03").difference(
        pd.DatetimeIndex(["2020-01-20"])
    )


@pytest.fixture
def nominal():
    return {
        "train": ["2020-01-01", "2020-01-19"],
        "valid": ["2020-01-20", "2020-01-31"],
        "test": ["2020-02-01", "2020-02-28"],
    }


def resolve(calendar, nominal, **kwargs):
    options = {
        "label_definition": "master_public_t1_t5",
        "purge_policy": "contained",
        "nominal_segments": nominal,
    }
    options.update(kwargs)
    return resolve_paper_splits(calendar, **options)


def test_nominal_quarters_are_preserved_and_distinct_from_eligible_sessions(calendar, nominal):
    original = copy.deepcopy(nominal)
    result = resolve(calendar, nominal)
    assert nominal == original == result["nominal_segments"]
    train = result["partitions"]["train"]
    assert train["observed_bounds"] == ["2020-01-01", "2020-01-17"]
    assert train["eligible_bounds"][-1] == "2020-01-10"
    assert train["last_label_end_date"] == "2020-01-17"
    assert len(train["exclusions"]["crosses_declared_boundary"]) == 5
    assert result["boundary_safe_by_construction"]
    for partition in result["partitions"].values():
        assert partition["retained_labels_crossing_nominal_end"] == 0


def test_offsets_are_observed_sessions_and_five_intervals_are_not_five_endpoint_steps(
    calendar, nominal,
):
    first = resolve(calendar, nominal, purge_policy="none")
    last_train = first["partitions"]["train"]
    assert last_train["last_label_start_date"] == "2020-01-21"
    assert last_train["last_label_end_date"] == "2020-01-27"
    second = resolve(
        calendar, nominal, label_definition="next_close_five_intervals_t1_t6",
    )
    assert second["partitions"]["train"]["eligible_bounds"][-1] == "2020-01-09"
    assert second["label_definition"]["close_to_close_intervals"] == 5
    assert first["label_definition"]["close_to_close_intervals"] == 4


def test_unpurged_audit_exposes_crossing_labels_without_claiming_safety(calendar, nominal):
    result = resolve(calendar, nominal, purge_policy="none")
    assert not result["boundary_safe_by_construction"]
    assert result["partitions"]["train"]["retained_labels_crossing_nominal_end"] == 5
    assert result["partitions"]["test"]["exclusions"]["unavailable_future"]


def test_before_next_policy_preserves_available_post_period_test_targets(calendar, nominal):
    result = resolve(calendar, nominal, purge_policy="before_next")
    assert result["partitions"]["train"]["last_label_end_date"] < "2020-01-21"
    assert result["partitions"]["valid"]["last_label_end_date"] < "2020-02-03"
    test = result["partitions"]["test"]
    assert test["last_label_end_date"] == "2020-03-03"
    assert test["retained_labels_crossing_nominal_end"] == 2


def test_past_context_may_cross_partitions_but_target_availability_may_not(calendar, nominal):
    result = resolve(calendar, nominal, label_availability_lag_sessions=1)
    valid = result["partitions"]["valid"]
    assert valid["first_input_date"] < nominal["valid"][0]
    assert valid["last_label_available_session"] == "2020-01-31"
    assert valid["last_label_end_date"] == "2020-01-30"
    assert result["partitions"]["train"]["eligible_bounds"][-1] == "2020-01-09"


def test_feature_warmup_is_required_before_the_whole_input_window(calendar, nominal):
    result = resolve(calendar, nominal, feature_history_sessions=20)
    train = result["partitions"]["train"]
    position = calendar.get_loc(pd.Timestamp(train["eligible_bounds"][0]))
    assert position == 20 + 8 - 1
    assert train["exclusions"]["insufficient_history"]


@pytest.mark.parametrize("fault", ["duplicate", "unordered", "missing_coverage", "intraday"])
def test_invalid_calendars_fail_closed(calendar, nominal, fault):
    if fault == "duplicate":
        calendar = calendar.insert(3, calendar[3])
    elif fault == "unordered":
        calendar = calendar[::-1]
    elif fault == "missing_coverage":
        calendar = calendar[calendar >= "2020-01-02"]
    else:
        calendar = calendar + pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="Calendar|calendar"):
        resolve(calendar, nominal)


def test_unsupported_or_implicit_decisions_are_rejected(calendar, nominal):
    with pytest.raises(TypeError):
        resolve_paper_splits(calendar, nominal_segments=nominal)
    with pytest.raises(ValueError, match="label definition"):
        resolve(calendar, nominal, label_definition="stockmamba_exact_unverified")
    with pytest.raises(ValueError, match="purge_policy"):
        resolve(calendar, nominal, purge_policy="automatic")
    nominal["valid"][0] = nominal["train"][1]
    with pytest.raises(ValueError, match="non-overlapping"):
        resolve(calendar, nominal)


def test_market_features_require_correct_indices_and_monetary_amount():
    fields, names = master_market_feature_expressions()
    assert len(fields) == len(names) == len(set(names)) == 63
    assert {field.rsplit('"', 2)[1] for field in fields} == {
        "sh000300", "sh000905", "sh000906",
    }
    assert sum("$amount" in field for field in fields) == 30
    assert not any("$volume" in field or "Mean$" in field for field in fields)
    assert fields[0] == 'Mask($close/Ref($close,1)-1, "sh000300")'
    assert fields[-1] == 'Mask(Std($amount,60)/$amount, "sh000906")'


def test_registry_distinguishes_unknown_paper_details_and_verified_reference_code():
    registry = load_paper_protocols()
    paper = registry["protocols"]["stockmamba_cn"]
    assert paper["nominal_segments"]["valid"] == ["2020-04-01", "2020-06-30"]
    assert paper["paper_exact_label_expression"] is None
    assert paper["paper_purge_convention"] is None
    assert registry["label_definitions"]["master_public_t1_t5"]["qlib_expression"] == (
        "Ref($close, -5) / Ref($close, -1) - 1"
    )
