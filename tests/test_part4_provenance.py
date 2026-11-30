"""Stable source identity without invalidating originally registered protocols."""

import copy
import hashlib
import json

import pytest

from financial_ts.part4_provenance import (
    ASSET_IDENTITY_FIELDS,
    immutable_source_identity,
    protocol_identity_fields,
)


@pytest.fixture
def metadata():
    assets = {}
    for number, name in enumerate(("qlib_bin.manifest.json", "qlib_bin.tar.gz"), 1):
        assets[name] = {
            "id": number,
            "name": name,
            "size": 100 * number,
            "digest": "sha256:" + str(number) * 64,
            "browser_download_url": (
                "https://github.com/chenditc/investment_data/releases/download/2026-11-26/" + name
            ),
            "content_type": "application/json" if number == 1 else "application/gzip",
            "download_count": 1000,
            "uploader": {"login": "owner", "id": 7, "avatar_url": "https://example.com/old"},
            "label": "Original display label",
            "node_id": "opaque-api-id",
            "created_at": "2026-11-26T10:00:00Z",
            "updated_at": "2026-11-26T10:01:00Z",
        }
    return {
        "schema_version": 1,
        "source": "chenditc/investment_data",
        "region": "cn",
        "frequency": "day",
        "synthetic": False,
        "release_tag": "2026-11-26",
        "release_id": 123,
        "target_trade_date": "2026-11-26",
        "retrieved_at_utc": "2026-11-30T13:00:00Z",
        "assets": assets,
        "validation": {
            "manifest": {
                "release_tag": "2026-11-26",
                "target_trade_date": "2026-11-26",
                "archive_sha256": "sha256:" + "2" * 64,
                "archive_size_bytes": 200,
                "qlib_commit": "a" * 40,
                "dolt_commit": "dolt-version-one",
            },
            "manifest_sha256": "sha256:" + "1" * 64,
            "sessions": 6518,
            "universes": {"csi300": {"membership_intervals": 1227}},
        },
        "calendar": "Observed sessions only",
        "future_dates_excluded_from_observations": True,
        "extra_substantive_field": {"anything": [1, 2, 3]},
    }


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def test_acquisition_and_asset_profile_changes_do_not_change_identity(metadata):
    changed = copy.deepcopy(metadata)
    changed["retrieved_at_utc"] = "2026-12-01T20:00:00Z"
    for asset in changed["assets"].values():
        asset["download_count"] += 10000
        asset["uploader"] = {"login": "renamed", "id": 7, "avatar_url": "https://example.com/new"}
        asset["label"] = "Updated display label"
        asset["node_id"] = "other-api-node-id"
        asset["updated_at"] = "2026-12-01T19:00:00Z"
    first = immutable_source_identity(metadata)
    second = immutable_source_identity(changed)
    assert first == second
    assert digest(first) == digest(second)
    assert "retrieved_at_utc" not in first
    assert set(first["assets"]["qlib_bin.tar.gz"]) == set(ASSET_IDENTITY_FIELDS)


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", 999),
        ("size", 999),
        ("digest", "sha256:" + "f" * 64),
        (
            "browser_download_url",
            "https://github.com/chenditc/other/releases/download/2026-11-26/qlib_bin.tar.gz",
        ),
        ("content_type", "application/octet-stream"),
    ],
)
def test_source_critical_asset_changes_change_identity(metadata, field, value):
    changed = copy.deepcopy(metadata)
    changed["assets"]["qlib_bin.tar.gz"][field] = value
    assert digest(immutable_source_identity(metadata)) != digest(immutable_source_identity(changed))


@pytest.mark.parametrize(
    "field,value",
    [
        ("release_tag", "2026-11-25"),
        ("release_id", 999),
        ("target_trade_date", "2026-11-25"),
        ("calendar", "Different observed sessions"),
        ("future_dates_excluded_from_observations", False),
        ("extra_substantive_field", {"anything": [1, 2, 4]}),
    ],
)
def test_source_release_calendar_and_unknown_fields_remain_bound(metadata, field, value):
    changed = copy.deepcopy(metadata)
    changed[field] = value
    assert digest(immutable_source_identity(metadata)) != digest(immutable_source_identity(changed))


@pytest.mark.parametrize(
    "field,value",
    [
        ("archive_sha256", "sha256:" + "f" * 64),
        ("archive_size_bytes", 999),
        ("qlib_commit", "b" * 40),
        ("dolt_commit", "different-dolt-version"),
    ],
)
def test_complete_manifest_is_preserved_and_affects_identity(metadata, field, value):
    changed = copy.deepcopy(metadata)
    changed["validation"]["manifest"][field] = value
    assert digest(immutable_source_identity(metadata)) != digest(immutable_source_identity(changed))


def test_input_is_not_mutated_and_result_shares_no_nested_mutable_objects(metadata):
    original = copy.deepcopy(metadata)
    canonical = immutable_source_identity(metadata)
    assert metadata == original
    assert canonical["validation"] == metadata["validation"]
    assert canonical["extra_substantive_field"] == metadata["extra_substantive_field"]
    assert immutable_source_identity(canonical) == canonical
    canonical["validation"]["manifest"]["archive_size_bytes"] = 999
    canonical["extra_substantive_field"]["anything"].append(10)
    canonical["assets"]["qlib_bin.tar.gz"]["size"] = 999
    assert metadata == original


@pytest.mark.parametrize(
    "field", ["source", "release_tag", "target_trade_date", "assets", "validation"]
)
def test_required_source_fields_cannot_be_silently_omitted(metadata, field):
    del metadata[field]
    with pytest.raises(ValueError, match="missing required fields"):
        immutable_source_identity(metadata)


@pytest.mark.parametrize("field", ["id", "name", "size", "digest", "browser_download_url"])
def test_required_asset_identity_fields_cannot_be_silently_omitted(metadata, field):
    del metadata["assets"]["qlib_bin.tar.gz"][field]
    with pytest.raises(ValueError, match="missing required fields"):
        immutable_source_identity(metadata)


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", True),
        ("id", -1),
        ("size", 0),
        ("size", "200"),
        ("name", "different-name"),
        ("digest", "not-a-digest"),
        ("browser_download_url", "file:///tmp/data"),
        ("content_type", None),
    ],
)
def test_invalid_asset_shapes_and_types_are_rejected(metadata, field, value):
    metadata["assets"]["qlib_bin.tar.gz"][field] = value
    with pytest.raises(ValueError):
        immutable_source_identity(metadata)


@pytest.mark.parametrize("bad", [None, [], "metadata", {1: "nonstring-key"}])
def test_non_mapping_source_rejected(bad):
    with pytest.raises(ValueError, match="mapping"):
        immutable_source_identity(bad)


def test_missing_archive_bad_manifest_and_nonfinite_identity_rejected(metadata):
    broken = copy.deepcopy(metadata)
    del broken["assets"]["qlib_bin.tar.gz"]
    with pytest.raises(ValueError, match="archive"):
        immutable_source_identity(broken)
    for value in (None, [], {}):
        broken = copy.deepcopy(metadata)
        broken["validation"]["manifest"] = value
        with pytest.raises(ValueError, match="manifest"):
            immutable_source_identity(broken)
    broken = copy.deepcopy(metadata)
    broken["validation"]["manifest_sha256"] = "wrong"
    with pytest.raises(ValueError, match="SHA256"):
        immutable_source_identity(broken)
    broken = copy.deepcopy(metadata)
    broken["extra_substantive_field"] = float("nan")
    with pytest.raises(ValueError, match="finite JSON"):
        immutable_source_identity(broken)


def test_original_protocol_digest_validates_without_rewriting_original_source(metadata):
    original_fields = {"schema_version": 1, "source": metadata, "code": {"trainer.py": "a" * 64}}
    original_digest = digest(original_fields)
    protocol = copy.deepcopy(original_fields) | {
        "identity_sha256": original_digest,
        "registered_at_utc": "2026-11-30T13:00:00Z",
        "source_commit": "b" * 40,
        "hardware": {"logical_cpus": 4},
    }
    recovered = protocol_identity_fields(protocol)
    assert digest(recovered) == original_digest
    assert recovered["source"]["retrieved_at_utc"] == metadata["retrieved_at_utc"]
    assert recovered["source"]["assets"]["qlib_bin.tar.gz"]["download_count"] == 1000
    assert recovered["source"] != immutable_source_identity(metadata)
    recovered["source"]["assets"]["qlib_bin.tar.gz"]["size"] = 999
    assert protocol["source"]["assets"]["qlib_bin.tar.gz"]["size"] == 200


def test_new_protocol_keeps_acquisition_outside_identity_without_dropping_other_fields(metadata):
    identity = {
        "schema_version": 1,
        "source": immutable_source_identity(metadata),
        "config": {"epochs": 12},
        "new_substantive_field": "retained",
    }
    protocol = copy.deepcopy(identity) | {
        "identity_sha256": digest(identity),
        "registered_at_utc": "2026-11-30T13:00:00Z",
        "source_commit": "b" * 40,
        "hardware": {"logical_cpus": 4},
        "source_acquisition": copy.deepcopy(metadata),
    }
    assert protocol_identity_fields(protocol) == identity
    protocol["source_acquisition"]["retrieved_at_utc"] = "2026-12-01T00:00:00Z"
    protocol["source_acquisition"]["assets"]["qlib_bin.tar.gz"]["download_count"] = 100000
    assert digest(protocol_identity_fields(protocol)) == protocol["identity_sha256"]
    assert protocol["source_acquisition"]["assets"]["qlib_bin.tar.gz"]["uploader"]
    protocol["config"]["epochs"] = 13
    assert digest(protocol_identity_fields(protocol)) != protocol["identity_sha256"]


def test_protocol_input_shape_is_checked():
    with pytest.raises(ValueError, match="mapping"):
        protocol_identity_fields([])


@pytest.fixture
def registration_setup(tmp_path, monkeypatch, metadata):
    """Real registration, isolated temporary receipts and deterministic provider identity."""
    import pandas as pd

    from financial_ts import part4

    provider = tmp_path / "provider"
    provider.mkdir()
    (provider / "metadata.json").write_text(json.dumps(metadata))
    byte_identity = {"calendar_sha256": "a" * 64, "features_sha256": "b" * 64}
    monkeypatch.setattr(part4, "_provider_fingerprint", lambda _: copy.deepcopy(byte_identity))
    monkeypatch.setattr(
        part4, "_read_calendar", lambda _: pd.bdate_range(end="2026-11-26", periods=250)
    )
    monkeypatch.setattr(part4, "_code_identity", lambda: {"trainer.py": "c" * 64})
    monkeypatch.setattr(part4, "_versions", lambda: {"torch": "pinned-test-version"})
    config = part4.validate_part4_config(
        {
            "name": "source_identity_integration",
            "release": "2026-11-26",
            "test_end_requested": "2026-11-23",
            "train_sessions": 20,
            "valid_sessions": 4,
            "test_sessions": 3,
            "validation_folds": 1,
            "warmup_sessions": 64,
            "sequence_length": 32,
            "epochs": 1,
            "seeds": [7],
            "num_threads": 1,
            "device": "cpu",
        }
    )
    return part4, provider, byte_identity, config


def test_separate_download_receipts_register_same_byte_identity_and_retain_acquisition(
    registration_setup, tmp_path, metadata
):
    part4, provider, _, config = registration_setup
    first = part4.register_part4(provider, tmp_path / "first-registration", config)
    changed = copy.deepcopy(metadata)
    changed["retrieved_at_utc"] = "2026-12-01T20:00:00Z"
    for asset in changed["assets"].values():
        asset["download_count"] += 1000
        asset["uploader"]["avatar_url"] = "https://example.com/new-profile"
    (provider / "metadata.json").write_text(json.dumps(changed))
    second = part4.register_part4(provider, tmp_path / "second-registration", config)
    resumed = part4.register_part4(provider, tmp_path / "first-registration", config)
    assert first["identity_sha256"] == second["identity_sha256"]
    assert digest(protocol_identity_fields(first)) == first["identity_sha256"]
    assert digest(protocol_identity_fields(second)) == second["identity_sha256"]
    assert first["source_acquisition"] == metadata
    assert second["source_acquisition"] == changed
    assert first["source"] == second["source"] == immutable_source_identity(metadata)
    assert resumed == json.loads(json.dumps(first))


@pytest.mark.parametrize("change", ["provider_bytes", "asset_digest"])
def test_changed_provider_bytes_or_asset_digest_reject_existing_registration(
    registration_setup, tmp_path, metadata, change
):
    part4, provider, byte_identity, config = registration_setup
    output = tmp_path / "registered"
    original = part4.register_part4(provider, output, config)
    saved_bytes = (output / "protocol.json").read_bytes()
    if change == "provider_bytes":
        byte_identity["features_sha256"] = "f" * 64
    else:
        changed = copy.deepcopy(metadata)
        changed["assets"]["qlib_bin.tar.gz"]["digest"] = "sha256:" + "f" * 64
        (provider / "metadata.json").write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="data/code/config/packages changed"):
        part4.register_part4(provider, output, config)
    assert (output / "protocol.json").read_bytes() == saved_bytes
    assert json.loads(saved_bytes)["identity_sha256"] == original["identity_sha256"]
