"""Original-identity custody and safe reconstruction of Part 4 shard evidence.

The retained execution-check bundle supplies real numerical fixtures when
installed. Every mutation affects pytest temporary copies only. Full provider
replay is a separate integration check, not mocked research.
"""

import copy
import shutil
from pathlib import Path

import pandas as pd
import pytest

from financial_ts import part4_shards as shards
from financial_ts.hpo import _digest, _now, _save_json
from financial_ts.part4_provenance import immutable_source_identity, protocol_identity_fields

EVIDENCE = Path(__file__).resolve().parents[1] / "reports/part4/execution_20261130"


@pytest.fixture
def originals(tmp_path):
    if not (EVIDENCE / "manifest.json").is_file():
        pytest.skip("The retained real-data execution-check fixture is not installed")
    source = tmp_path / "inputs"
    source.mkdir()
    for name in shards.ARMS:
        target = source / f"part4-fit-{name}"
        target.mkdir()
        shutil.copy2(EVIDENCE / "protocol.json", target / "protocol.json")
        shutil.copytree(EVIDENCE / "fits" / name, target / "fits" / name)
        shutil.copytree(EVIDENCE / "tasks", target / "tasks")
    return source


def roots(originals):
    return {name: originals / f"part4-fit-{name}" for name in shards.ARMS}


def refresh_protocol(path, transform):
    protocol = shards._read(path)
    transform(protocol)
    protocol["identity_sha256"] = _digest(protocol_identity_fields(protocol))
    _save_json(path, protocol)
    return protocol


def refresh_manifest(output):
    manifest = shards._read(output / "manifest.json")
    manifest["files"] = shards._inventory(output, omit_manifest=True)
    _save_json(output / "manifest.json", manifest)


def test_canonicalization_never_replaces_original_digest_validation(originals):
    path = originals / "part4-fit-mixer_muon" / "protocol.json"
    before = path.read_bytes()
    protocol = shards._read(path)
    assert shards._original_identity(protocol)["source"] == immutable_source_identity(
        protocol["source"]
    )
    assert path.read_bytes() == before
    protocol["source"]["retrieved_at_utc"] = "2030-01-01T00:00:00Z"
    with pytest.raises(ValueError, match="checksum"):
        shards._original_identity(protocol)


def test_valid_distinct_original_hashes_can_share_canonical_data_identity(originals):
    for i, root in enumerate(roots(originals).values()):

        def change(protocol):
            protocol["source"]["retrieved_at_utc"] = f"2026-11-30T13:{i:02d}:00Z"
            for asset in protocol["source"]["assets"].values():
                asset["download_count"] = 1000 + i
                asset.setdefault("uploader", {})["avatar_url"] = f"https://example.invalid/{i}"

        protocol = refresh_protocol(root / "protocol.json", change)
        # Simulate separately registered original receipts only in test copies.
        for fit in (root / "fits").rglob("fit.json"):
            receipt = shards._read(fit)
            receipt["protocol_sha256"] = protocol["identity_sha256"]
            _save_json(fit, receipt)
    protocols, _, common = shards._read_originals(roots(originals))
    assert len({p["identity_sha256"] for p in protocols.values()}) == 9
    before = {name: shards._inventory(root) for name, root in roots(originals).items()}
    frame, _, _ = shards._collect(roots(originals), protocols, common)
    assert len(frame) == 9 * len(common["folds"]) * len(common["config"]["seeds"])
    assert before == {name: shards._inventory(root) for name, root in roots(originals).items()}


@pytest.mark.parametrize("substantive", ["digest", "id", "size", "provider", "fold"])
def test_substantive_identity_change_is_not_acquisition_noise(originals, substantive):
    def change(protocol):
        asset = protocol["source"]["assets"]["qlib_bin.tar.gz"]
        if substantive == "digest":
            asset["digest"] = "sha256:" + "a" * 64
        elif substantive in {"id", "size"}:
            asset[substantive] += 1
        elif substantive == "provider":
            protocol["provider"]["sha256"] = "b" * 64
        else:
            protocol["folds"][0]["segments"]["valid"][0] = "2026-01-01"

    refresh_protocol(originals / "part4-fit-mixer_moe" / "protocol.json", change)
    with pytest.raises(ValueError, match="Substantive"):
        shards._read_originals(roots(originals))


def test_fit_keeps_own_original_protocol_binding(originals):
    refresh_protocol(
        originals / "part4-fit-mixer_muon" / "protocol.json",
        lambda p: p["source"].update(retrieved_at_utc="2026-11-30T23:59:59Z"),
    )
    protocols, _, common = shards._read_originals(roots(originals))
    with pytest.raises(ValueError, match="ORIGINAL"):
        shards._collect(roots(originals), protocols, common)


def test_missing_fit_prevents_selection(originals):
    protocols, _, common = shards._read_originals(roots(originals))
    next((originals / "part4-fit-mixer_muon" / "fits").rglob("fit.json")).unlink()
    with pytest.raises(ValueError, match="complete original fits"):
        shards._collect(roots(originals), protocols, common)


def test_training_or_inference_code_cannot_drift():
    original = {"part4.py": "old", "part4_training.py": "frozen", "model.py": "same"}
    allowed = original | {"part4.py": "new", "part4_shards.py": "new", "part4_provenance.py": "new"}
    shards._verify_training_code(original, allowed)
    for changed in (
        allowed | {"part4_training.py": "different"},
        allowed | {"model.py": "different"},
        allowed | {"extra_trainer.py": "new"},
        {key: value for key, value in allowed.items() if key != "model.py"},
    ):
        with pytest.raises(ValueError, match="source drift"):
            shards._verify_training_code(original, changed)


def test_original_artifact_symlink_rejected(originals):
    root = originals / "part4-fit-mixer_moe"
    (root / "linked.txt").symlink_to(root / "protocol.json")
    with pytest.raises(ValueError, match="symlinks"):
        shards._read_originals(roots(originals))


@pytest.fixture
def archived_source_runtime(originals, tmp_path, monkeypatch):
    """Retain a source-consistent boundary for recorded-prediction custody tests.

    These tests do not replay numerical inference. They supply the archived
    training environment and the explicitly permitted current aggregation
    files; all source/provider guards and retained-source hashes still run.
    Independent production drift checks below do not use this fixture.
    """
    registered = shards._read(EVIDENCE / "protocol.json")
    source = tmp_path / "registered-runtime"
    shutil.copytree(EVIDENCE / "source", source)
    assert shards._source_hashes(source) == registered["code"]
    current = Path(shards.__file__).resolve().parent
    for name in shards.ORCHESTRATION_FILES | shards.ADDED_AGGREGATION_FILES:
        shutil.copy2(current / name, source / name)
    # The production copier must retain the same bytes the identity seam reads.
    monkeypatch.setattr(shards, "__file__", str(source / "part4_shards.py"))
    monkeypatch.setattr(shards, "_code_identity", lambda: shards._source_hashes(source))
    monkeypatch.setattr(shards, "_versions", lambda: copy.deepcopy(registered["packages"]))
    return source


@pytest.fixture
def aggregate_fixture(originals, tmp_path, monkeypatch, archived_source_runtime):

    def provider_receipt(provider, common):
        raw = shards._read(EVIDENCE / "protocol.json")["source"]
        return {
            "verified_at_utc": _now(),
            "expected": common["provider"],
            "observed": common["provider"],
            "canonical_source": common["source"],
            "raw_acquisition": raw,
            "observed_calendar_sha256": "d" * 64,
        }

    def recorded_evaluation(provider, output, protocol, lock):
        # Tests custody/selection/verification. Provider replay tests inference.
        assert shards._read(output / "selection_lock.json") == lock
        assert lock["test_used_for_selection"] is False
        shutil.copytree(EVIDENCE / "evaluation", output / "evaluation")
        result = shards._read(EVIDENCE / "result.json")
        assert result["selected"] == lock["selected"]
        result.update(
            kind=shards.KIND,
            protocol_sha256=protocol["identity_sha256"],
            selection_lock_sha256=shards._sha(output / "selection_lock.json"),
            validation_ranking=lock["ranking"],
            optimizer_pair_audit=lock["optimizer_pair_audit"],
            original_protocol_sha256=lock["original_protocol_sha256"],
            evaluation_started_at_utc=_now(),
            completed_at_utc=_now(),
        )
        _save_json(output / "result.json", result)
        return result

    monkeypatch.setattr(shards, "_verify_provider", provider_receipt)
    monkeypatch.setattr(shards, "_evaluate", recorded_evaluation)
    output = tmp_path / "aggregate"
    result = shards.aggregate_part4_shards(
        tmp_path / "provider", originals, output, source_snapshot=EVIDENCE / "source"
    )
    return output, result, originals


def test_complete_aggregation_preserves_original_bytes(aggregate_fixture):
    output, result, originals = aggregate_fixture
    audit = shards.verify_part4_shards(output)
    assert audit["status"] == "verified" and audit["original_protocols"] == 9
    assert audit["fits"] == result["total_fits"]
    old = shards._read(EVIDENCE / "result.json")
    assert result["selected"] == old["selected"] and result["test"] == old["test"]
    for name in shards.ARMS:
        assert shards._inventory(output / "originals" / name) == shards._inventory(
            originals / f"part4-fit-{name}"
        )


@pytest.mark.parametrize(
    "mutation", ["result_period", "result_audit", "result_days", "lock_winner"]
)
def test_rehashed_stale_claims_remain_rejected(aggregate_fixture, mutation):
    output, _, _ = aggregate_fixture
    path = output / ("selection_lock.json" if mutation == "lock_winner" else "result.json")
    value = shards._read(path)
    if mutation == "lock_winner":
        value["selected"] = "not_a_declared_arm"
    elif mutation == "result_period":
        value["test_period"] = ["2000-01-01", "2000-01-02"]
    elif mutation == "result_audit":
        value["optimizer_pair_audit"] = {"status": "passed", "pairs": []}
    else:
        value["test"]["mixer_muon"]["per_horizon"]["return_1d"]["rank_ic_days"] += 1
    _save_json(path, value)
    refresh_manifest(output)
    with pytest.raises(ValueError):
        shards.verify_part4_shards(output)


def test_provider_byte_mismatch_blocks_before_output(
    originals, tmp_path, monkeypatch, archived_source_runtime
):
    _, _, common = shards._read_originals(roots(originals))
    # The archived runtime fixture lets this exercise the provider-integrity
    # gate independently of subsequent source additions and CI package versions.
    provider = tmp_path / "provider"
    provider.mkdir()
    _save_json(provider / "metadata.json", shards._read(EVIDENCE / "protocol.json")["source"])
    monkeypatch.setattr(
        shards, "_provider_fingerprint", lambda _: common["provider"] | {"sha256": "f" * 64}
    )
    output = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match="Actual consumed provider bytes"):
        shards.aggregate_part4_shards(
            provider, originals, output, source_snapshot=EVIDENCE / "source"
        )
    assert not output.exists()


def test_production_runtime_check_rejects_actual_package_mismatch():
    actual_packages = shards._versions()
    registered_packages = actual_packages | {
        "torch": actual_packages["torch"] + ".not-the-registered-build"
    }
    code = {"part4_training.py": "unchanged-training-code"}
    common = {"code": code, "packages": registered_packages}
    # No runtime seam is replaced here: the production check reads the actual
    # installed packages and must reject a different registered Torch build.
    with pytest.raises(ValueError, match="package versions differ"):
        shards._compare_source_runtime(common, code)


def test_metrics_check_ic_and_constant_day_coverage():
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2026-01-01"]), ["A", "B", "C"]], names=["datetime", "instrument"]
    )
    scores = pd.DataFrame({"return_1d": [0.0, 1.0, 2.0]}, index=index)
    labels = pd.DataFrame({"return_1d": [0.01, 0.02, -0.03]}, index=index)
    actual, _ = shards._score_frame(scores, labels)
    for field in ("ic", "rank_ic_days", "constant_prediction_days", "constant_target_days"):
        changed = copy.deepcopy(actual)
        changed["per_horizon"]["return_1d"][field] += 1
        with pytest.raises(ValueError, match="Recomputed"):
            shards._compare_metrics(changed, actual, "fixture")
