"""Data access and source-transform contracts for the optional hydrology runner."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("pywt")

from financial_ts.hydrology_protocol import (  # noqa: E402
    PROTOCOL_VERSION,
    TRAIN_START,
    sha256_file,
)
from financial_ts.m2f_experiment import (  # noqa: E402
    ensure_cwt_cache,
    load_development,
    prepare_development_artifact,
    validate_cwt_parity,
)


def source_fixture(path):
    train, valid = np.array([400, 1000]), np.array([1600])
    metadata = {
        "protocol_version": PROTOCOL_VERSION, "train_pool_rows": 2000,
        "origin_audit": {
            split: {"origin_array_sha256": hashlib.sha256(origins.astype("<i8").tobytes()).hexdigest()}
            for split, origins in (("train", train), ("valid", valid))
        },
    }
    np.savez_compressed(path, values=np.arange(2200, dtype=float),
                        timestamps=TRAIN_START + np.arange(2200).astype("timedelta64[h]"),
                        train_origins=train, valid_origins=valid, test_origins=np.array([2100]),
                        scaler_mean=np.float64(1000), scaler_std=np.float64(300),
                        metadata_json=np.array(json.dumps(metadata)))
    return sha256_file(path)


def test_model_artifact_physically_excludes_test_values_and_accessors(tmp_path):
    source, development = tmp_path / "source.npz", tmp_path / "dev.npz"
    digest = source_fixture(source)
    with pytest.raises(ValueError, match="development-only"):
        load_development(source)
    prepare_development_artifact(source, development, digest)
    data = load_development(development)
    assert len(data.values) == 2000
    assert data.values[-1] == 1999
    assert data.metadata["source_prepared_sha256"] == digest
    with np.load(development, allow_pickle=False) as arrays:
        assert "test_origins" not in arrays.files
    with pytest.raises(ValueError, match="only train and valid"):
        data.batch("test", [0])
    with pytest.raises(ValueError, match="only train and valid"):
        ensure_cwt_cache(data, "test", tmp_path / "forbidden")
    assert not (tmp_path / "forbidden").exists()


def test_development_creation_rejects_unregistered_source(tmp_path):
    source_fixture(tmp_path / "source.npz")
    with pytest.raises(ValueError, match="registered source"):
        prepare_development_artifact(tmp_path / "source.npz", tmp_path / "dev.npz", "0" * 64)
    assert not (tmp_path / "dev.npz").exists()


def test_origin_roster_tampering_is_rejected(tmp_path):
    source, development = tmp_path / "source.npz", tmp_path / "dev.npz"
    digest = source_fixture(source)
    prepare_development_artifact(source, development, digest)
    with np.load(development, allow_pickle=False) as arrays:
        altered = dict(arrays)
    altered["valid_origins"] = np.array([1601])
    np.savez_compressed(development, **altered)
    with pytest.raises(ValueError, match="origin hash mismatch"):
        load_development(development)


def test_cache_corruption_fails_closed(tmp_path):
    source, development = tmp_path / "source.npz", tmp_path / "dev.npz"
    digest = source_fixture(source)
    prepare_development_artifact(source, development, digest)
    data = load_development(development)
    cache = tmp_path / "cache"
    power, frequencies, metadata = ensure_cwt_cache(data, "train", cache)
    assert power.shape == (2, 1, 16, 36, 3)
    assert frequencies.shape == (16, 3)
    assert metadata["complete"]
    path = next(cache.rglob("power.npy"))
    del power
    with path.open("r+b") as handle:
        handle.seek(-1, 2)
        value = handle.read(1)
        handle.seek(-1, 2)
        handle.write(bytes([value[0] ^ 1]))
    with pytest.raises(ValueError, match="cache hash mismatch"):
        ensure_cwt_cache(data, "train", cache)


@pytest.mark.skipif(not os.environ.get("MIRA_M2FMOE_SOURCE"), reason="Optional pinned official source snapshot")
def test_full_history_cwt_and_tail_forward_match_official_source(tmp_path):
    source, development = tmp_path / "source.npz", tmp_path / "dev.npz"
    digest = source_fixture(source)
    prepare_development_artifact(source, development, digest)
    data = load_development(development)
    result = validate_cwt_parity(data, Path(os.environ["MIRA_M2FMOE_SOURCE"]),
                                 {"official_model": {"hidden_dim": 64}}, tmp_path / "parity")
    assert result["passed"]
    assert result["power_max_abs_difference"] == 0
    assert result["forward_tuple_max_abs_differences"] == [0.0] * 5
