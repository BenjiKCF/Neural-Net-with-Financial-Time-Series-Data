"""Archived-source verification must leave immutable evidence untouched."""

import hashlib
import importlib
import os
import py_compile
from pathlib import Path

import pytest


@pytest.fixture
def verifier(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("verify_rl_policy_evidence")


def test_archived_source_execution_creates_no_bytecode(verifier, tmp_path):
    source = tmp_path / "policy.py"
    content = b"from dataclasses import dataclass\n@dataclass\nclass Policy:\n    width: int = 3\n"
    source.write_bytes(content)
    expected_hash = hashlib.sha256(content).hexdigest()

    module = verifier.load_archived_source(source, expected_hash)

    assert module.Policy().width == 3
    assert source.read_bytes() == content
    assert {path.relative_to(tmp_path) for path in tmp_path.rglob("*")} == {Path("policy.py")}


def test_archived_source_ignores_and_preserves_stale_bytecode(verifier, tmp_path):
    source = tmp_path / "policy.py"
    source.write_text("value = 1\n")
    original_stat = source.stat()
    cached = Path(py_compile.compile(str(source), doraise=True))
    cached_content = cached.read_bytes()
    # Same size and mtime would make a normal timestamp cache appear current.
    source.write_text("value = 2\n")
    os.utime(source, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    files_before = {path.relative_to(tmp_path) for path in tmp_path.rglob("*")}

    module = verifier.load_archived_source(source, hashlib.sha256(source.read_bytes()).hexdigest())

    assert module.value == 2
    assert cached.read_bytes() == cached_content
    assert {path.relative_to(tmp_path) for path in tmp_path.rglob("*")} == files_before
