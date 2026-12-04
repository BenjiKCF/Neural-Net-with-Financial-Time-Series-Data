"""Pairing and test-release boundaries for the paper-period uncertainty report."""

import importlib
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def analysis(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("analyze_paper_period_comparison")


def test_paired_constant_contrasts_retain_sign_scale_and_degenerate_zero(analysis):
    differences = np.stack([np.zeros((5, 60)), np.full((5, 60), .125),
                            np.full((5, 60), -.25)])
    result = analysis.paired_intervals(differences, block=20, draws=200, seed=91)
    assert [row["mean_difference"] for row in result["contrasts"]] == [0, .125, -.25]
    for row, expected in zip(result["contrasts"], (0, .125, -.25), strict=True):
        np.testing.assert_allclose(row["simultaneous_95"], [expected, expected], atol=1e-14)
    assert result["paired_seeds"] == 5 and result["dates"] == 60


def test_pair_bootstrap_is_reproducible_and_keeps_dependent_contrasts(analysis):
    base = np.random.default_rng(81).normal(size=(5, 90))
    differences = np.stack([base, 2 * base])
    first = analysis.paired_intervals(differences, block=20, draws=200, seed=91)
    repeated = analysis.paired_intervals(differences, block=20, draws=200, seed=91)
    assert first == repeated
    np.testing.assert_allclose(first["contrasts"][1]["simultaneous_95"],
                               2 * np.asarray(first["contrasts"][0]["simultaneous_95"]))
    with pytest.raises(ValueError, match="Finite paired"):
        analysis.paired_intervals(differences * np.nan, block=20, draws=200, seed=91)


def test_analysis_refuses_test_access_before_full_roster_release(analysis, tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"study_id": "F1-paper-periods"}))
    monkeypatch.setattr(analysis, "summarize_study", lambda _: {"status": "validation_complete"})
    def forbidden(*args, **kwargs):
        pytest.fail("A test forecast loader was reached before the release gate")
    monkeypatch.setattr(analysis, "load_daily", forbidden)
    with pytest.raises(ValueError, match="complete frozen test roster"):
        analysis.analyze(tmp_path / "study", tmp_path / "report", config)
