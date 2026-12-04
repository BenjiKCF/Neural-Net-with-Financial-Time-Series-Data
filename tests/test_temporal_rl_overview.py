"""Reporting gates for the separate temporal/RL and canonical Qlib results."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def renderer(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "temporal_rl_overview_renderer", ROOT / "scripts/render_results_overview.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    return module


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def manifest(renderer, base):
    files = {
        path.relative_to(base).as_posix(): {
            "sha256": renderer.digest(path), "bytes": path.stat().st_size
        }
        for path in base.rglob("*")
        if path.is_file() and path != base / "manifest.json"
    }
    save(base / "manifest.json", {
        "schema_version": 1, "files": files, "file_count": len(files),
        "total_bytes": sum(record["bytes"] for record in files.values()),
    })


@pytest.fixture
def publication(renderer):
    """Minimal complete summary metadata; no synthetic training claim is written to the repo."""
    base = renderer.ROOT / renderer.TEMPORAL_RL_STUDY
    provider = {"sha256": "synthetic-provider"}
    counts = {"forecaster_fits": 40, "policy_fits": 10, "official_model_fits": 5}
    canonical = {
        "status": "COMPLETED", "scope": "canonical_official_dates",
        "official_metrics": {"Rank IC": 0.9}, "backtest_days": 871,
        "cumulative_portfolio_net_return": 1.17839,
        "cumulative_benchmark_return": 0.41841,
    }
    forecasts = [
        {"year": year, "model": model, "forecaster_fits": 1 if official else 5,
         "features": 158 if official else 157, "ic": value, "rank_ic": value}
        for year in ("2019", "2021", "2023", "2025")
        for model, official, value in (("mixer", False, .01), ("moe", False, .02),
                                       ("official_lightgbm", True, .03))
    ]
    portfolios = [{"model": "official_lightgbm", "strategy": "official_topk_dropout",
                   "net_return": .015, "benchmark_return": -.04, "policies": 1}]
    policies, summaries = [], {}
    for model in ("mixer", "moe"):
        portfolios += [
            {"model": model, "strategy": strategy, "net_return": value,
             "policies": 5 if strategy == "rl_selected" else 1}
            for strategy, value in (("official_topk_dropout", .01),
                                    ("initial_rank_prior", .02), ("rl_selected", .02))
        ]
        policies += [{"model": model, "seed": seed, "selected_epoch": 0, "net_return": .02}
                     for seed in (7, 42, 101, 913, 2026)]
        summaries[model] = {"prior_selected": 5, "seeds_beating_topk": 5,
                            "rl_minus_topk_mean_net_return": .01}
    result = {
        "schema_version": 1, "status": "complete_verified_publication", **counts,
        "provider": provider, "temporal_protocol_sha256": "temporal-identity",
        "allocation_protocol_sha256": "allocation-identity", "forecast_rows": forecasts,
        "portfolio_2025_rows": portfolios, "policy_seed_rows": policies,
        "allocation_model_summary": summaries, "portfolio_2025_start": "2025-01-03",
        "portfolio_2025_end": "2025-04-08", "portfolio_2025_days": 61,
        "canonical": {"result": canonical, "figure_count": 13,
                      "prediction_start": "2017-01-03", "prediction_end": "2020-07-31"},
    }
    sources = {
        "temporal/protocol.json": {"identity_sha256": "temporal-identity", "provider": provider},
        "rl/protocol.json": {"identity_sha256": "allocation-identity", "provider": provider,
                             "forecast_protocol_sha256": "temporal-identity"},
        "official/canonical/result.json": canonical,
        "temporal/result.json": {"status": "complete_verified", "fits": 40},
        "rl/mixer/result.json": {"status": "completed"},
        "rl/moe/result.json": {"status": "completed"},
        "official/canonical/protocol.json": {"scope": "canonical_official_dates"},
        "official/matched_aligned/result.json": {"status": "completed"},
    }
    for name, value in sources.items():
        save(base / name, value)
    for name in ("comparison.png", "RESULTS.md", "forecast_comparison.csv", "portfolio_2025.csv",
                 "policy_seeds.csv", "episode_quality.csv", "official_aligned_portfolios.csv",
                 "official/canonical_figures/report.html",
                 "publication_source/publish_temporal_rl_results.py"):
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic reporting fixture\n")
    save(base / "comparison.json", result)
    save(base / "publication_audit.json", {
        "status": "verified_before_copy", "source_copies_byte_identical": True,
        "copied_source_files": {name: renderer.digest(base / name) for name in sources},
        "native_qlib_figures": 13, **counts,
        "publisher_sha256": renderer.digest(base / "publication_source/publish_temporal_rl_results.py"),
    })
    manifest(renderer, base)
    return base


def test_absent_study_is_optional_but_partial_publication_fails_closed(renderer):
    assert renderer.load_temporal_rl_study() is None
    base = renderer.ROOT / renderer.TEMPORAL_RL_STUDY
    base.mkdir(parents=True)
    save(base / "comparison.json", {"status": "working"})
    with pytest.raises(ValueError, match="incomplete"):
        renderer.load_temporal_rl_study()


@pytest.mark.parametrize("change", ["changed_artifact", "missing_artifact", "extra_artifact"])
def test_publication_hashes_and_complete_coverage_are_required(renderer, publication, change):
    if change == "changed_artifact":
        (publication / "comparison.png").write_bytes(b"corrupt")
    elif change == "missing_artifact":
        (publication / "rl/moe/result.json").unlink()
    else:
        (publication / "unexpected.txt").write_text("unmanifested")
    with pytest.raises(ValueError, match="hash or size|coverage"):
        renderer.load_temporal_rl_study()


@pytest.mark.parametrize("change", ["policy_count", "duplicate_forecaster", "policy_mean", "prior_count"])
def test_self_consistent_file_hashes_do_not_hide_incomplete_summary_metadata(
    renderer, publication, change
):
    path = publication / "comparison.json"
    result = json.loads(path.read_text())
    if change == "policy_count":
        result["policy_fits"] = 9
    elif change == "duplicate_forecaster":
        result["forecast_rows"][-1] = result["forecast_rows"][0]
    elif change == "policy_mean":
        result["portfolio_2025_rows"][-1]["net_return"] = 99.0
    else:
        result["allocation_model_summary"]["moe"]["prior_selected"] = 0
    save(path, result)
    manifest(renderer, publication)
    with pytest.raises(ValueError):
        renderer.load_temporal_rl_study()


def test_highlights_keep_canonical_period_separate_and_expose_epoch_zero(renderer, publication):
    study = renderer.load_temporal_rl_study()
    paragraphs = renderer.temporal_rl_highlights(study)
    assert "0.010000 for Mixer" in paragraphs[0]
    assert "0.030000 for matched official LightGBM" in paragraphs[0]
    assert "0.900000" not in paragraphs[0]
    assert "0.900000" in paragraphs[2]
    assert "5/5 Mixer seeds" in paragraphs[1] and "5/5 MoE seeds" in paragraphs[1]
    assert "not learned improvements" in paragraphs[1]
    assert "same market path" in paragraphs[1]
    assert not any(line.startswith("|") for paragraph in paragraphs for line in paragraph.splitlines())
    assert "[Comparison chart](reports/temporal_rl/20261204/comparison.png)" in paragraphs[2]
    assert "../reports/temporal_rl/20261204/RESULTS.md" in renderer.temporal_rl_highlights(study, "../")[2]


def test_overview_provenance_covers_every_published_source(renderer, publication):
    study = renderer.load_temporal_rl_study()
    hashes = renderer.temporal_rl_source_hashes(study)
    assert len(hashes) == len(study["manifest"]["files"]) + 1
    for name, value in hashes.items():
        assert renderer.digest(renderer.ROOT / name) == value
    assert f"{study['base']}/official/canonical/result.json" in hashes
    assert f"{study['base']}/comparison.json" in hashes
