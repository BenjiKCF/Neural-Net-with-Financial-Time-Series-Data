"""Small offline checks for the independent search."""
import importlib
import json
from pathlib import Path

import pandas as pd
import pytest
import torch

ROOT = Path(__file__).parents[1]


@pytest.fixture
def search(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("run_mira_r_validation_search")


def test_config_and_reference_budget(search):
    config = json.loads((ROOT / "configs/mira_r_validation_search.json").read_text())
    counts = search.validate(config)
    assert len(counts) == 15
    assert counts["linear"] == 629
    assert max(counts.values()) <= config["parameter_ceiling"]
    assert len(config["confirmation_seeds"]) == 5
    old = json.loads((ROOT / "configs/panel_five_day.json").read_text())
    assert config["controls"]["mira_r_reference"]["recipe"] == old["candidates"]["mira_r"]
    assert config["controls"]["mira_r_reference"]["overrides"]["sequence_length"] == 8


def test_trailing_view_preserves_roster(search):
    x = torch.arange(2 * 16 * 3).reshape(2, 16, 3)
    mask = torch.zeros((2, 16), dtype=torch.bool)
    labels = pd.Series([0.1, -0.2])
    groups = [[0, 1]]
    view = search.window_view((x, mask, labels, groups), 8)
    torch.testing.assert_close(view[0], x[:, -8:])
    assert view[2] is labels and view[3] is groups
    with pytest.raises(ValueError):
        search.window_view((x, mask, labels, groups), 17)


def test_selection_and_roster_fail_closed(search):
    rows = [
        {"fold": "f", "model": "a", "seed": 42, "rank_ic": 0.1, "parameters": 10},
        {"fold": "f", "model": "b", "seed": 42, "rank_ic": 0.1, "parameters": 5},
    ]
    search.roster(rows, ["a", "b"], [{"id": "f"}], [42])
    assert search.rank(rows)[0]["model"] == "b"
    with pytest.raises(ValueError):
        search.roster(rows[:1], ["a", "b"], [{"id": "f"}], [42])


def test_source_commit_uses_only_checkout_exception(search, tmp_path, monkeypatch):
    repo = tmp_path / "checkout"
    repo.mkdir()
    calls = []

    def fake_git(args, **kwargs):
        calls.append((args, kwargs))
        return "a" * 40 + "\n"

    monkeypatch.setattr(search.subprocess, "check_output", fake_git)
    assert search.source_commit(repo) == "a" * 40
    assert calls == [(
        ["git", "-c", f"safe.directory={repo.resolve()}", "rev-parse", "HEAD"],
        {"cwd": repo.resolve(), "text": True},
    )]
    monkeypatch.setattr(search.subprocess, "check_output", lambda *a, **k: "bad")
    with pytest.raises(ValueError, match="full Git commit"):
        search.source_commit(repo)
