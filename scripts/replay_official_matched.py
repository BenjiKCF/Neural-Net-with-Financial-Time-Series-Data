"""Replay official matched-fold predictions on MIRA's complete execution horizon.

The fitted upstream model and raw scores are unchanged.  This supplementary
portfolio replay starts at the first next-close execution and ends after the
last forecast's return matures, matching the MIRA strategy comparison exactly.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import run_rl_comparison as portfolio

from financial_ts.hpo import _digest, _save_json
from financial_ts.workflow import _read_calendar


def run(provider, official_root, rl_root, output):
    policy_protocol = portfolio.read(rl_root / "protocol.json")
    config = policy_protocol["config"]["native_backtest"]
    calendar = _read_calendar(provider)
    portfolio.init_qlib(provider, output)
    rows = []
    for year in ("2019", "2021", "2023", "2025"):
        source = official_root / f"matched_{year}"
        result, protocol = (portfolio.read(source / name) for name in ("result.json", "protocol.json"))
        if result["status"] != "COMPLETED" or protocol["scope"] != "matched_chronological_dates":
            raise ValueError("Require completed matched-date official-model forecasts")
        manifest = portfolio.read(source / "manifest.json")
        for name in ("predictions.csv.gz", "result.json", "protocol.json", "effective_workflow.yaml"):
            if portfolio.sha(source / name) != manifest[name]:
                raise ValueError("Official forecast/configuration evidence changed")
        forecasts = pd.read_csv(source / "predictions.csv.gz", parse_dates=["datetime"],
                                 float_precision="round_trip").set_index(["datetime", "instrument"]).sort_index()
        dates = pd.DatetimeIndex(forecasts.index.get_level_values("datetime").unique())
        loc = calendar.get_indexer(dates)
        if (loc < 0).any() or loc[-1] + 2 >= len(calendar):
            raise ValueError("Forecast calendar cannot support the registered execution horizon")
        panel = forecasts.copy()
        panel["entry_date"] = panel.index.get_level_values("datetime").map(dict(zip(dates, calendar[loc + 1])))
        panel["exit_date"] = panel.index.get_level_values("datetime").map(dict(zip(dates, calendar[loc + 2])))
        episode = SimpleNamespace(panel=panel, last_exit=panel.exit_date.max())
        identity = _digest({"operation": "official_model_matched_complete_horizon",
                            "official_protocol_sha256": portfolio.sha(source / "protocol.json"),
                            "policy_protocol_sha256": policy_protocol["identity_sha256"],
                            "source": portfolio.sha(Path(__file__))})
        summary = portfolio.native_replay(None, episode, forecasts, output / year, config,
                                           identity, f"official_lightgbm_{year}")
        rows.append({"fold": year, "ic": result["official_metrics"]["IC"],
                     "rank_ic": result["official_metrics"]["Rank IC"], **summary})
    result = {"status": "completed", "controls": rows,
              "scope": "Official LGBModel/Alpha158 predictions, registered MIRA train/valid/test dates; "
                       "official TopkDropout with full final-label execution horizon. "
                       "Alpha158 has 158 inputs versus the frozen MIRA recipes' 157."}
    _save_json(output / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", type=Path, required=True)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--rl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(*(p.resolve() for p in (args.provider, args.official, args.rl, args.output)))
