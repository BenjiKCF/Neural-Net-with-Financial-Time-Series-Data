"""New looping-model selection must not reinterpret registered GLM experiments."""

import json

import pandas as pd
import pytest

from financial_ts.benchmark import run_benchmark
from financial_ts.catalog import ARCHIVED_TRAINABLE_MODELS, MINI_ARCHITECTURES
from financial_ts.cli import _parser
from financial_ts.cn_benchmark import prepare_cn_benchmark
from financial_ts.hpo import sample_candidate


def test_general_benchmark_defaults_to_inkling_and_accepts_explicit_glm(tmp_path, monkeypatch):
    args = _parser().parse_args(["benchmark", "--provider", str(tmp_path / "provider")])
    assert "inkling2_mini" in args.models and "glm54_mini" not in args.models
    explicit = _parser().parse_args(
        ["benchmark", "--provider", str(tmp_path / "provider"), "--models", "glm54_mini"]
    )
    assert explicit.models == ["glm54_mini"]

    calls = []

    def completed(config):
        calls.append(config["model"]["name"])
        return {
            "run": {"elapsed_seconds": 0.1},
            "metrics": {
                "rmse": 0.02,
                "zero_return_rmse": 0.03,
                "mae": 0.01,
                "directional_accuracy": 0.5,
                "prediction_count": 4,
                "model_details": {
                    "pretrained": False,
                    "parameter_count": 1,
                    "best_epoch": 1,
                    "epochs_run": 1,
                    "validation_rmse": 0.02,
                    "fit_seconds": 0.1,
                },
            },
        }

    monkeypatch.setattr("financial_ts.benchmark.run_workflow", completed)
    output = tmp_path / "comparison"
    result = run_benchmark(tmp_path / "provider", output, seeds=[42], epochs=1)
    protocol = json.loads((output / "protocol.json").read_text())
    assert calls == args.models == protocol["models"]
    assert len(calls) == len(result["aggregate"]) == 8
    assert {row["model"] for row in result["runs"]} == set(args.models)


def test_archived_cn_protocol_keeps_glm_identity_after_default_switch(tmp_path):
    provider = tmp_path / "provider"
    (provider / "calendars").mkdir(parents=True)
    dates = pd.bdate_range("2019-01-01", "2026-11-26")
    (provider / "calendars" / "day.txt").write_text("\n".join(dates.strftime("%Y-%m-%d")))
    (provider / "metadata.json").write_text(
        json.dumps(
            {
                "source": "chenditc/investment_data",
                "synthetic": False,
                "target_trade_date": "2026-11-26",
                "release_tag": "2026-11-26",
            }
        )
    )
    output = tmp_path / "archived"
    registered = prepare_cn_benchmark(provider, output)
    original = (output / "protocol.json").read_bytes()
    assert registered["models"] == [
        "lightgbm",
        "transformer",
        "deepseek_v41_mini",
        "glm54_mini",
        "qwen4_mini",
        "timesfm3_mini",
        "multiscale_residual_mixer",
        "regime_linear_moe",
    ]
    assert tuple(registered["models"]) == ARCHIVED_TRAINABLE_MODELS
    assert registered["configs"]["glm54_mini"]["model"]["name"] == "glm54_mini"
    assert MINI_ARCHITECTURES["glm54_mini"] == ("glm", "GLMMiniEncoder")
    assert prepare_cn_benchmark(provider, output) == registered
    assert (output / "protocol.json").read_bytes() == original


@pytest.mark.parametrize("passes", [1, 2, 3])
def test_inkling_hpo_records_each_loop_depth_in_the_training_recipe(passes):
    class Trial:
        user_attrs = {}

        def suggest_categorical(self, name, choices):
            return passes if name == "inkling_loop_steps" else choices[0]

        def suggest_float(self, name, low, high, log=False):
            return low

    candidate = sample_candidate(
        Trial(),
        {
            "architectures": ["inkling2_mini"],
            "optimizers": ["adamw"],
            "losses": ["mse"],
            "schedules": ["constant"],
            "widths": [16],
            "depths": [1],
            "lookbacks": [8],
            "heads": [2],
            "dropouts": [0.0],
            "batch_sizes": [32],
            "grad_clips": [1.0],
            "beta1": [0.9],
            "beta2": [0.999],
        },
    )
    assert candidate["architecture"] == "inkling2_mini"
    assert candidate["architecture_kwargs"] == {
        "num_experts": 2,
        "top_k": 1,
        "loop_steps": passes,
        "gate_rank": 8,
    }
    assert candidate["aux_loss_weight"] == 1e-4
