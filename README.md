# Neural Networks with Financial Time-Series Data

![Financial Time-Series Lab: Qlib workflows, compact architectures, reproducible results](docs/assets/hero.svg)

[![CI](https://github.com/BenjiKCF/Neural-Net-with-Financial-Time-Series-Data/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/BenjiKCF/Neural-Net-with-Financial-Time-Series-Data/actions/workflows/ci.yml)
[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](docs/getting-started.md)
[![Qlib 0.9.7](https://img.shields.io/badge/Qlib-0.9.7-14b8a6)](https://github.com/microsoft/qlib)

**A Python research framework for training financial forecasters, comparing models, and evaluating stock portfolios.** It combines PyTorch models with Qlib data, chronological evaluation, portfolio simulation, and native diagnostic charts.

Start with an offline CPU demo, then use a verified daily market-data snapshot or import your own OHLCV data. Each research workflow saves its configuration, predictions, metrics, and provenance so results can be inspected and reproduced.

[Getting started](docs/getting-started.md) · [Quick start](#quick-start) · [Model catalog](#model-catalog) · [Hyperparameter search](#hyperparameter-search) · [Verified results](#current-verified-results) · [Documentation](#documentation)

## Install

Use **Python 3.10–3.12**; Python 3.12 is recommended. The CLI supports CPU and NVIDIA CUDA. Follow the [operating-system setup guide](docs/getting-started.md) for Windows PowerShell, macOS dependencies, CPU-only PyTorch, and common installation errors.

On Linux or macOS, from a terminal:

```bash
git clone https://github.com/BenjiKCF/Neural-Net-with-Financial-Time-Series-Data.git
cd Neural-Net-with-Financial-Time-Series-Data
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[neural,visualization]"
```

On macOS, install the `libomp` runtime as described in the setup guide before installing LightGBM. You can also [download the project ZIP](https://github.com/BenjiKCF/Neural-Net-with-Financial-Time-Series-Data/archive/refs/heads/master.zip) and run the installation commands from its extracted folder.

| Extra | Enables |
| --- | --- |
| `neural` | PyTorch models trained from scratch |
| `search` | Hyperparameter optimization |
| `visualization` | Native Qlib charts and interactive reports |
| `timesfm` | Optional official TimesFM integration; weights downloaded separately |
| `dev` | Tests and linting |

## Quick start

### 1. Run an offline example

```bash
fts models
fts demo --model transformer --epochs 1 --device cpu --output runs/my-first-demo
```

This generates synthetic prices, trains a small Transformer, and exercises prediction and portfolio simulation. Use `--model all` to exercise all eight trainable catalog models. Choose a new output folder for a separate run.

| Output | What to inspect |
| --- | --- |
| `runs/my-first-demo/comparison.json` | Model metrics |
| `runs/my-first-demo/transformer/predictions.csv` | Forecasts alongside observed returns |
| `runs/my-first-demo/transformer/portfolio.csv` | Daily simulated returns and trading costs |

Synthetic results verify the software workflow; market performance is evaluated separately.

### 2. Run a real-data benchmark

```bash
fts download-chenditc --provider .data/cn --release 2026-11-26
fts benchmark-cn --provider .data/cn --output runs/csi300
fts qlib-report --run-dir runs/csi300/lightgbm --output runs/csi300/plots
```

The download verifies the archive and manifest and creates a local Qlib provider. The benchmark trains the eight catalog models on historical CSI300 constituents under a shared protocol. Open `runs/csi300/plots/report.html` for Qlib's interactive diagnostics. These runs take substantially longer than the synthetic example.

The release is pinned to reproduce the recorded benchmark. For a newer snapshot, use `--release latest` with a separate provider and output directory. See the [data and benchmark guide](docs/chenditc-benchmark.md) for coverage, execution assumptions, and full reproduction instructions.

### 3. Use your own data or configuration

Import a daily CSV with `date,symbol,open,high,low,close,volume`, then train from a YAML configuration. The bundled historical index CSV is an offline example:

```bash
fts import-csv --csv "^GSPC.csv" --symbol SPX --provider .data/my-spx
fts train --config configs/transformer.yaml --provider .data/my-spx \
  --output runs/my-transformer --device cpu --no-backtest
```

Configure the universe, dates, model, and portfolio rules in the YAML file. Use `--no-backtest` for an index forecasting example. Read the [workflow guide](docs/workflow-guide.md) before importing your own prices, especially its adjustment and execution contracts.

## Model catalog

The eight trainable models include a tree baseline and seven neural architectures. The `*_mini` models are independently implemented, randomly initialized adaptations of architecture ideas for numeric financial inputs. Their names identify the design inspiration; their documentation explains the retained and omitted components.

| CLI model | Main idea | Configuration and notes |
| --- | --- | --- |
| `lightgbm` | Gradient-boosted-tree baseline | [Config](configs/lightgbm.yaml) |
| `transformer` | Temporal self-attention baseline | [Config](configs/transformer.yaml) |
| `deepseek_v41_mini` | Compressed retrieval, shared KV reuse, hyper-connections, and experts | [Config](configs/deepseek_v41_mini.yaml) · [Architecture](docs/architectures/deepseek.md) |
| `glm54_mini` | Repeated passes through shared Transformer blocks | [Config](configs/glm54_mini.yaml) · [Architecture](docs/architectures/glm_qwen.md#glm-54-adaptation-a-loop-transformer) |
| `qwen4_mini` | Gated-delta mixing, sparse attention, and experts | [Config](configs/qwen4_mini.yaml) · [Architecture](docs/architectures/glm_qwen.md#qwen4-adaptation) |
| `timesfm3_mini` | Patching, temporal/variate mixing, and forecast refinement | [Config](configs/timesfm3_mini.yaml) · [Architecture](docs/architectures/timesfm.md#timesfm3_mini) |
| `multiscale_residual_mixer` | Linear forecast path with multiscale convolution/MLP residuals | [Config](configs/multiscale_residual_mixer.yaml) · [Architecture](docs/architectures/financial.md#multiscale-residual-mixer) |
| `regime_linear_moe` | Linear experts combined by a historical-feature gate | [Config](configs/regime_linear_moe.yaml) · [Architecture](docs/architectures/financial.md#regime-gated-linear-experts) |

### Optional pretrained TimesFM

`timesfm3_pretrained` loads the official checkpoint through an explicit local adapter. It uses separately licensed weights and different inputs and pretraining from the scratch models. Install `.[timesfm]` and follow the [checkpoint setup and license guide](docs/architectures/timesfm.md#timesfm3_pretrained).

Adding `--timesfm-checkpoint .data/timesfm3-checkpoint` to `benchmark-cn` includes four declared variants: frozen 128/256-close contexts, a loop with trainable adapters, and an adapter-only control. The [loop experiment](docs/architectures/timesfm-loop.md) is an experimental adaptation. Checkpoint and derivative redistribution restrictions apply; these weights are not included in the repository.

## Data and evaluation

The CSI300 workflow uses verified chenditc Qlib data and historical index-membership intervals. Its neural models receive 157 OHLCV factors in historical windows; LightGBM uses the corresponding current-day factors. Model configurations control window length and size.

| Contract | Behavior |
| --- | --- |
| Information cutoff | Features observed through the close of session `t` |
| Forecast target | `close[t+2] / close[t+1] - 1` |
| Splits | Chronological training, validation, and test periods |
| Leakage controls | Training-only normalization; two trading sessions purged at split boundaries |
| Selection | Validation selects the checkpoint or candidate |
| Reporting | Forecast metrics, saved predictions, and optional costed portfolio simulation |

The recorded CSI300 benchmark trains on 2020–2023, validates on 2024, and evaluates signals from January 2025 through 23 November 2026. Its portfolio uses Top50/Drop5, next-close execution, and 5/15 basis points entry/exit costs. Exact dates and eligibility rules are in the [registered benchmark protocol](docs/chenditc-benchmark.md).

For multi-period evaluation, the project also provides rolling folds, cross-sectional objectives, tree/neural blends, and inference bundles. Use the [workflow guide](docs/workflow-guide.md) and [implementation map](docs/production-implementation.md) to find the relevant commands.

## Hyperparameter search

Install the search extra and run the bounded preset:

```bash
python -m pip install -e ".[search]"
fts hpo --provider .data/cn --config configs/hpo_cpu.json --output runs/hpo-cpu
```

The search framework explores conditional architecture and training settings, including model size, optimizer, learning rate, regularization, and training schedule. The [hyperparameter search guide](docs/hyperparameter-search.md) documents the implemented search space, resource budget, candidate selection, output files, and the recorded result.

The search uses chronological validation for selection. Saved trials and the selected configuration make the result reviewable; the final evaluation is reported separately. Compare the selected model with the incumbent and simple baselines under the same data contract. An inspected historical evaluation interval remains exploratory evidence when it is reused.

Keep new searches in their own output directory. The registered five-seed campaign and prospective operations pilot have separate protocols and acceptance criteria; see [current work and remaining requirements](docs/remaining-acceptance.md).

### Experiment with Mixer routing, loops, ranking and multiple horizons

The independent **Part 4** workflow compares nine fixed variants, including a Mixer–MoE hybrid, a weight-sharing looped Mixer, Huber plus same-date ranking, matched Muon/AdamW updates, and joint 1/5/10-day return heads.

```bash
fts part4 --provider .data/cn --config configs/part4_cpu.json --output runs/part4-cpu
```

The looped Mixer keeps **10,137 parameters** while making three passes through the same block. All variants use identical date splits and date batching; the optimizer ablation also verifies identical initialization, parameter-group learning rates and batch order. The 10-day target requires an eleven-session purge, so the frozen snapshot supports a shared final signal date of **11 November 2026**. These results need their own retrained controls and cannot be compared directly with the older table below.

[Part 4 guide, exact recipes and evaluation rules](docs/part4-neural-research.md) · [90-fit five-seed preset](configs/part4_full.json) · [Parallel research workflow](.github/workflows/part4-neural-research.yml)

**Completed:** all 90 fits (nine variants × two validation folds × five seeds,
12 epochs each) passed evidence verification. Validation selected the matched
AdamW Mixer (Rank IC 0.071121). Ranking weight 0.3 had the highest historical
one-day test Rank IC (0.034526), while all seven paired ablation intervals
included zero. The Transformer had the lowest test RMSE (0.025623).
[Full results and uncertainty](docs/part4-full-results.md) ·
[Independent training audit](reports/part4/training_receipt_audit.json) ·
[Verified completion workflow](https://github.com/BenjiKCF/Neural-Net-with-Financial-Time-Series-Data/actions/runs/46433952103).

Suggested project name: **MIRA — Multiscale Investment Research Architecture**.

## Current verified results

The latest bounded CPU search selected **Multiscale Residual Mixer + Muon/AdamW + Huber loss**. It screened 24 configurations, then compared two finalists and the Transformer control across two chronological validation periods and three seeds. The chosen recipe uses **10,137 parameters per model**, versus 30,561 for the control.

| Forecast | Mean validation Rank IC ↑ | Historical test Rank IC ↑ | Test RMSE ↓ |
| --- | ---: | ---: | ---: |
| **Selected Mixer** | **0.095866** | **0.045013** | **0.027116** |
| Transformer control | 0.049811 | -0.026038 | 0.027438 |
| Zero-return forecast | — | — | 0.027160 |

Validation values average six fold/seed fits. Test forecasts use equal three-seed ensembles on **21 September–23 November 2026**, with the same verified 26 November data snapshot and historical CSI300 membership. The Mixer reduces test RMSE by **1.17%** versus the control and **0.16%** versus zero return. This is an exploratory historical improvement; the evaluation period had been inspected in earlier research, and these forecast results do not establish portfolio profitability.

[Search protocol, recipe, and interpretation](docs/hyperparameter-search.md#recorded-result) · [Audited result and checkpoints](reports/hyperparameter_search/cpu_20261129/MODEL_CARD.md) · [Numerical audit](reports/hyperparameter_search/cpu_20261129/audit.json)

The earlier 12-setup benchmark and SPX/SPY experiments remain in the [research history](docs/research-history.md). The [acceptance guide](docs/remaining-acceptance.md) tracks the separate frozen study, prospective pilot, and unresolved corporate-action accounting.

## Documentation

| Task | Guide |
| --- | --- |
| Install and understand the first run | [Getting started](docs/getting-started.md) |
| Configure data, features, models, and portfolio costs | [Workflow guide](docs/workflow-guide.md) |
| Reproduce CSI300 and interpret Qlib charts | [Benchmark guide](docs/chenditc-benchmark.md) |
| Run and assess hyperparameter optimization | [Search guide and results](docs/hyperparameter-search.md) |
| Compare hybrid/looped Mixers, ranking, optimizers and return horizons | [Part 4 experiments](docs/part4-neural-research.md) |
| Understand the architecture adaptations | [DeepSeek](docs/architectures/deepseek.md) · [GLM/Qwen](docs/architectures/glm_qwen.md) · [TimesFM](docs/architectures/timesfm.md) · [Financial models](docs/architectures/financial.md) |
| Evaluate rolling folds and cross-sectional models | [Rolling screen](docs/rolling-screening.md) · [Blends](docs/rolling-blend.md) · [Cross-sectional architectures](docs/architectures/cross-sectional.md) |
| Run inference, monitoring, or paper workflows | [Operations](docs/production-operation.md) · [Implementation map](docs/production-implementation.md) |
| Review current campaign and promotion requirements | [Remaining acceptance](docs/remaining-acceptance.md) · [Five-seed campaign](docs/five-seed-campaign.md) |
| Inspect previous experiments and evidence | [Research history](docs/research-history.md) · [Legacy audit](docs/legacy-audit.md) |

### Reproduce the three-seed architecture comparison

For the earlier bundled-SPX comparison, use the [archived reproduction commands](docs/research-history.md#reproduce-the-three-seed-architecture-comparison) and [original validation report](docs/architecture-validation.md). The historical index example and CSI300 stock-panel benchmark use different data and portfolio rules.

## Development

```bash
python -m pip install -e ".[dev,neural,search]"
ruff check src tests
python -m pytest -q
```

CI exercises Python 3.10 and 3.12 with CPU PyTorch, including the offline demo and recorded backtest. Official-checkpoint tests use small test doubles; they do not download the separately licensed weights.

Built with [Microsoft Qlib](https://github.com/microsoft/qlib) and [PyTorch](https://pytorch.org/). See the [dependency policy](docs/workflow-guide.md#dependency-policy) for supported versions.
