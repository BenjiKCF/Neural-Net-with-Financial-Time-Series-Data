# MIRA — Multiscale Investment Research Architecture

![MIRA — Multiscale Investment Research Architecture: Qlib workflows, compact models, reproducible results](docs/assets/hero.svg)

[![CI](https://github.com/BenjiKCF/MIRA/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/BenjiKCF/MIRA/actions/workflows/ci.yml)
[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](docs/getting-started.md)
[![Qlib 0.9.7](https://img.shields.io/badge/Qlib-0.9.7-14b8a6)](https://github.com/microsoft/qlib)

**MIRA is a Python research framework for training financial forecasters, comparing models, and evaluating stock portfolios.** It combines PyTorch models with Qlib data, chronological evaluation, portfolio simulation, and native diagnostic charts.

Start with an offline CPU demo, then use a verified daily market-data snapshot or import your own OHLCV data. Each research workflow saves its configuration, predictions, metrics, and provenance so results can be inspected and reproduced.

[Getting started](docs/getting-started.md) · [Quick start](#quick-start) · [Model catalog](#model-catalog) · [Hyperparameter search](#hyperparameter-search) · [Verified results](#current-verified-results) · [Documentation](#documentation)

## Install

Use **Python 3.10–3.12**; Python 3.12 is recommended. The CLI supports CPU and NVIDIA CUDA. Follow the [operating-system setup guide](docs/getting-started.md) for Windows PowerShell, macOS dependencies, CPU-only PyTorch, and common installation errors.

On Linux or macOS, from a terminal:

```bash
git clone https://github.com/BenjiKCF/MIRA.git
cd MIRA
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[neural,visualization]"
```

On macOS, install the `libomp` runtime as described in the setup guide before installing LightGBM. You can also [download the project ZIP](https://github.com/BenjiKCF/MIRA/archive/refs/heads/master.zip) and run the installation commands from its extracted folder.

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

The looped Mixer keeps **10,137 parameters** while making three passes through the same block. All variants use identical date splits and date batching; the optimizer ablation also verifies identical initialization, parameter-group learning rates and batch order. The 10-day target requires an eleven-session purge, so the frozen snapshot supports a shared final signal date of **11 November 2026**. The completed 90-fit study and its retrained controls appear in the [results section](#part-4-all-nine-matched-variants).

[Part 4 guide, exact recipes and evaluation rules](docs/part4-neural-research.md) · [90-fit five-seed preset](configs/part4_full.json) · [Parallel research workflow](.github/workflows/part4-neural-research.yml)

## Current verified results

<!-- Generated by scripts/render_results_overview.py. -->

The completed **48-trial search** selected **Regime Linear MoE + AdamW**, with historical test Rank IC **0.056088**. The separate **90-fit Part 4 study** completed all nine architecture/training ablations. The [complete results report](docs/results-overview.md) includes IC, Rank IC, RMSE, MAE, fold stability, paired intervals, horizon coverage and compute receipts.

| Study | Search / confirmation | Per-fit confirmation budget | Historical test signals | Validation selection |
| --- | --- | --- | --- | --- |
| [Stage 2: 48-trial search](reports/hyperparameter_search/stage2_20261130/MODEL_CARD.md) | 48 trials; 40 confirmation fits | 12 epochs · 5 seeds | 2026-09-21–2026-11-23 | Regime Linear MoE (selected) |
| [Initial 24-trial search](reports/hyperparameter_search/cpu_20261129/MODEL_CARD.md) | 24 trials; 18 confirmation fits | 6 epochs · 3 seeds | 2026-09-21–2026-11-23 | Multiscale Residual Mixer (selected) |
| [Part 4 matched ablations](docs/part4-full-results.md) | 9 variants; 90 fits | 12 epochs · 5 seeds | 2026-09-09–2026-11-11 | Mixer · matched AdamW |

All studies use the **26 November 2026** snapshot. Their budgets and data contracts differ: HPO uses sample batches and a two-session purge; Part 4 uses date batches and an eleven-session purge. Compare models within their study. These reused historical periods provide exploratory evidence, and portfolio profitability remains unproven. Validation SD measures variation across fold/seed fits; it is not a confidence interval.

### Stage 2: 48-trial search

| Forecast | Parameters | Validation Rank IC, mean ± SD ↑ | Test Rank IC ↑ | Test RMSE ↓ | RMSE gain vs zero ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regime Linear MoE (selected) | 10,850 | 0.085759 ± 0.030587 | 0.056088 | 0.027062 | +0.359% |
| Transformer (control) | 30,561 | 0.058010 ± 0.012804 | -0.022207 | 0.027390 | -0.847% |
| Zero-return forecast | 0 | — | — | 0.027160 | — |

Validation averages 2 folds × 5 seeds; test forecasts average 5 final-fold seeds on **2026-09-21–2026-11-23**. The selected model has **64.50% fewer parameters** and **1.20% lower test RMSE** than its retrained Transformer control (same confirmation epochs/folds/seeds; batch sizes and optimizer steps can differ). Its paired test Rank IC advantage is **+0.078295**, exploratory 95% interval **[+0.014962, +0.135201]**. That interval is unadjusted for previous historical reuse.

[Full selection, metrics and configuration](docs/results-overview.md) · [Audited evidence](reports/hyperparameter_search/stage2_20261130/MODEL_CARD.md)

### Initial 24-trial search

| Forecast | Parameters | Validation Rank IC, mean ± SD ↑ | Test Rank IC ↑ | Test RMSE ↓ | RMSE gain vs zero ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Multiscale Residual Mixer (selected) | 10,137 | 0.095866 ± 0.017537 | 0.045013 | 0.027116 | +0.161% |
| Transformer (control) | 30,561 | 0.049811 ± 0.014524 | -0.026038 | 0.027438 | -1.024% |
| Zero-return forecast | 0 | — | — | 0.027160 | — |

Validation averages 2 folds × 3 seeds; test forecasts average 3 final-fold seeds on **2026-09-21–2026-11-23**. The selected model has **66.83% fewer parameters** and **1.17% lower test RMSE** than its retrained Transformer control (same confirmation epochs/folds/seeds; batch sizes and optimizer steps can differ). Its paired test Rank IC advantage is **+0.071051**, exploratory 95% interval **[+0.007534, +0.129768]**. That interval is unadjusted for previous historical reuse.

[Full selection, metrics and configuration](docs/results-overview.md) · [Audited evidence](reports/hyperparameter_search/cpu_20261129/MODEL_CARD.md)

**Measured change from the initial search:** On the same 11,977 forecast endpoints and 11,972 observed labels, Stage 2's selected MoE has **+0.011075 higher test Rank IC** and **0.199% lower RMSE** than the initial search's selected Mixer. The post-hoc paired 95% Rank IC interval **[-0.003017, +0.022951] includes zero**. Confirmation changed from six epochs/three seeds to twelve epochs/five seeds; the difference does not isolate an architecture or optimizer gain. [Same-endpoint comparison audit](reports/hyperparameter_search/stage2_comparison_audit.json)

### Part 4: all nine matched variants

| Variant | Parameters | Validation Rank IC, mean ± SD ↑ | Test Rank IC ↑ | Test RMSE ↓ | RMSE gain vs zero ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Mixer · matched AdamW†** | 10,137 | 0.071121 ± 0.043812 | 0.020172 | 0.025776 | -0.319% |
| Looped Mixer · 3 passes | 10,137 | 0.071105 ± 0.043915 | 0.020181 | 0.025775 | -0.316% |
| Mixer · Muon + AdamW | 10,137 | 0.071089 ± 0.043816 | 0.020194 | 0.025776 | -0.319% |
| Mixer · ranking 0.1 | 10,137 | 0.070966 ± 0.040972 | 0.026211 | 0.025759 | -0.253% |
| Mixer–MoE hybrid | 12,808 | 0.070453 ± 0.044817 | 0.016024 | 0.025796 | -0.398% |
| Mixer · 1/5/10-day heads | 11,461 | 0.070019 ± 0.044146 | 0.018447 | 0.025789 | -0.371% |
| Mixer · ranking 0.3 | 10,137 | 0.070017 ± 0.036288 | 0.034526 | 0.025735 | -0.159% |
| Combined · loop/MoE/rank/heads | 16,780 | 0.064590 ± 0.047273 | 0.032282 | 0.025743 | -0.192% |
| Transformer | 30,561 | 0.058718 ± 0.046582 | 0.029669 | 0.025623 | +0.277% |

† **Validation selected matched AdamW.** Rows stay in validation order; SD describes variation across the ten fold/seed fits, not a confidence interval. Positive RMSE gain means lower error than zero return (RMSE **0.025694**). The ranking-0.3 Mixer has the highest observed one-day test Rank IC, while the Transformer has the lowest RMSE. **All seven paired ablation intervals include zero**, so none establishes an independent improvement from Muon, looping, routing, ranking or joint horizons under this budget.

![Part 4 scorecard with validation variation and zero-return comparison](docs/assets/results/part4-scorecard.svg)

The 5- and 10-day heads, full IC/MAE tables, paired uncertainty and training-resource records are in the [detailed results report](docs/results-overview.md). [Part 4 protocol and recipes](docs/part4-neural-research.md) · [Independent training audit](reports/part4/training_receipt_audit.json)

Earlier CSI300 and SPX/SPY experiments remain in [research history](docs/research-history.md). The [acceptance guide](docs/remaining-acceptance.md) tracks the separate frozen study, prospective pilot and corporate-action accounting requirements.

The [Stage 3 architecture search proposal](docs/architecture-search-stage3.md) sets out the next validation-led comparisons and their budgets; it is a proposal, not an executed result.

<!-- End generated results. -->

## Documentation

| Task | Guide |
| --- | --- |
| Install and understand the first run | [Getting started](docs/getting-started.md) |
| Configure data, features, models, and portfolio costs | [Workflow guide](docs/workflow-guide.md) |
| Reproduce CSI300 and interpret Qlib charts | [Benchmark guide](docs/chenditc-benchmark.md) |
| Run and assess hyperparameter optimization | [Search guide and results](docs/hyperparameter-search.md) |
| Compare verified results, uncertainty, horizons and resource costs | [Complete results report](docs/results-overview.md) |
| Plan the next architecture comparisons and validation budget | [Stage 3 search proposal](docs/architecture-search-stage3.md) |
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
