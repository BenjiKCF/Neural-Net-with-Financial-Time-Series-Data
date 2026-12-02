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

This generates synthetic prices, trains a small Transformer, and exercises prediction and portfolio simulation. Use `--model all` to exercise the eight current default models, including the Inkling loop. The historical GLM adaptation remains available explicitly as `--model glm54_mini`. Choose a new output folder for a separate run.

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

The download verifies the archive and manifest and creates a local Qlib provider. This registered benchmark retains its original eight models, including GLM, on historical CSI300 constituents so archived runs remain reproducible. For new Inkling research on the same snapshot, use the [Inkling preset](#inkling-looping-transformer). Open `runs/csi300/plots/report.html` for Qlib's interactive diagnostics. These runs take substantially longer than the synthetic example.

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

The current default selection includes a tree baseline and seven neural architectures. **Inkling 2 Mini supplies the active looping-Transformer structure.** A ninth supported model, the earlier GLM loop, retains its original identity for replay and explicit comparisons. The `*_mini` models are independently implemented, randomly initialized adaptations of architecture ideas for numeric financial inputs. Their names identify the design inspiration; the [model provenance and bibliography](docs/model-provenance.md) identifies the original papers or official technical releases and explains the retained and omitted components. Recent research hybrids use a separate search registry.

| CLI model | Main idea | Primary source / relationship | Configuration and notes |
| --- | --- | --- | --- |
| `lightgbm` | Gradient-boosted-tree baseline | [Ke et al., NeurIPS 2017](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) | [Config](configs/lightgbm.yaml) |
| `transformer` | Temporal self-attention baseline | [Vaswani et al., NeurIPS 2017](https://arxiv.org/abs/1706.03762), numeric sequence adaptation | [Config](configs/transformer.yaml) |
| `deepseek_v41_mini` | Compressed retrieval, shared KV reuse, hyper-connections, and experts | [DeepSeek-AI, 2026 technical report/model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), local adaptation | [Config](configs/deepseek_v41_mini.yaml) · [Architecture](docs/architectures/deepseek.md) |
| `inkling2_mini` | Prelude, two shared middle blocks run three times, gated cross-pass messages and attention residuals, then coda | [Thinking Machines Lab, Inkling 2 Mini, 2026 technical release](https://thinkingmachines.ai/news/inkling-2-mini/), compact financial adaptation | [Config](configs/inkling2_mini.yaml) · [Architecture](docs/architectures/inkling.md) |
| `qwen4_mini` | Gated-delta mixing, sparse attention, and experts | [Qwen Team, Qwen4-Max, 2026 technical release](https://qwen.ai/blog?id=qwen4-max), local adaptation | [Config](configs/qwen4_mini.yaml) · [Architecture](docs/architectures/glm_qwen.md#qwen4-adaptation) |
| `timesfm3_mini` | Patching, temporal/variate mixing, and forecast refinement | [Jain and Sen, Google Research, 2026](https://www.research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/), local adaptation | [Config](configs/timesfm3_mini.yaml) · [Architecture](docs/architectures/timesfm.md#timesfm3_mini) |
| `multiscale_residual_mixer` | Linear forecast path with multiscale convolution/MLP residuals | MIRA design; [TSMixer](https://arxiv.org/abs/2303.06053) / [TimeMixer](https://proceedings.iclr.cc/paper_files/paper/2024/hash/a7ac8a21e5a27e7ab31a5f42a0117bdb-Abstract-Conference.html) inspiration | [Config](configs/multiscale_residual_mixer.yaml) · [Architecture](docs/architectures/financial.md#multiscale-residual-mixer) |
| `regime_linear_moe` | Linear experts combined by a historical-feature gate | MIRA design; [Jacobs et al., 1991](https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf) MoE principle | [Config](configs/regime_linear_moe.yaml) · [Architecture](docs/architectures/financial.md#regime-gated-linear-experts) |
| `glm54_mini` (historical) | Shared Transformer body, first-pass sparse KV reuse and per-pass gates | [Z.ai, GLM-5.4, 2026 technical release](https://z.ai/blog/glm-5.4?lang=en), earlier local adaptation | [Replay config](configs/glm54_mini.yaml) · [Original architecture](docs/architectures/glm_qwen.md#glm-54-adaptation-a-loop-transformer) |

### Inkling looping Transformer

Every core pass starts from the embedding/prelude residual bank. The previous pass's two core block outputs enter through separate learned Q/K/V/feed-forward readers and keep/gain gates. This preserves Inkling's defining reset-and-message recurrence, attention over block outputs, and shared middle weights. The [architecture guide](docs/architectures/inkling.md) records the exact equations and financial adaptations.

```bash
fts demo --model inkling2_mini --epochs 1 --device cpu --output runs/inkling-check
fts train --config configs/inkling2_mini.yaml --provider .data/my-spx \
  --output runs/inkling-train --device cpu --no-backtest
```

The compact preset uses width 32, four heads, one layer per each of four residual blocks, four experts with top-2 routing, gate rank 8, and three core passes: **four stored layers and eight layer applications**. It is randomly initialized and does not load the original language model's weights. Published GLM metrics keep their original model label; market performance for Inkling is **not yet established**.

The separate [bounded Inkling search preset](configs/hpo_inkling2_cpu.json) uses the pinned CSI300 snapshot and validation-selected loop depths, with a retrained Transformer control:

```bash
fts hpo --provider .data/cn --config configs/hpo_inkling2_cpu.json \
  --output runs/inkling2-hpo
```

Existing registered searches keep their original presets. The new preset has not been reported as a completed market experiment.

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

The looped Mixer keeps **10,137 parameters** while making three passes through the same block. All variants use identical date splits and date batching; the optimizer ablation also verifies identical initialization, parameter-group learning rates and batch order. The 10-day target requires an eleven-session purge, so the frozen snapshot supports a shared final signal date of **11 November 2026**. The completed 90-fit study and its retrained controls appear in the [unified results table](#unified-one-day-results).

[Part 4 guide, exact recipes and evaluation rules](docs/part4-neural-research.md) · [90-fit five-seed preset](configs/part4_full.json) · [Parallel research workflow](.github/workflows/part4-neural-research.yml)

### Search the 2026 spectral and patch hybrids

The [2026 research preset](configs/hpo_research2026.json) searches three local hybrids: **Spectral Regime MoE**, inspired by [M²FMoE (Huang et al., AAAI 2026)](https://arxiv.org/abs/2601.08631); **Progressive Patch Mixer**, inspired by [SEMixer (Zhang et al., WWW 2026)](https://arxiv.org/abs/2602.16220v3); and **Spectral Patch MoE**, which combines both mechanisms. The spectral families also expose optional direct expert supervision inspired by [EliMoE (El Mahtout and Ziel, 2026 preprint)](https://arxiv.org/abs/2605.10330v4). The [provenance guide](docs/model-provenance.md#2026-research-hybrids) describes the exact adaptations and omitted paper components.

```bash
fts hpo --provider .data/cn --config configs/hpo_research2026.json \
  --output runs/hpo-research2026
```

The preset screens 24 trials, then confirms the top two new candidates alongside the original Mixer recipe, Stage 2 MoE recipe and Transformer. Each confirmation uses 12 epochs, two chronological folds and five seeds, for up to 50 fits. Every reference is retrained under the new study, and validation selects among all confirmed candidates. The completed, audited H3 study appears in the unified results table below.

Use the [native Qlib backtest guide](docs/hpo-qlib-backtest.md) to replay a completed study's selected forecast and controls with the fixed Top50/Drop5 portfolio and transaction-cost assumptions.

### Five-day panel benchmark — independently recovered evidence

**42/42 validation fits and all seven historical test forecast sets recovered and independently checked; the original workflow stage failed before producing its final result JSON/manifest.** This is recovery of saved predictions, not a clean end-to-end workflow pass. MIRA-R won validation (0.093451 Rank IC) but underperformed the fixed MoE on the reused test (−0.019212 vs +0.005488; difference −0.024700, exploratory 95% interval [−0.043139, −0.005031]). Mixer has the highest observed test Rank IC, but selection remains MIRA-R. No learned arm beats zero-return RMSE.

| Model | Params | Validation Rank IC ± SD | Test IC | Test Rank IC | Test RMSE | Test MAE | Δ Rank IC vs MoE (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MIRA-R (validation-selected) | 61,928 | 0.093451 ± 0.080396 | -0.038107 | -0.019212 | 0.060733 | 0.042969 | -0.024700 [-0.043139, -0.005031] |
| Multiscale Residual Mixer | 10,137 | 0.091986 ± 0.103488 | -0.016857 | 0.005627 | 0.059295 | 0.042056 | 0.000139 [-0.001590, 0.001869] |
| Regime Linear MoE | 10,850 | 0.091446 ± 0.102950 | -0.016957 | 0.005488 | 0.059269 | 0.042037 | Reference |
| Static gate | 38,526 | 0.086074 ± 0.109200 | -0.134625 | -0.077748 | 0.062330 | 0.043766 | -0.083236 [-0.148837, -0.009785] |
| Multiscale linear | 629 | 0.077793 ± 0.081582 | -0.029278 | -0.004417 | 0.059554 | 0.042161 | -0.009906 [-0.032915, 0.016642] |
| StockMamba-inspired rank | 61,038 | 0.060161 ± 0.049608 | -0.020989 | -0.015774 | 0.058827 | 0.041645 | -0.021262 [-0.123443, 0.074284] |
| StockMamba-inspired MSE | 61,038 | 0.038923 ± 0.067103 | -0.125929 | -0.088704 | 0.059065 | 0.041712 | -0.094192 [-0.203482, 0.009319] |
| Zero return | 0 | — | Undefined | Undefined | 0.058355 | 0.041380 | — |

Frozen chenditc 2026-11-26, 157 factors, CSI300 decision-date panel moments, next-close entry and five-day return, 120 training and 20 validation sessions, two chronological folds, six epochs, seeds 7/42/2026, 8-session lookback, AdamW LR 0.0013, weight decay 0.00001, gradient clip 1. MIRA-R: width 32, 4 temporal heads, 2 stock heads, state dimension 8, 3 experts, rank loss tail weight 2 and IC weight 0.1. Test: 2026-09-09–2026-11-11, 40 sessions, 11,948 finite labels from 11,973 forecasts. Paired intervals use 2,000 circular five-session block draws, seed 913. SD is sample SD across six validation fits, not independent market uncertainty. No superiority comparison to one-day models or published StockMamba; the local SSD-style architecture is an adaptation, not official code or exact 221-input reproduction.

**Input coverage:** 92,227 observed-close endpoints across 332 historical members; every required native OHLCV and VWAP field is finite on those endpoints. CSI300/CSI500/CSI800 each have 308/308 finite sessions of native OHLC, volume and amount. This passes field coverage, not economic provenance, index units or the exact 63 descriptors. The full Alpha158+63 reproduction remains unqualified.

**Evidence:** [Original run](https://github.com/BenjiKCF/MIRA/actions/runs/46643405097) · [Retained 11.7 MB artifact](https://github.com/BenjiKCF/MIRA/actions/runs/46643405097/artifacts/15488435604) · [Reusable CPU image archive](https://github.com/BenjiKCF/MIRA/actions/runs/46643405097/artifacts/15487805438). The downloaded result ZIP SHA-256 matches GitHub's digest `26fc8f74bb8ec44fa9cc3a07b8f647d9931a3c61a4c2afaedfc774aed703cd17`. Independent audit checked all 189 ZIP members by CRC, all 42 numerical weight archives against fit receipt hashes and finiteness, exact fold/model/seed roster, best epoch, common validation/test endpoint labels, daily metrics (maximum difference 3.82e-9), ranking lock and paired intervals. It did not replay inference or re-extract features. The image build/upload passed; its 1.51 GB ZIP digest is GitHub-reported, not independently re-downloaded. No physical deployment. The original matched-control stage failed, but targeted recovery completed the controls and finalized the panel result/manifest without retraining. Longer-history HPO remains log-only because its evidence upload failed.

[Machine-readable independent recovery audit](reports/panel-five-day/recovered-46643405097.json) · [Model and configuration](docs/stockmamba-panel-benchmark.md).

### Recovery status (2026-12-02)

[Recovery and longer-history evidence status](docs/research-recovery-status.md): the 42-fit five-day study is independently recovered above/below from its retained artifact. The 240-session one-day HPO completed training and its in-run evidence audit, but the upload failed due to directory permissions; its log-only summary is not independently verified or included in the verified metric tables. Targeted recovery has now restored the panel result/manifest and completed the missing matched controls, without repeating the 42 fits or HPO.

### Matched one-day controls (H2, final fold)

The independently verified [targeted recovery](docs/matched-controls-verified.md) completed the missing LightGBM/ridge forecasts on the same frozen H2 provider, 157 factors, one-day labels and 40 historical test dates (2026-09-21–2026-11-23; 11,972 finite labels). This comparison is separate from the five-day panel.

| Model | Test IC | Test Rank IC | Test RMSE | Test MAE |
| --- | ---: | ---: | ---: | ---: |
| H2 Regime Linear MoE (5-seed ensemble) | 0.045572 | 0.056088 | 0.027062 | 0.018565 |
| LightGBM (single fit) | -0.035779 | -0.044406 | 0.027297 | 0.018733 |
| Ridge (single fit) | -0.014212 | -0.005785 | 0.027538 | 0.018917 |
| Zero return | Undefined | Undefined | 0.027160 | — |

H2-minus-control daily Rank IC: +0.100494 [0.015066, 0.178483] vs LightGBM and +0.061873 [0.014877, 0.107388] vs Ridge (exploratory 95% circular date-block intervals). LightGBM: LR 0.03, 31 leaves, min child 30, best iteration 28/300 via validation L2; Ridge: alpha 10 selected by validation Rank IC from five candidates. H2: 10,850 parameters, width 64, depth 3, lookback 32, AdamW 0.0013136548, Huber delta 0.75753048. [Full recipes, verification and limitations](docs/matched-controls-verified.md) · [Evidence archive](https://github.com/BenjiKCF/MIRA/actions/runs/46731189252/artifacts/15534576436). Matched roster, not equal compute; no prospective or profitability claim. The separate 240-session HPO remains log-only and is excluded from verified tables.

## Current verified results

<!-- Generated by scripts/render_results_overview.py. -->

The completed **24-trial 2026 technique search (H3)** and **50 confirmation fits** did **not confirm a 2026 hybrid upgrade**. Validation selected the **retrained original Mixer** using **Muon + AdamW**. The **Stage 2 MoE recipe remains the historical test leader**, with Rank IC **0.056088**, compared with **0.033131** for the validation-selected Mixer. These are different roles: the historical ranking does not replace the locked validation choice. The separate **90-fit Part 4 study** completed all nine architecture/training ablations. The [complete results report](docs/results-overview.md) includes fold stability, paired intervals, horizon coverage and compute receipts. All common forecast metrics appear together below, with paper sources and experiment identity.

| Experiment key / study | Search / confirmation | Per-fit confirmation budget | Historical test signals | Validation selection |
| --- | --- | --- | --- | --- |
| **H3** · [2026 technique search](reports/hyperparameter_search/research2026_20261201/MODEL_CARD.md) | 24 trials; 50 confirmation fits | 12 epochs · 5 seeds | 2026-09-21–2026-11-23 | Multiscale Residual Mixer (H1 recipe; selected) |
| **H2** · [Stage 2: 48-trial search](reports/hyperparameter_search/stage2_20261130/MODEL_CARD.md) | 48 trials; 40 confirmation fits | 12 epochs · 5 seeds | 2026-09-21–2026-11-23 | Regime Linear MoE (selected) |
| **H1** · [Initial 24-trial search](reports/hyperparameter_search/cpu_20261129/MODEL_CARD.md) | 24 trials; 18 confirmation fits | 6 epochs · 3 seeds | 2026-09-21–2026-11-23 | Multiscale Residual Mixer (selected) |
| **P4** · [Part 4 matched ablations](docs/part4-full-results.md) | 9 variants; 90 fits | 12 epochs · 5 seeds | 2026-09-09–2026-11-11 | Mixer · matched AdamW |

All studies use the **26 November 2026** snapshot. Their budgets and data contracts differ: HPO uses sample batches and a two-session purge; Part 4 uses date batches and an eleven-session purge. Compare models within their study. These reused historical periods provide exploratory evidence. Historical portfolio results, when available, have a separate execution and cost contract.

### Unified one-day results

| Experiment | Model / source | Parameters | Validation Rank IC, mean ± SD ↑ | Validation RMSE ↓ | Test IC ↑ | Test Rank IC ↑ | Test RMSE ↓ | Test MAE ↓ | RMSE gain vs zero ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [H3](reports/hyperparameter_search/research2026_20261201/result.json) | **Multiscale Residual Mixer (H1 recipe; selected)†** [MIRA design](docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,137 | 0.096642 ± 0.015674 | 0.024555 | 0.019233 | 0.033131 | 0.027153 | 0.018620 | +0.024% |
| [H3](reports/hyperparameter_search/research2026_20261201/result.json) | Regime Linear MoE (H2 recipe) [MIRA design](docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,850 | 0.085759 ± 0.030587 | 0.024689 | 0.045572 | 0.056088 | 0.027062 | 0.018565 | +0.359% |
| [H3](reports/hyperparameter_search/research2026_20261201/result.json) | Progressive Patch Mixer (trial-0015) [Zhang et al., 2026](https://arxiv.org/abs/2602.16220v3) | 7,961 | 0.084741 ± 0.013057 | 0.024693 | — | — | — | — | — |
| [H3](reports/hyperparameter_search/research2026_20261201/result.json) | Progressive Patch Mixer (trial-0016) [Zhang et al., 2026](https://arxiv.org/abs/2602.16220v3) | 11,903 | 0.079361 ± 0.028384 | 0.024476 | — | — | — | — | — |
| [H3](reports/hyperparameter_search/research2026_20261201/result.json) | Transformer (control) [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762) | 30,561 | 0.058010 ± 0.012804 | 0.025161 | -0.031760 | -0.022207 | 0.027390 | 0.018772 | -0.847% |
| [H3](reports/hyperparameter_search/research2026_20261201/result.json) | Zero return | 0 | — | — | — | — | 0.027160 | 0.018664 | Reference |
| [H2](reports/hyperparameter_search/stage2_20261130/result.json) | **Regime Linear MoE (selected)†** [MIRA design](docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,850 | 0.085759 ± 0.030587 | 0.024689 | 0.045572 | 0.056088 | 0.027062 | 0.018565 | +0.359% |
| [H2](reports/hyperparameter_search/stage2_20261130/result.json) | Regime Linear MoE (trial-0041) [MIRA design](docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,850 | 0.078476 ± 0.030067 | 0.024550 | — | — | — | — | — |
| [H2](reports/hyperparameter_search/stage2_20261130/result.json) | Regime Linear MoE (trial-0040) [MIRA design](docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,850 | 0.078101 ± 0.030024 | 0.024538 | — | — | — | — | — |
| [H2](reports/hyperparameter_search/stage2_20261130/result.json) | Transformer (control) [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762) | 30,561 | 0.058010 ± 0.012804 | 0.025161 | -0.031760 | -0.022207 | 0.027390 | 0.018772 | -0.847% |
| [H2](reports/hyperparameter_search/stage2_20261130/result.json) | Zero return | 0 | — | — | — | — | 0.027160 | 0.018664 | Reference |
| [H1](reports/hyperparameter_search/cpu_20261129/result.json) | **Multiscale Residual Mixer (selected)†** [MIRA design](docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,137 | 0.095866 ± 0.017537 | 0.024570 | 0.030474 | 0.045013 | 0.027116 | 0.018611 | +0.161% |
| [H1](reports/hyperparameter_search/cpu_20261129/result.json) | Regime Linear MoE (trial-0008) [MIRA design](docs/model-provenance.md#mira-mixer-and-moe-designs) | 2,210 | 0.089262 ± 0.027377 | 0.024677 | — | — | — | — | — |
| [H1](reports/hyperparameter_search/cpu_20261129/result.json) | Transformer (control) [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762) | 30,561 | 0.049811 ± 0.014524 | 0.024832 | -0.036388 | -0.026038 | 0.027438 | 0.018809 | -1.024% |
| [H1](reports/hyperparameter_search/cpu_20261129/result.json) | Zero return | 0 | — | — | — | — | 0.027160 | 0.018664 | Reference |
| [P4](reports/part4/full_20261130/result.json) | **Mixer · matched AdamW†** [MIRA design](docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,137 | 0.071121 ± 0.043812 | 0.030183 | 0.013707 | 0.020172 | 0.025776 | 0.017554 | -0.319% |
| [P4](reports/part4/full_20261130/result.json) | Looped Mixer · 3 passes [MIRA design](docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,137 | 0.071105 ± 0.043915 | 0.030183 | 0.013850 | 0.020181 | 0.025775 | 0.017553 | -0.316% |
| [P4](reports/part4/full_20261130/result.json) | Mixer · Muon + AdamW [MIRA design](docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,137 | 0.071089 ± 0.043816 | 0.030183 | 0.013716 | 0.020194 | 0.025776 | 0.017554 | -0.319% |
| [P4](reports/part4/full_20261130/result.json) | Mixer · ranking 0.1 [MIRA design](docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,137 | 0.070966 ± 0.040972 | 0.030199 | 0.019185 | 0.026211 | 0.025759 | 0.017538 | -0.253% |
| [P4](reports/part4/full_20261130/result.json) | Mixer–MoE hybrid [MIRA design](docs/model-provenance.md#mira-mixer-and-moe-designs) | 12,808 | 0.070453 ± 0.044817 | 0.030163 | 0.010735 | 0.016024 | 0.025796 | 0.017567 | -0.398% |
| [P4](reports/part4/full_20261130/result.json) | Mixer · 1/5/10-day heads [MIRA design](docs/model-provenance.md#mira-mixer-and-moe-designs) | 11,461 | 0.070019 ± 0.044146 | 0.030166 | 0.012065 | 0.018447 | 0.025789 | 0.017560 | -0.371% |
| [P4](reports/part4/full_20261130/result.json) | Mixer · ranking 0.3 [MIRA design](docs/model-provenance.md#mira-mixer-and-moe-designs) | 10,137 | 0.070017 ± 0.036288 | 0.030292 | 0.028525 | 0.034526 | 0.025735 | 0.017518 | -0.159% |
| [P4](reports/part4/full_20261130/result.json) | Combined · loop/MoE/rank/heads [MIRA design](docs/model-provenance.md#mira-mixer-and-moe-designs) | 16,780 | 0.064590 ± 0.047273 | 0.030172 | 0.019498 | 0.032282 | 0.025743 | 0.017518 | -0.192% |
| [P4](reports/part4/full_20261130/result.json) | Transformer [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762) | 30,561 | 0.058718 ± 0.046582 | 0.030173 | 0.022006 | 0.029669 | 0.025623 | 0.017446 | +0.277% |
| [P4](reports/part4/full_20261130/evaluation/mixer_adamw_matched_predictions.csv.gz) | Zero return | 0 | — | — | — | — | 0.025694 | 0.017582 | Reference |

† Validation-selected within its experiment. Rows are grouped by experiment and retain validation order so the common metrics remain tied to their training and data protocols. **— means undefined or not evaluated, never zero.** HPO finalists without test evaluation retain their validation metrics. SD is the population variation across fold/seed fits, not a confidence interval. Parameters are counted per seed model; test predictions average the final-fold seeds listed in the experiment key. IC and Rank IC are mean daily cross-sectional Pearson and Spearman correlations. RMSE/MAE are in fractional-return units. RMSE gain is `100 × (1 − model RMSE / that experiment's zero-return RMSE)`; positive means lower error. Citations identify paper-derived mechanisms; [model provenance](docs/model-provenance.md) distinguishes local MIRA designs, adaptations and official pretrained models.

### What the experiments establish

**No 2026 hybrid upgrade was confirmed in H3.** Validation selected **Multiscale Residual Mixer (H1 recipe; selected)**, with mean Rank IC **0.096642 ± 0.015674**. The two confirmed new candidates were Progressive Patch Mixers: `trial-0015` at **0.084741**; `trial-0016` at **0.079361**. Both ranked below the retrained original Mixer and Stage 2 MoE references. No spectral-family candidate advanced to confirmation in this bounded search. The new finalists have validation evidence only; their historical test cells remain —.

**Validation selection and the historical test leader differ.** The selected Mixer's test Rank IC is **0.033131**; **Regime Linear MoE (H2 recipe)** has the highest observed test Rank IC (**0.056088**) among the evaluated H3 forecasts. The locked selection remains the Mixer. The MoE's stronger historical forecasts describe this reused interval and do not trigger reselection. H3's MoE and Transformer repeat the H2 recipes on the same market dates; their reproduced metrics do not add an independent evaluation period.

**H3 — 2026 technique search.** Validation averages 2 folds × 5 seeds; test forecasts average 5 final-fold seeds on **2026-09-21–2026-11-23**. The selected model has **66.83% fewer parameters** and **0.86% lower test RMSE** than its retrained Transformer control (same confirmation epochs/folds/seeds; batch sizes and optimizer steps can differ). Its paired test Rank IC difference is **+0.055338**, exploratory 95% interval **[+0.006225, +0.101864]**. That interval is unadjusted for previous historical reuse.

[Audited evidence](reports/hyperparameter_search/research2026_20261201/MODEL_CARD.md)

Retrained recipe references use this experiment's confirmation budget. Selected minus Regime Linear MoE (H2 recipe): **-0.022957** test Rank IC, exploratory 95% interval **[-0.037194, -0.004866]**. These paired intervals are unadjusted for repeated searches and historical reuse.

**H2 — Stage 2: 48-trial search.** Validation averages 2 folds × 5 seeds; test forecasts average 5 final-fold seeds on **2026-09-21–2026-11-23**. The selected model has **64.50% fewer parameters** and **1.20% lower test RMSE** than its retrained Transformer control (same confirmation epochs/folds/seeds; batch sizes and optimizer steps can differ). Its paired test Rank IC difference is **+0.078295**, exploratory 95% interval **[+0.014962, +0.135201]**. That interval is unadjusted for previous historical reuse.

[Audited evidence](reports/hyperparameter_search/stage2_20261130/MODEL_CARD.md)

**H1 — Initial 24-trial search.** Validation averages 2 folds × 3 seeds; test forecasts average 3 final-fold seeds on **2026-09-21–2026-11-23**. The selected model has **66.83% fewer parameters** and **1.17% lower test RMSE** than its retrained Transformer control (same confirmation epochs/folds/seeds; batch sizes and optimizer steps can differ). Its paired test Rank IC difference is **+0.071051**, exploratory 95% interval **[+0.007534, +0.129768]**. That interval is unadjusted for previous historical reuse.

[Audited evidence](reports/hyperparameter_search/cpu_20261129/MODEL_CARD.md)

**Measured change from the initial search:** On the same 11,977 forecast endpoints and 11,972 observed labels, Stage 2's selected MoE has **+0.011075 higher test Rank IC** and **0.199% lower RMSE** than the initial search's selected Mixer. The post-hoc paired 95% Rank IC interval **[-0.003017, +0.022951] includes zero**. Confirmation changed from six epochs/three seeds to twelve epochs/five seeds; the difference does not isolate an architecture or optimizer gain. [Same-endpoint comparison audit](reports/hyperparameter_search/stage2_comparison_audit.json)

**P4 — matched ablations.** Validation selected matched AdamW. The ranking-0.3 Mixer has the highest observed one-day test Rank IC, while the Transformer has the lowest RMSE. **All seven paired ablation intervals include zero**, so none establishes an independent improvement from Muon, looping, routing, ranking or joint horizons under this budget.

![Part 4 scorecard with validation variation and zero-return comparison](docs/assets/results/part4-scorecard.svg)

The 5- and 10-day heads, paired uncertainty and training-resource records are in the [detailed results report](docs/results-overview.md). [Part 4 protocol and recipes](docs/part4-neural-research.md) · [Independent training audit](reports/part4/training_receipt_audit.json)

Earlier CSI300 and SPX/SPY experiments remain in [research history](docs/research-history.md). The [acceptance guide](docs/remaining-acceptance.md) tracks the separate frozen study, prospective pilot and corporate-action accounting requirements.

The broader [Stage 3 architecture search proposal](docs/architecture-search-stage3.md) records further comparisons and budgets. The unified table includes only completed experiments with verified saved evidence.

### Historical portfolio backtests and native Qlib charts

The latest selected forecast has **-10.646% net return** over 41 portfolio days and **+3.482 percentage points** relative to CSI300. **It lost money over this historical interval.** The highest observed net return in H3 belongs to **Regime Linear MoE (H2 recipe)** at **-5.575%**. Selection remains the locked validation choice; portfolio returns do not rerank candidates.

| Experiment | Forecast | Portfolio dates | Gross return | Net return | CSI300 return | Net − CSI300 | Net max drawdown | Mean daily turnover |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [H3](reports/backtests/research2026_20261201/result.json) | **[Multiscale Residual Mixer (H1 recipe; selected)](reports/backtests/research2026_20261201/reference_initial_mixer/qlib/report.html)†** | 2026-09-22–2026-11-25 | -9.906% | -10.646% | -14.128% | +3.482 pp | -10.646% | 21.268% |
| [H3](reports/backtests/research2026_20261201/result.json) | [Transformer (control)](reports/backtests/research2026_20261201/incumbent/qlib/report.html) | 2026-09-22–2026-11-25 | -21.352% | -21.997% | -14.128% | -7.869 pp | -21.997% | 21.195% |
| [H3](reports/backtests/research2026_20261201/result.json) | [Regime Linear MoE (H2 recipe)](reports/backtests/research2026_20261201/reference_stage2_moe/qlib/report.html) | 2026-09-22–2026-11-25 | -4.798% | -5.575% | -14.128% | +8.553 pp | -6.118% | 21.161% |
| [H2](reports/backtests/stage2_20261201/result.json) | **[Regime Linear MoE (selected)](reports/backtests/stage2_20261201/trial-0029/qlib/report.html)†** | 2026-09-22–2026-11-25 | -4.798% | -5.575% | -14.128% | +8.553 pp | -6.118% | 21.161% |
| [H2](reports/backtests/stage2_20261201/result.json) | [Transformer (control)](reports/backtests/stage2_20261201/incumbent/qlib/report.html) | 2026-09-22–2026-11-25 | -21.352% | -21.997% | -14.128% | -7.869 pp | -21.997% | 21.195% |

† Validation-selected. The table compounds daily returns and includes initial capital in drawdown. Turnover counts both buys and sells and includes the initial purchases. Shared execution: Qlib Top50/Drop5, risk setting 0.95 (realized exposure varies), RMB100 million starting account, next-close execution, 5/15 basis-point entry/exit fees, RMB5 minimum fee, 100-share lots, the 9.5% price-limit proxy and blocked suspensions. Final holdings are marked to market. Native account reconciliation passed for each reported portfolio.

**Qlib's native portfolio figures accumulate daily returns additively.** Their risk analysis uses 238 sessions per year in this installation. The table above uses compounded returns, so the chart's endpoint follows a different return convention. Score-quintile returns are forecast-label diagnostics before costs. See the [backtest guide](docs/hpo-qlib-backtest.md) for definitions and reproduction.

**H3**: [Selected-model interactive Qlib report](reports/backtests/research2026_20261201/reference_initial_mixer/qlib/report.html) · [All portfolios and figures](reports/backtests/research2026_20261201/README.md) · [Execution protocol](reports/backtests/research2026_20261201/protocol.json) · [Manifest](reports/backtests/research2026_20261201/manifest.json)

**H2**: [Selected-model interactive Qlib report](reports/backtests/stage2_20261201/trial-0029/qlib/report.html) · [All portfolios and figures](reports/backtests/stage2_20261201/README.md) · [Execution protocol](reports/backtests/stage2_20261201/protocol.json) · [Manifest](reports/backtests/stage2_20261201/manifest.json) · [Native order and fee reconciliation](reports/backtests/stage2_transactions_20261201/result.json)

![Native Qlib portfolio diagnostics for the H3 validation-selected model](reports/backtests/research2026_20261201/reference_initial_mixer/qlib/portfolio.png)

![Native Qlib portfolio diagnostics for the H3 historical return leader; the validation selection is unchanged](reports/backtests/research2026_20261201/reference_stage2_moe/qlib/portfolio.png)

These short, previously inspected simulations do not establish prospective profitability. The execution model has no liquidity or market-impact component; adjusted prices and historical membership are not certified point-in-time snapshots. Source-gap holdings audits and the complete native chart provenance are retained with each portfolio.

<!-- End generated results. -->

## Documentation

| Task | Guide |
| --- | --- |
| Install and understand the first run | [Getting started](docs/getting-started.md) |
| Configure data, features, models, and portfolio costs | [Workflow guide](docs/workflow-guide.md) |
| Reproduce CSI300 and interpret Qlib charts | [Benchmark guide](docs/chenditc-benchmark.md) |
| Backtest a selected HPO forecast and view native Qlib diagnostics | [HPO backtest guide](docs/hpo-qlib-backtest.md) |
| Run and assess hyperparameter optimization | [Search guide and results](docs/hyperparameter-search.md) |
| Compare verified results, uncertainty, horizons and resource costs | [Complete results report](docs/results-overview.md) |
| Plan the next architecture comparisons and validation budget | [Stage 3 search proposal](docs/architecture-search-stage3.md) |
| Compare hybrid/looped Mixers, ranking, optimizers and return horizons | [Part 4 experiments](docs/part4-neural-research.md) |
| Understand the architecture adaptations | [DeepSeek](docs/architectures/deepseek.md) · [GLM/Qwen](docs/architectures/glm_qwen.md) · [TimesFM](docs/architectures/timesfm.md) · [Financial models](docs/architectures/financial.md) |
| Find original papers and distinguish local adaptations | [Model provenance and primary references](docs/model-provenance.md) |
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
