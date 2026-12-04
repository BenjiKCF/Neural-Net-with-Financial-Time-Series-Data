# MIRA — Multiscale Investment Research Architecture

![MIRA — Multiscale Investment Research Architecture: Qlib workflows, compact models, reproducible results](docs/assets/hero.svg)

[![CI](https://github.com/BenjiKCF/MIRA/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/BenjiKCF/MIRA/actions/workflows/ci.yml)
[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](docs/getting-started.md)
[![Qlib 0.9.7](https://img.shields.io/badge/Qlib-0.9.7-14b8a6)](https://github.com/microsoft/qlib)

**MIRA is a Python research framework for training financial forecasters, comparing models, and evaluating stock portfolios.** It combines PyTorch models with Qlib data, chronological evaluation, portfolio simulation, and native diagnostic charts.

Start with an offline CPU demo, then use a verified daily market-data snapshot or import your own OHLCV data. Each research workflow saves its configuration, predictions, metrics, and provenance so results can be inspected and reproduced.

[Getting started](docs/getting-started.md) · [Quick start](#quick-start) · [Model catalog](#model-catalog) · [Hyperparameter search](#hyperparameter-search) · [Verified results](#current-verified-results) · [Documentation](#documentation)

## Install

Python 3.10–3.12 (3.12 recommended); CPU or NVIDIA CUDA. See [platform-specific setup](docs/getting-started.md).

```bash
git clone https://github.com/BenjiKCF/MIRA.git
cd MIRA
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[neural,search,visualization]"
```

For the reusable Linux CPU Docker environment, see [runtime setup](docs/alpha158-reusable-research.md).

## Quick start

```bash
fts models
fts demo --model transformer --epochs 1 --device cpu --output runs/demo
```

Reuse the existing provider; download only if it is missing:

```bash
fts download-chenditc --provider .data/cn --release 2026-11-26
fts benchmark-cn --provider .data/cn --output runs/csi300
fts qlib-report --run-dir runs/csi300/lightgbm --output runs/csi300/plots
```

The registered benchmark retains the original GLM model for reproducibility. New runs can use Inkling explicitly. Synthetic demo results are software checks, not market evidence. See the [workflow guide](docs/workflow-guide.md) for custom OHLCV, platform setup and CLI options.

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

The active loop architecture is [Inkling 2 Mini](docs/architectures/inkling.md), with four stored layers and eight layer applications in its compact preset. The historical GLM adaptation remains supported for replay. The Inkling market HPO preset is available but has no completed market result.

```bash
fts hpo --provider .data/cn --config configs/hpo_inkling2_cpu.json --output runs/inkling2-hpo
```

The optional [official TimesFM adapter](docs/architectures/timesfm.md#timesfm3_pretrained) uses separately licensed weights and distinct inputs; install `.[timesfm]` for it.

## Data and evaluation

The frozen provider is chenditc 2026-11-26. MIRA's neural recipes use 157 OHLCV factors and historical CSI300 membership; the direct official baseline uses Qlib's full Alpha158 handler. Native VWAP/index coverage was confirmed, but the separate Alpha158 + 63 index descriptor contract is not yet qualified in the main branch. The default target is `close[t+2] / close[t+1] - 1`; the separate five-day panel uses `close[t+6] / close[t+1] - 1`. All models use chronological splits, train-only preprocessing and validation-only selection; test dates and purges depend on each study. [Benchmark protocol](docs/chenditc-benchmark.md).

### Official Qlib baseline and learned stock selection

Run the pinned upstream **LightGBM + Alpha158 + TopkDropout** workflow directly:

```bash
python scripts/run_official_qlib_baseline.py \
  --provider .data/cn --output runs/official_qlib/canonical
```

The [official baseline guide](docs/official-qlib-baseline.md) records the upstream recipe, source checks, original dates and native charts. A separate [temporal study](docs/temporal-generalization.md) carries the fixed 10,137-parameter Mixer and 2,210-parameter MoE through four historical windows with five seeds each.

The new [RL stock-selection policy](docs/rl-portfolio-selection.md) learns a stock basket and cash exposure from out-of-sample forecasts. Its 2019/2021 training, 2023 policy selection and 2025 evaluation are separate; native Qlib replays compare the learned policies, their untrained prior and official TopkDropout using identical forecasts and execution settings. [Complete comparison and reproducible evidence](reports/temporal_rl/20261204/RESULTS.md).

## Hyperparameter search

```bash
fts hpo --provider .data/cn --config configs/hpo_cpu.json --output runs/hpo-cpu
```

The [search guide](docs/hyperparameter-search.md) covers optimizers, dimensions, conditional parameters and reproducibility. Use a fresh output directory for each study.

### Search the 2026 spectral and patch hybrids

The [2026 hybrid preset](configs/hpo_research2026.json) searches local adaptations of [M²FMoE](https://arxiv.org/abs/2601.08631), [SEMixer](https://arxiv.org/abs/2602.16220v3) and optional [EliMoE](https://arxiv.org/abs/2605.10330v4)-inspired expert supervision. All results, including pruned spectral trials, are in [the H3 trial report](docs/2026-hybrid-results.md).

```bash
fts hpo --provider .data/cn --config configs/hpo_research2026.json --output runs/hpo-research2026
```

Other studies: [Part 4 ablations](docs/part4-neural-research.md), [five-day StockMamba-inspired panel](docs/stockmamba-panel-benchmark.md), [independent MIRA-R optimization](docs/mira-r-validation-search.md). These are local adaptations, not official paper reproductions.

## Current verified results

<!-- Generated by scripts/render_results_overview.py. -->

All results use the frozen 26 November 2026 chenditc snapshot and historical CSI300 membership. MIRA retains 157 factors; the direct official Qlib controls use 158. One-day and five-day targets differ; rows are not a global ranking.

**Latest temporal and RL comparison:** Completed and verified **40 forecaster fits, five official LightGBM controls and ten portfolio-policy fits**. Across the four 60-session test windows in 2019/2021/2023/2025, mean test Rank IC was **0.025088 for Mixer**, **0.019647 for compact MoE**, and **0.017141 for matched official LightGBM**. MIRA averages five seed forecasts before scoring; each official control is one fit. These are retrospective tests of the frozen B1 recipes, with 157 MIRA factors versus official Alpha158's 158; they do not replace the registered B1 selection.

**Same-period portfolios (2025-01-03–2025-04-08; 61 trading days):** Mixer with TopkDropout returned -0.111% after costs; its RL procedure averaged -4.320%. MoE with TopkDropout returned -3.116%; its RL procedure averaged -5.305%. Official LightGBM/TopkDropout returned -1.386%, versus CSI300 -4.440%. RL averages all five policy runs on the same market path. Validation retained the untrained epoch-zero allocator for 0/5 Mixer seeds and 1/5 MoE seeds; those cases are not learned improvements. No automatic strategy replacement follows.

**Direct canonical Qlib baseline, separate dates:** The original 2017-01-03–2020-07-31 LightGBM/Alpha158/TopkDropout run achieved Rank IC 0.050287, +117.839% compounded net return and +41.841% for CSI300 over 871 days. It uses the pinned official recipe on our frozen provider and belongs to a different training/test period from the comparison above. [Full per-window and portfolio tables](reports/temporal_rl/20261204/RESULTS.md) · [Comparison chart](reports/temporal_rl/20261204/comparison.png) · [Native Qlib charts](reports/temporal_rl/20261204/official/canonical_figures/report.html) · [Protocol and provenance](docs/official-qlib-baseline.md).

<a id="unified-one-day-results"></a>

| Study / horizon | Model / origin | Params | Screen Rank IC | Validation Rank IC | Test IC | Test Rank IC | Test RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H2/H3 · 1d | MIRA Regime Linear MoE (ours; H2 selected) | 10,850 | — | 0.085759 | 0.045572 | 0.056088 | 0.027062 |
| H3 · 1d | MIRA Mixer (ours; H3 selected) | 10,137 | — | 0.096642 | 0.019233 | 0.033131 | 0.027153 |
| H1 · 1d | MIRA Mixer (ours; H1 selected) | 10,137 | — | 0.095866 | 0.030474 | 0.045013 | 0.027116 |
| H2/H3 · 1d | Transformer control | 30,561 | — | 0.058010 | -0.031760 | -0.022207 | 0.027390 |
| H3 · 1d | Progressive Patch Mixer #15 ([SEMixer-inspired](https://arxiv.org/abs/2602.16220)) | 7,961 | 0.110486 | 0.084741 | — | — | — |
| H3 · 1d | Progressive Patch Mixer #16 ([SEMixer-inspired](https://arxiv.org/abs/2602.16220)) | 11,903 | 0.111391 | 0.079361 | — | — | — |
| H3 · 1d | Spectral Regime MoE #1 ([M²FMoE-inspired](https://arxiv.org/abs/2601.08631)) | 5,308 | 0.041552 | — | — | — | — |
| H3 · 1d | Spectral Patch MoE #3 ([M²FMoE + SEMixer-inspired](docs/model-provenance.md#2026-research-hybrids)) | 10,606 | 0.095041 | — | — | — | — |
| B1 grid · 1d | MIRA Mixer (ours) | 10,137 | — | 0.101946 | — | — | — |
| B1 grid · 1d | MIRA Regime Linear MoE (ours) | 2,210 | — | 0.100095 | — | — | — |
| B1 grid · 1d | Progressive Patch Mixer ([SEMixer-inspired](https://arxiv.org/abs/2602.16220)) | 24,473 | — | 0.088204 | — | — | — |
| B1 grid · 1d | Spectral Patch MoE (M²FMoE + SEMixer-inspired) | 34,366 | — | 0.072984 | — | — | — |
| B1 grid · 1d | Spectral Regime MoE ([M²FMoE-inspired](https://arxiv.org/abs/2601.08631)) | 12,508 | — | 0.068213 | — | — | — |
| B1 protected · 1d | MIRA Mixer (protected H1 recipe) | 10,137 | — | 0.096642 | — | — | — |
| B1 protected · 1d | MIRA Regime Linear MoE (protected H2 recipe) | 10,850 | — | 0.085759 | — | — | — |
| B1 protected · 1d | Spectral Patch MoE (protected H3 #3 recipe) | 10,606 | — | 0.073814 | — | — | — |
| H2 control · 1d | LightGBM | — | — | -0.000340 | -0.035779 | -0.044406 | 0.027297 |
| H2 control · 1d | Ridge | — | — | 0.052894 | -0.014212 | -0.005785 | 0.027538 |
| H2 control · 1d | Zero return | 0 | — | — | — | — | 0.027160 |
| Panel · 5d | MIRA-R (ours; selected) | 61,928 | — | 0.093451 | -0.038107 | -0.019212 | 0.060733 |
| Panel · 5d | MIRA Multiscale Residual Mixer (ours) | 10,137 | — | 0.091986 | -0.016857 | 0.005627 | 0.059295 |
| Panel · 5d | MIRA Regime Linear MoE (ours) | 10,850 | — | 0.091446 | -0.016957 | 0.005488 | 0.059269 |
| Panel · 5d | Static market gate (local control) | 38,526 | — | 0.086074 | -0.134625 | -0.077748 | 0.062330 |
| Panel · 5d | Multiscale linear (local control) | 629 | — | 0.077793 | -0.029278 | -0.004417 | 0.059554 |
| Panel · 5d | [StockMamba-inspired](https://doi.org/10.3390/math14111859) · rank | 61,038 | — | 0.060161 | -0.020989 | -0.015774 | 0.058827 |
| Panel · 5d | [StockMamba-inspired](https://doi.org/10.3390/math14111859) · MSE | 61,038 | — | 0.038923 | -0.125929 | -0.088704 | 0.059065 |
| Panel · 5d | Zero return | 0 | — | — | — | — | 0.058355 |
| R-search · 5d | MIRA-R (ours; validation-selected) | 61,928 | — | 0.108933 | — | — | — |

**Screen** = single-seed, latest-fold completed H3 trial. **Validation** = mean across registered confirmation fits unless marked H2 control (one final fold). **—** means not evaluated, undefined or not applicable, never zero. H2 and H3 reproduced the same MoE/Transformer metrics on the same dates; these are shown once. H3's new hybrid finalists did not win validation, so their test scores were never evaluated.

**Our models vs 2026 paper-inspired models (1d):** In H3's two-fold, five-seed confirmation, MIRA Mixer scored 0.096642 validation Rank IC versus 0.084741 and 0.079361 for the SEMixer-inspired patch finalists; the MIRA MoE reference scored 0.085759. Mixer's lead over the best confirmed patch variant was +0.011902. These are descriptive averages for local adaptations. The spectral families were unconfirmed within H3; B1 reports their subsequent confirmation. This experiment does not establish superiority to the original papers' models.

H3 ran 24 trials (11 complete, 13 pruned): Spectral Regime MoE 1/3 completed, Progressive Patch Mixer 4/9, Spectral Patch MoE 5/11, Transformer 1/1. Only patch trials 15 and 16 advanced to two-fold, five-seed confirmation. [All 24 trials, paper sources and exact recipes](docs/2026-hybrid-results.md).

**B1 balanced family comparison (1d; validation only):** The common-grid winner was MIRA Mixer (ours) at 0.101946 Rank IC, +0.001850 above MIRA Regime Linear MoE (ours). Their mean ordering reversed between folds. The best protected recipe was MIRA Mixer (protected H1 recipe) at 0.096642; the difference (common-grid minus protected) was +0.005303. All 120 fits were verified. Equal new search budgets apply to the five common-grid families; protected recipes retain their earlier search history. These reused validation folds are not fresh market evidence. No B1 test or portfolio result was evaluated. [Design and scope](docs/balanced-family-validation.md) · [All recipes and retained evidence](reports/balanced_family/20261203/RESULTS.md).

**Our models vs StockMamba-inspired models (5d):** Across the 42 recovered and audited fits, MIRA-R won validation (0.093451 versus 0.060161 for StockMamba-inspired rank), but its historical test Rank IC was lower (-0.019212 versus -0.015774). MIRA Mixer and MoE had test Rank IC of 0.005627 and 0.005488; none of the seven learned arms beat zero-return RMSE. This was a recovered run. The separate 74-fit R-search retained the original MIRA-R recipe on validation only. [Matched panel and external paper scope](docs/stockmamba-panel-benchmark.md) · [Panel audit](docs/panel-five-day-recovered.md) · [R-search and all 12 challengers](docs/mira-r-validation-search.md).

**Native Qlib backtest (one-day, 41 portfolio days):** H3 selected Mixer net return -10.646%; H2 MoE recipe -5.575%; CSI300 -14.128%. Both models lost money. [Mixer report](reports/backtests/research2026_20261201/reference_initial_mixer/qlib/report.html) · [MoE report](reports/backtests/research2026_20261201/reference_stage2_moe/qlib/report.html) · [Costs and execution](docs/hpo-qlib-backtest.md).

**More evidence:** [All verified metrics and uncertainty](docs/results-overview.md) · [Balanced family protocol](docs/balanced-family-validation.md) · [90-fit Part 4 ablations and 1/5/10-day heads](docs/part4-full-results.md) · [Matched controls and paired intervals](docs/matched-controls-verified.md) · [Historical benchmarks](docs/research-history.md) · [Recovery and longer-history evidence gap](docs/research-recovery-status.md). The 240-session HPO is log-only and excluded from verified scores; Inkling market results are not established. Reused historical tests do not establish prospective performance or profitability.

<!-- End generated results. -->

## Documentation

Start with [getting started](docs/getting-started.md), [model provenance and papers](docs/model-provenance.md), [all verified results](docs/results-overview.md), and [research roadmap](docs/remaining-acceptance.md). For deployment and monitoring, see [operations](docs/production-operation.md). Earlier results and evidence are retained in [research history](docs/research-history.md).

## Development

```bash
python -m pip install -e ".[dev,neural,search]"
ruff check src tests
python -m pytest -q
python scripts/render_results_overview.py
```

Built with [Microsoft Qlib](https://github.com/microsoft/qlib) and [PyTorch](https://pytorch.org/). The generated README scorecard is reproduced from retained study evidence; detailed tables and figures remain in the linked reports.
