# MIRA and official M²FMoE on the reservoir benchmark

The historical comparator is Huang et al.’s official M²FMoE at commit `f306df4f186594dfedd2f856b2d8a67ab8e678c8`. MIRA contributes the affine-innovation forecaster registered in [PR #36](https://github.com/BenjiKCF/MIRA/pull/36). It has 40,119 parameters and a 72-output head. This experiment measures reservoir forecasts in their original units.

## Data and scoring

The dataset archive SHA-256 is `6a4a722e2084d93823f5e4a4eafb5036adb68c54b7bb332d821fef871d564048`. The released calendar starts in July 1991. Each reservoir has 60 validation origins sampled from the pretest period, and 1,086 test origins on an eight-hour grid starting July 1, 2018. Each fit receives 360 historical observations and predicts the next 72. Scoring the first eight outputs and all 72 outputs gives both horizons. RMSE is in reservoir storage units. For MAPE, the divisor for each forecast error is the observed value plus one.

The paper leaves the five model seeds and the initialization of the Gaussian mixture used for training-window selection unspecified. Both models use the same reconstructed training roster with GMM seed 2025. The data adapter reproduces the released validation and test origins. The authors’ earlier validation scheme uses random dates and a scaler fitted to the whole pretest pool, including validation observations. [Detailed split audit](m2fmoe-protocol.md) · [Paper, Appendix B and C](https://arxiv.org/html/2601.08631v1) · [Original data source](https://github.com/davidanastasiu/mcann)

## Official model settings

All five configurations use three experts, resolution kernels 1, 12 and 24, and 16 wavelet scales with the cgau7 wavelet. The last two columns quote the authors’ five-run **test** RMSE for context. [Published Tables 1 and 5](https://arxiv.org/html/2601.08631v1)

| Reservoir | Hidden width | Diversity weight | Consistency weight | Paper 8h RMSE | Paper 72h RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Almaden | 64 | 0.05 | 0.05 | 7.990 | 54.120 |
| Coyote | 64 | 0.10 | 0.10 | 48.797 | 449.944 |
| Lexington | 64 | 0.10 | 0.50 | 251.957 | 772.836 |
| Stevens Creek | 256 | 0.05 | 0.05 | 10.559 | 76.939 |
| Vasona | 64 | 0.05 | 0.05 | 5.129 | 19.571 |

## Full-budget Almaden pilot

The paired run uses model seed 1010, Adam, batch size 48, initial learning rate 0.001, dropout zero, and 60 epochs. Each arm sees 42,007 training windows per epoch in the same order. The released trainer first allows a checkpoint to be selected by validation loss after epoch 21 (one-based). Each model’s selected checkpoint is evaluated on the same 1,086 test origins. The original paper allows up to 100 epochs with early stopping and reports five-seed means. A single pilot fit compares the two models under our recorded configuration.

The workflow saves both models’ selected checkpoints, predictions, scores and verification records. It can also run a specified reservoir and model seed. The CLI accepts any local prepared reservoir and the pinned upstream source. [Full-budget runner](../scripts/run_official_reservoir.py) · [Workflow](../.github/workflows/m2fmoe-reproduction.yml)

## Executed results

The local seed-1010 MIRA fit completed 60 epochs. Its selected epoch-44 checkpoint scored 11.684085 RMSE at eight hours and 61.630997 at 72 hours on 1,086 Almaden test origins. The original paper reported 7.990 and 54.120 respectively, averaged over its five runs. The paired hosted rerun applies the same seed and implementation choices to both models and produces its own comparison.

[Three-seed matched validation results](../reports/reservoir/20261204-almaden/README.md) · [60-epoch MIRA held-out results](../reports/reservoir/20261204-almaden/full-budget-mira-seed1010/README.md) · [Almaden paired test run](https://github.com/BenjiKCF/MIRA/actions/runs/47312779618)

The candidate arm also finished in the paired hosted runtime. It scored **11.611668** and **61.606613** test RMSE at eight and 72 hours respectively. Use these two-thread values for the paired Actions comparison. The one-thread local run above was a repeat with the same seed. [Hosted candidate verification](https://github.com/BenjiKCF/MIRA/actions/runs/47312779618/job/144972083762) · [Metrics extracted from the completed job](../reports/reservoir/20261204-almaden/hosted-mira-1010.json)


## Multiscale rate and Ramanujan-period models

The subsequent five-reservoir experiment reports five-seed results against Table 1 and paired comparisons with official checkpoints. It includes held-out predictions and block-bootstrap uncertainty. [Architecture, scores and replication commands](../reports/reservoir/20261204-math/README.md)
