# MIRA affine-innovation on the Almaden test year

The 60-epoch seed-1010 MIRA fit completed 52,560 Adam updates on 42,007 training windows per epoch. Validation selected epoch 44 from the eligible checkpoints beginning at epoch 21. RMSE and MAPE were recomputed on all 1,086 test origins from July 2018 through June 2019. MAPE is shown as a percentage here. This independent CPU fit used one thread. The paired GitHub Actions jobs both use two CPU threads.

| Source | Test RMSE, 8h | Test RMSE, 72h | Test MAPE, 8h | Test MAPE, 72h |
| --- | ---: | ---: | ---: | ---: |
| MIRA affine-innovation, seed 1010 (this run) | 11.684085 | 61.630997 | 0.41610% | 1.83671% |
| M²FMoE, five-run mean reported by Huang et al. | 7.990 | 54.120 | 0.2% | 1.5% |

The values reported by the paper are external reference numbers, rounded as published. The paired rerun supplies a separate measure of the gap under the same training and seed choices for both models. The paper leaves the original five model seeds and the GMM initialization unspecified. The numerical results above apply to the Almaden reservoir.

[Selected-checkpoint scores](result.json) · [Training and data settings](protocol.json) · [Verification and artifact checksums](verification.json) · [Published Table 1](https://arxiv.org/html/2601.08631v1) · [Paired hosted run](https://github.com/BenjiKCF/MIRA/actions/runs/47312779618).
