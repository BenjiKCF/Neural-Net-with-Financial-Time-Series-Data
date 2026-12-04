# Almaden reservoir comparison

This comparison trains the original M²FMoE architecture and the MIRA affine-innovation forecaster with the same 42,007 training windows, seeds 0, 1 and 2, batch size 48, fixed order, and five epochs. Both models select the checkpoint with the lowest original-unit validation squared error across all 72 outputs. The 60 validation origins are identical. The 2018–2019 test observations are absent from the training and scoring artifact.

## Mean of the three selected checkpoints

| Model | 8h RMSE ↓ | 72h RMSE ↓ | 8h MAPE ↓ | 72h MAPE ↓ |
|---|---:|---:|---:|---:|
| Official M²FMoE | 8.818871 | 34.091947 | 0.43845% | 2.71020% |
| MIRA affine-innovation | 9.652288 | 36.996754 | 0.90246% | 4.76502% |

## Results by seed

| Model, seed and selected epoch | 8h RMSE ↓ | 72h RMSE ↓ | 8h MAPE ↓ | 72h MAPE ↓ |
|---|---:|---:|---:|---:|
| MIRA affine-innovation, seed 0, epoch 5 | 9.647590 | 36.835990 | 0.92461% | 4.71436% |
| Official M²FMoE, seed 0, epoch 5 | 8.895292 | 34.336165 | 0.37697% | 2.74666% |
| MIRA affine-innovation, seed 1, epoch 5 | 9.606317 | 37.096231 | 0.80583% | 4.75266% |
| Official M²FMoE, seed 1, epoch 5 | 8.977932 | 34.265396 | 0.41969% | 2.75851% |
| MIRA affine-innovation, seed 2, epoch 5 | 9.702958 | 37.058041 | 0.97693% | 4.82805% |
| Official M²FMoE, seed 2, epoch 4 | 8.583388 | 33.674282 | 0.51869% | 2.62544% |

The screen allowed checkpoint selection from epoch 1. The released trainer starts selection at epoch 21, and the publication reports five-run averages on the test year. These three-seed validation means describe performance at the shorter training budget.

## Reproduction and evidence

The existing PR #36 training code ran at commit ca28389a858c164e53d8a6ac769eaf9dbbaf4ac0. The sole change to its screen configuration was the checksum of the regenerated preparation file for this runtime. The train, validation and test origin hashes match the registered ones. We selected only the two model arms above. Validation scores were recomputed for every epoch, the checkpoint selection was verified, and the selected weights from all six fits were reloaded and their predictions replayed. The official core, CWT helper and data archive were verified by hash. The initial train-only CWT parity check compared cached features and forward outputs against the upstream code.

[Per-seed metrics, source and array hashes](validation-results.json) · [Screen config](protocol.json) · [Numerical model weights and forecasts](./) · [Full training-loop parity check](trainer-parity.json) · [Dataset and protocol](../../../docs/m2fmoe-protocol.md) · [Held-out pilot run](https://github.com/BenjiKCF/MIRA/actions/runs/47312779618).
