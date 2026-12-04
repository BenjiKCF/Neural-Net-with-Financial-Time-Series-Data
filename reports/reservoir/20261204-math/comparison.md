# MIRA on the M²FMoE reservoir benchmark

The frozen recipe **did not meet** the registered published-table criterion. Each horizon requires lower RMSE at three or more sites and a cross-site geometric mean RMSE ratio below one.

- **8 hours** · Lower RMSE on 4/5 reservoirs, geometric mean MIRA/paper ratio 0.9919. The corresponding MIRA/persistence ratio was 0.6953.
- **72 hours** · Lower RMSE on 4/5 reservoirs, geometric mean MIRA/paper ratio 1.0070. The corresponding MIRA/persistence ratio was 0.9169.

The five-seed arithmetic mean and sample standard deviation describe changes across fits on the same test origins. Each site contributed 1,086 forecast origins. Positive RMSE improvement means a smaller error than the paper's printed mean.

| Reservoir | Hours | MIRA RMSE, mean ± SD | Paper RMSE | Improvement | Persistence RMSE | MIRA MAPE | Paper MAPE | MAPE comparison |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Almaden | 8 | 7.585 ± 0.083 | 7.990 | +5.07% | 11.783 | 0.00201 | 0.002 | unresolved |
| Almaden | 72 | 52.339 ± 0.219 | 54.120 | +3.29% | 59.549 | 0.01289 | 0.015 | lower |
| Coyote | 8 | 45.623 ± 0.645 | 48.797 | +6.50% | 86.829 | 0.00118 | 0.002 | lower |
| Coyote | 72 | 442.652 ± 2.046 | 449.944 | +1.62% | 559.748 | 0.01061 | 0.012 | lower |
| Lexington | 8 | 323.308 ± 0.929 | 251.957 | -28.32% | 294.276 | 0.00327 | 0.004 | lower |
| Lexington | 72 | 939.999 ± 3.505 | 772.836 | -21.63% | 821.275 | 0.01567 | 0.014 | higher |
| Stevens Creek | 8 | 9.228 ± 0.057 | 10.559 | +12.60% | 15.966 | 0.00153 | 0.002 | unresolved |
| Stevens Creek | 72 | 72.496 ± 0.380 | 76.939 | +5.78% | 86.916 | 0.01296 | 0.014 | lower |
| Vasona | 8 | 4.947 ± 0.022 | 5.129 | +3.54% | 6.541 | 0.00359 | 0.004 | unresolved |
| Vasona | 72 | 18.588 ± 0.056 | 19.571 | +5.02% | 19.032 | 0.01841 | 0.021 | lower |

MAPE is a fraction with denominator observed storage plus one. An unresolved comparison falls within half a unit of the paper’s last printed decimal. Original model seeds and training-window draws were unpublished. This experiment uses the reconstructed training rosters and a different fitting budget. [Huang et al., Table 1](https://arxiv.org/html/2601.08631v1)

## Matched official-code results

Both arms used matching test origins and targets. The fitting budgets differ.

| Reservoir | Seed | Hours | MIRA RMSE | Official RMSE | Improvement | 30-day block 95% interval |
|---|---:|---:|---:|---:|---:|---|
| Almaden | 1010 | 8 | 7.481 | 8.899 | +15.93% | +10.70% to +27.33% |
| Almaden | 1010 | 72 | 52.105 | 56.210 | +7.30% | +1.71% to +25.35% |

## Paired uncertainty on Almaden

The 95% circular-block bootstrap intervals condition on this test year and both seed-1010 fits. The primary resampling uses 30-day blocks, with 7-day blocks as a sensitivity check.

- **8 hours** · RMSE improvement +15.93% (30-day 95% interval +10.70% to +27.33%, 7-day interval +9.28% to +22.62%).
- **72 hours** · RMSE improvement +7.30% (30-day 95% interval +1.71% to +25.35%, 7-day interval +2.60% to +16.72%).
