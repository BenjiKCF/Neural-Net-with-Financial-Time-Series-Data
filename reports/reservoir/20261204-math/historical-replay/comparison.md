# Descriptive replay on the original reservoir benchmark

Stage I results for July 2018 through June 2019 were already known when the second-stage model was proposed. The frozen second-stage recipe was then fitted at each reservoir for five model seeds. Each fit forecasts the same 1,086 origins.

- **8 hours** · RMSE below the printed mean at 3/5 sites. Geometric mean candidate/paper RMSE ratio 0.9989.
- **72 hours** · RMSE below the printed mean at 3/5 sites. Geometric mean candidate/paper RMSE ratio 0.9942.

| Reservoir | Hours | Stage II RMSE, mean ± SD | Paper RMSE | Improvement | Stage II MAPE | Paper MAPE | MAPE comparison |
|---|---:|---:|---:|---:|---:|---:|---|
| Almaden | 8 | 8.716 ± 0.112 | 7.990 | -9.09% | 0.00224 | 0.002 | unresolved |
| Almaden | 72 | 53.781 ± 0.434 | 54.120 | +0.63% | 0.01289 | 0.015 | lower |
| Coyote | 8 | 47.319 ± 0.498 | 48.797 | +3.03% | 0.00120 | 0.002 | lower |
| Coyote | 72 | 452.531 ± 1.301 | 449.944 | -0.58% | 0.01048 | 0.012 | lower |
| Lexington | 8 | 259.772 ± 1.671 | 251.957 | -3.10% | 0.00264 | 0.004 | lower |
| Lexington | 72 | 838.581 ± 3.931 | 772.836 | -8.51% | 0.01414 | 0.014 | unresolved |
| Stevens Creek | 8 | 9.891 ± 0.060 | 10.559 | +6.33% | 0.00151 | 0.002 | unresolved |
| Stevens Creek | 72 | 73.831 ± 0.200 | 76.939 | +4.04% | 0.01138 | 0.014 | lower |
| Vasona | 8 | 4.993 ± 0.052 | 5.129 | +2.65% | 0.00359 | 0.004 | unresolved |
| Vasona | 72 | 18.266 ± 0.141 | 19.571 | +6.67% | 0.01794 | 0.021 | lower |

MAPE is presented as a fraction. Unresolved values fall inside the paper's three-decimal rounding interval. [Huang et al., Table 1](https://arxiv.org/html/2601.08631v1)
