# Later-year reservoir confirmation

Forecasts cover July 2019 through June 22, 2020. Each reservoir contributes 1,066 origins, eight hours apart. Each forecast uses 360 observed hours.

**1 of 5 official seed-1010 controls verified.** The joint decision awaits the remaining paired results.

| Reservoir | Horizon | First-stage RMSE | Confirmation RMSE | Official M²FMoE RMSE | RMSE reduction | 95% interval for reduction | Confirmation / official MAPE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Almaden | 8 h | 2.542 | 2.921 | 3.288 | +11.16% | -1.81% to +41.41% | 0.00110 / 0.00190 |
| Almaden | 72 h | 15.854 | 15.559 | 17.315 | +10.15% | +3.87% to +52.27% | 0.00458 / 0.00847 |
| Coyote | 8 h | 98.601 | 104.553 | Pending | — | — | 0.00192 / — |
| Coyote | 72 h | 208.593 | 200.146 | Pending | — | — | 0.00974 / — |
| Lexington | 8 h | 19.214 | 19.292 | Pending | — | — | 0.00076 / — |
| Lexington | 72 h | 60.307 | 58.774 | Pending | — | — | 0.00249 / — |
| Stevens Creek | 8 h | 80.907 | 75.691 | Pending | — | — | 0.00336 / — |
| Stevens Creek | 72 h | 153.855 | 130.340 | Pending | — | — | 0.01089 / — |
| Vasona | 8 h | 2.387 | 2.447 | Pending | — | — | 0.00217 / — |
| Vasona | 72 h | 9.441 | 9.511 | Pending | — | — | 0.01166 / — |

Positive reductions favor the frozen confirmation model. MAPE uses fractions and a denominator of observed storage plus one. Site intervals use 10,000 paired 30-day circular block resamples. The score file includes persistence, the seven-day sensitivity, and checkpoint and forecast hashes. [Full results](summary.json)
