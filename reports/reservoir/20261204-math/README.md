# MIRA reservoir forecasts with Ramanujan-period features

A single model recipe lowered the five-seed mean RMSE relative to the published M²FMoE score on Almaden, Coyote, Stevens Creek and Vasona at both 8 and 72 hours. Lexington lost at both horizons. The geometric mean MIRA/paper RMSE ratio was 0.9919 at 8 hours and 1.0070 at 72 hours. Only the 8-hour result passed the registered aggregate rule. [Ten published-table comparisons, persistence controls and paired uncertainty](comparison.md)

On 1,086 identical Almaden origins, the seed-1010 recipe reduced RMSE by 15.93% at eight hours and 7.30% at 72 hours compared with the authors' released model fit in the previous study. The 30-day paired bootstrap gave 95% intervals of 10.70%–27.33% and 1.71%–25.35% respectively. Those intervals condition on the observed year and the two fitted models. [Paired audit](almaden-paired.json) · [Official model run](https://github.com/BenjiKCF/MIRA/actions/runs/47312779618)

## Forecast construction

For each horizon, the model predicts storage as the most recent level plus elapsed hours times the predicted mean rate of change. The tree branch groups daily Fourier bins by their exact integer period. For a 24-hour grid, bin k belongs to period 24/gcd(k,24). Features from the 6-, 8-, 12- and 24-hour subspaces capture the sign, phase and strength of repeating changes. A multivariate ridge estimates the global response and randomized trees learn the remaining dependence on recent storage and activity. A second ridge estimates how local rates at several timescales persist or reverse. [Flux code](../../../src/financial_ts/reservoir_flux.py) · [Inertial model](../../../src/financial_ts/inertial_reservoir.py) · [Vaidyanathan, Ramanujan subspaces](https://doi.org/10.1109/TSP.2014.2331617)

Selection searched 70 convex combinations across all five validation sets, weighting both horizons equally. It assigned 75% to the flux branch and 25% to the inertial ridge. The separate periodic ridge, neural damped-mode decoder and persistence each received zero weight. Removing the periodic features from the tree increased validation RMSE in all ten comparisons at its selected settings. This ablation measures the periodic features' validation contribution. [Architecture selection](lock.json) · [Component and ablation results](validation-ablations.json) · [Tree settings search](flux-validation-grid.json)

The author archive, released origins, scaling and upstream results are described in [the reproduction report](../../../docs/m2fmoe-head-to-head.md). The GMM initialization for training-roster reconstruction is 2025. The original paper reports five fitted-model scores averaged per metric and does not publish the five seeds or original training roster. The models here use seeds 1010–1014, identical held-out examples, and different fitting budgets from the authors' neural optimizer. [Paper](https://arxiv.org/html/2601.08631v1) · [Registered decisions](design.md)

## Reproduce and audit

Use Python 3.12, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, pandas 2.2.3 and CPU PyTorch 2.6.0 in the isolated reservoir environment. From the repository root, prepare the dataset with the registered archive and profile. For bitwise reproduction, set the BLAS and OpenMP thread counts as shown.

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/prepare_m2fmoe_protocol.py --archive MCANN-datasets.zip --output-dir prepared --gmm-seed 2025 --profile paper_reconstructed
python scripts/run_reservoir_math.py select --data-dir prepared --output selection
prefix=reports/reservoir/20261204-math
for s in 1010 1011 1012 1013 1014; do
  python scripts/run_reservoir_math.py evaluate --data-dir prepared --output replay --lock "$prefix/lock.json" --lock-sha256 8e963e4a52cb22d86f2c1667c1fa47fae238cc9f73de959737826819766481c7 --seed "$s"
done
python scripts/summarize_reservoir_math.py --lock "$prefix/lock.json" --receipts replay --forecasts replay --output replay/summary
```

The 25 [forecast files](forecasts) contain predictions, origin indices and timestamps. The seed receipts in this directory contain forecast SHA-256 digests, target hashes and metrics. To replay the Almaden paired uncertainty calculation with published forecasts, download official artifact 15832957016 from the linked Actions run and use the following command.

```bash
python scripts/audit_reservoir_modal.py --candidate "$prefix/forecasts/Almaden-1010.npz" --official-archive official-almaden.zip --prepared prepared/Almaden.npz --output almaden-audit.json
```

## Neural gate and later-year confirmation

A 32-unit neural network chooses among candidate forecast paths for each history. These paths include recent storage levels, damped slopes, changes of slope and a daily exact-period component. The network learns weights at 1, 8 and 72 hours and interpolates between them. A further 994 rolling validation origins per site, all before July 2018, determine the proportions of the neural gate, the first model and persistence. The damped complex-mode decoder received zero weight everywhere. [Gate implementation](../../../src/financial_ts/reservoir_gate.py) · [Frozen weights by site](confirmation-lock.json)

On a descriptive replay of the original paper year, the second model lowered geometric-mean RMSE by 0.11% at eight hours and 0.58% at 72 hours. It won three sites at each horizon. Stage-one outcomes for this year were public before the second architecture was selected. The new-year paired comparison uses the same five sites and the next 1,066 origins at each. [Original paper year, seeds and forecasts](historical-replay/comparison.md) · [Later-year paired results](confirmation/comparison.md) · [Confirmation design](confirmation-design.md)

To repeat the second model's original-year comparison, run the following in the same environment. Five seeds are scored individually in the new output directory. An independent checkout reproduced both seed-1010 Almaden forecast files byte for byte, including every origin and all 72 leads. [Independent replay receipt](independent-replay.json)

```bash
python scripts/replay_reservoir_confirmation.py --lock "$prefix/confirmation-lock.json" --lock-sha256 af1576b885fe0e61a44c51fffea7512522a6c0f7bf2c94055e9465e81c238328 --data-dir prepared --reference-receipt "$prefix/seed-1010.json" --output replay/confirmation
```
