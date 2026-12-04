# Innovation router: independent prior-art and mechanism review

Review date: 2026-12-04. This is a research assessment of the existing
[innovation router](innovation-router.md), not an amendment to the registered
F1 experiment. Its architecture, source files, data cache and protocol remain
frozen. No training or test scoring was performed for this review.

## Assessment

The precise coupling inspected here is: fit an affine predictor to the earlier
half of each trailing window; feed its later-half extrapolation errors to
zero-preserving nonlinear experts; route using relative innovation energy and
observation coverage; add the correction to a separate linear forecast.

I did not find this exact coupling in the primary sources below. That is a
limited literature-search finding, not proof of originality. The individual
ingredients, and several combinations of them, have substantial prior art.
Polynomial-cancelling prediction residuals belong to classical lifting and
wavelet theory. Forecasting with decomposition, experts, structural routing,
linear branches and multiscale representations is also established.

A defensible candidate contribution is therefore a **mask-aware restriction on
the nonlinear correction**, accompanied by an exact conditional property and
evidence that this restriction helps under specified forecasting conditions.
The affine-cancellation identity alone is too elementary and too closely
related to known filters to carry a strong theoretical novelty claim. Neither
an unlocated exact duplicate nor a favorable small experiment establishes SOTA
performance or publication readiness.

## Closest primary sources

The locations below refer to the linked versions. These are mechanism
comparisons, not claims that their published scores are directly comparable
with the financial F1 experiment.

| Source and inspected location | Relevant mechanism | Consequence for the proposed claim |
| --- | --- | --- |
| [Fernández, Periaswamy and Sweldens, LIFTPACK (1996)](https://cm-bell-labs.github.io/who/wim/papers/spie96.pdf), PDF pp. 5–6 | Polynomial prediction in lifting produces residuals that cancel reproduced polynomials; boundary handling preserves cancellation. | Polynomial-null residual construction and boundary-aware prediction are established. Our neural use does not make the filter identity new. |
| [Claypoole, Davis, Sweldens and Baraniuk, Nonlinear wavelet transform for image coding (1997)](https://cm-bell-labs.github.io/who/wim/papers/asil97.pdf), §2, §3 and §3.3 | Predict one sample subset from another, retain prediction errors, and adapt polynomial predictors to local smoothness or edges; causal neighborhoods are discussed. | Both prediction-error representations and adaptive local polynomial choices predate modern forecasting MoE. The application and exact expert coupling differ. |
| [N-BEATS-MOE (2025)](https://arxiv.org/html/2508.07490v1), §2.2 and §3 | N-BEATS residual/backcast blocks become forecast experts with an input-dependent gate; interpretable blocks use polynomial and seasonal bases. | A broad claim of combining trend/residual modeling with gated forecasting experts would overlap this work. |
| [Wavelet Mixture of Experts for Time Series Forecasting (2025), WaveTS-M](https://arxiv.org/html/2508.08825v1), §3.2 and Appendix A, Algorithm 1 | Low/high-pass decomposition, MoE on the low-frequency branch, a linear high-frequency branch, and additive forecasts. | Wavelet filtering plus experts plus a linear additive branch is already explicit. Our nonlinear branch receives affine prediction errors instead. |
| [Multi-Order Wavelet Derivative Transform for Deep Time Series Forecasting, v2 (2026)](https://arxiv.org/html/2505.11781v2), §3.1–3.2 | Multiscale derivative-based wavelet representations, parallel branches, linear refinement and reconstruction emphasize changes in the series. | Modeling derivative or change information across scales is not a new motivation. This is a different paper from WaveTS-M despite the shared WaveTS name. |
| [Anchored Mixture of Experts for Efficient Time Series Forecasting, AME-TS (2026)](https://arxiv.org/html/2605.25166v1), §3.2–3.3 and Appendix A.2 | Forecastability, seasonality, trend and sparsity profiles guide a series-level expert prior, including training-time structural alignment. | Routing informed by interpretable series structure has a close contemporary precedent. Its structural anchor is distinct from our additive linear forecast. |
| [Mixture-of-Linear-Experts for Long-term Time Series Forecasting, MoLE (2024)](https://proceedings.mlr.press/v238/ni24a/ni24a.pdf), abstract and method | Multiple linear-centric experts are combined using a timestamp-informed router. | Compact linear forecasting and conditional expert combinations are established controls. |
| [Pathformer (2024)](https://arxiv.org/html/2402.05956v5), multiscale modeling and adaptive pathway sections | Different temporal scales and resolutions are routed adaptively. | Adaptive scale selection itself is not a differentiator. |

The strongest direct novelty challenges are classical adaptive lifting,
WaveTS-M, N-BEATS-MOE and AME-TS. The differences from these methods should be
stated as specific operators and information restrictions, not merely different
component names. This review is not an exhaustive patent, citation-network or
all-language prior-art search.

## What can actually be proved

The following statements are independent algebraic analysis of the
[frozen implementation](../src/financial_ts/architectures/innovation.py).
They assume finite inputs, exact arithmetic, fixed parameters and a fixed
observation mask. They do not assert better prediction.

### Affine invariance of the correction

For a supported scale, let \(A\) contain rows \((1,t)\) at observed earlier
positions and \(B\) contain those rows at observed later positions. At least two
distinct earlier positions are needed for \(A\) to have full column rank.
For observed feature matrices \(X_A,X_B\), define

\[
E(X)=X_B-B(A^\top A)^{-1}A^\top X_A.
\]

Adding any per-feature affine perturbation gives

\[
E(X_A+A\Theta,\;X_B+B\Theta)=E(X_A,X_B).
\]

Consequently all innovation energies, fixed-mask coverage descriptors and
routing weights are unchanged. Any correction computed solely from these
quantities is invariant to this perturbation. The bias-free value path also
has \(f_s(0)=0\), so the correction is exactly zero on an affine input, even
when the gate contains biases. Unsupported scales remain excluded under the
same fixed mask.

For the complete predictor, write \(Z\) for an affine perturbation and
\(q\odot Z\) for its values at observed positions, with missing positions
zeroed. The actual consequence is

\[
\hat y(X+Z;q)-\hat y(X;q)
  =W_{\mathrm{anchor}}\operatorname{vec}(q\odot Z).
\]

The **correction** is invariant; the full forecast is not. The freely learned
anchor is not constrained to extrapolate an affine trend to the correct future
horizon. Changing the missingness pattern can change the fit, scale support and
gate, so the fixed-mask condition cannot be dropped.

In the financial experiment this statement concerns the model's processed
Alpha158/market-feature tensors. It is not a theorem about adding a trend to raw
prices: factor construction, robust normalization and clipping intervene.
Likewise, slicing at a declared input cutoff establishes an implementation
causality property, not historical data-arrival or point-in-time correctness.

### The four-session filter is a transformed second difference

With complete observations \(x_0,x_1,x_2,x_3\), the two innovations are

\[
e_2=x_2-2x_1+x_0,\qquad e_3=x_3-3x_1+2x_0.
\]

If \(d_0=x_2-2x_1+x_0\) and \(d_1=x_3-2x_2+x_1\), then
\((e_2,e_3)=(d_0,2d_0+d_1)\). Thus this scale contains precisely an invertible
linear mixing of ordinary second differences for complete inputs. A learned
head or energy gate can behave differently after that mixing, but claiming a
new form of affine annihilation would be misleading. A matched second-difference
control is especially important because financial F1 uses only scales 4 and 8.

### Noise amplification is a concrete routing confound

Suppose the signal is affine and observed noise is independent with variance
\(\sigma^2\), with the same fixed mask. Standard least-squares algebra gives

\[
\operatorname{Cov}(E\mid q)
=\sigma^2\left[I+B(A^\top A)^{-1}B^\top\right],
\]

and for \(n_B\) observed later positions,

\[
\mathbb E\!\left[\frac{\|E\|^2}{n_B}\mid q\right]
=\sigma^2\left[1+
  \frac{\operatorname{tr}\{B(A^\top A)^{-1}B^\top\}}{n_B}\right].
\]

For complete scale 4, the two innovation noise variances are
\((6,14)\sigma^2\), giving mean energy \(10\sigma^2\). For complete scale 8,
they are \((2.5,3.7,5.3,7.3)\sigma^2\), giving mean energy
\(4.7\sigma^2\). These values were independently checked by directly evaluating
the design matrices; this was an algebra check, not a forecasting experiment.

The scales therefore have different energy baselines even for identical affine
signals and noise levels. Large energy can reflect extrapolation uncertainty
rather than an informative regime change. Coverage counts do not fully express
this uncertainty: two earlier observations at positions \(0,1\) and two at
\(0,3\) have the same count but different extrapolation geometry.

A later registered experiment could compare raw energy with leverage-adjusted
energy and assess whether routing becomes less sensitive to gaps. Such
studentization is itself a familiar regression idea. At scale 4 there are only
two fitted earlier observations and no residual degrees of freedom, so a local
noise variance cannot be estimated from those two fitted residuals; an explicit
training-only pooled estimator or a different assumption would be required.

## Restrictions that may help or hurt

The design excludes nonlinear interactions between affine level/slope and
innovations. This is useful only when those excluded interactions are nuisance
variation. For a counterexample, let the desired output be
\(y=x_{\mathrm{last}}e_{\mathrm{last}}\). Adding a constant \(a\) changes the
correct target by \(a e_{\mathrm{last}}\), which depends on the current series.
The invariant correction cannot change, and the linear anchor changes only by
a fixed multiple of \(a\). The architecture therefore cannot generally express
this target exactly. A valid robustness study must include cases where level
or slope is predictive, as well as cases where it is a nuisance.

Other limits follow directly from the implementation:

- Raw bias-free ReLU experts support positive homogeneity when routing is
  unchanged, away from numerical denominator floors and with a fixed dropout
  realization. This is not unconditional numerical scale equivariance or
  negative-scale equivariance. The normalized-value ablation deliberately
  changes the amplitude behavior.
- Every available expert is evaluated. This is a dense gated mixture; sparse
  MoE computation savings cannot be inferred from its name.
- The fit does not preserve all earlier-half information. A later half that
  agrees with the fitted line has zero innovations even if earlier observations
  contain non-affine residuals orthogonal to the affine design.
- Gate weights are model diagnostics. They are not evidence of causal regime
  identification or reliable uncertainty without separate evaluation.

## Most diagnostic next experiment

Finish the registered F1 comparison before making a new selection. F1 provides
five seeds, a linear control, existing MIRA arms and several mechanism ablations,
but it does not by itself settle the closest-filter novelty question. A useful
follow-up should keep features, historical universe, forecast horizon, masks,
loss, optimizer, selection rule and seed set fixed, then compare:

| Controlled comparison | Question answered |
| --- | --- |
| Linear anchor alone; anchor plus an unrestricted residual MLP | Does additional capacity help, and is the restriction beneficial? |
| Mean detrending; full-window affine detrending; earlier-to-later affine prediction errors | Does the specific prediction-error construction matter? |
| Fixed second differences or a two-vanishing-moment filter with the same expert and gate budget | Does the candidate outperform the nearest classical representation? |
| Uniform/static routing; dynamic routing; energy-only and coverage-only descriptors | Does dynamic routing use information beyond a fixed scale preference? |
| Raw versus leverage-adjusted energies; controlled gap locations and noise levels | Is the apparent regime signal primarily extrapolation noise? |
| Raw versus amplitude-normalized value paths | Does retained innovation magnitude explain any gain? |

Match or report parameter counts and search budgets; removing components also
changes capacity. Measure runtime and memory on the same hardware and batches.
Synthetic tests should separate affine nuisance shifts, level-dependent target
interactions, abrupt changes, smooth curvature and missing-position geometry.
Predefine these conditions instead of choosing only favorable perturbations.

For financial evidence, report paired seed differences and date-block uncertainty
with blocks long enough to respect overlapping labels and temporal dependence.
Resampling individual stocks as independent observations is inappropriate.
Seed variability alone does not quantify uncertainty over market histories.
Keep paper-native metrics and splits distinct across domains; see
[the comparison protocols](paper-comparison-protocols.md) and the separate
[M²FMoE protocol](m2fmoe-protocol.md).

New architecture choices must use validation data and a still-uninspected test
period, where available. Once the F1 test is exposed, it should not become a
repeated architecture-selection set. Prospective shadow validation remains a
separate route to fresh evidence and requires real data-arrival records.

## Claim that the evidence could support

A restrained framing is: *We investigate a mask-aware, locally affine-invariant
nonlinear correction for multiscale forecasting, and test when restricting
corrections to extrapolation innovations improves prediction and robustness.*
The paper would need reproducible benefits over the direct filter and capacity
controls, clear failure regimes, and credible temporal evaluation. If those
controls match or outperform the candidate, the exact coupling would remain an
interesting implementation choice without a strong empirical novelty case.

This review supplies neither a superiority result nor a guarantee of AAAI-level
novelty. It identifies the narrow claim, its nearest challenges and the evidence
needed to assess it honestly.
