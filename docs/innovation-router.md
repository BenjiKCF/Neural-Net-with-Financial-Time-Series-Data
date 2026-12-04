# MIRA innovation router: candidate mechanism and ablation plan

## Research hypothesis

The completed [B1 study](balanced-family-validation.md) favors the compact MIRA
Mixer and linear MoE over the three local spectral/patch hybrids. That result
motivates preserving a strong linear forecast while restricting additional
capacity to departures from locally predictable history.

The new **innovation router is a research candidate**, with no established
performance or publication-level novelty claim. Its proposed contribution is
the particular coupling of a local-affine innovation constraint, conditional
scale routing, and an amplitude-preserving correction path. Merely combining
multiscale features, experts, or orthogonality would overlap substantial prior art.

## Mechanism

For each even trailing scale \(s=2m\), use only observed positions in the earlier
half of the window to fit a separate affine trend for each input feature:

\[
(a_s,b_s)=\arg\min_{a,b}\sum_{j=0}^{m-1}q_j\|x_j-a-bj\|^2,
\qquad e_{s,j}=x_j-(a_s+b_sj),\quad j=m,\ldots,2m-1.
\]

Here \(q_j\) denotes an observed input position. Time gaps retain their original
positions. Affine fitting requires two observed earlier positions; unsupported
scales contribute zero. Observed later-half innovations alone enter shared
feature projection, scale-specific temporal pooling, and small bias-free ReLU
experts. A softmax gate sees relative innovation energy and coverage at each scale.
The default value path retains innovation magnitude rather than dividing it out.

\[
\hat y = A\,\mathrm{vec}(X_{\leq t})+c
        +\sigma(\gamma)\sum_s g_s(E,q)f_s(e_s).
\]

The linear anchor is available independently as an exact control on the same
masked input window. ``output_dim`` specifies the forecast width: one financial
score, or a declared flattened horizon/channel layout for a time-series adapter.
Finance can use scales 4, 8, 16 and 32. A hydrological experiment must explicitly
register its scales and use its own paper-matched lookback and output horizons.

### Structural property and limits

In exact arithmetic, when a supported history is affine in time, extrapolation
reconstructs its later half exactly. Every innovation is zero and every bias-free
value expert returns zero. The correction therefore vanishes for any gate.
More generally, adding an affine trend to a history leaves its innovations and
the correction unchanged. This applies to the **correction branch**, not the full
forecast, whose linear anchor is free to respond to levels and trends.
This is a deliberate restriction: the nonlinear correction cannot use an affine
level or slope as a conditioning signal. If those interactions matter, the
restriction can hurt prediction even though its algebraic property holds.

The tests check this property numerically, as well as explicit-cutoff causality,
missing-position handling, finite gradients and numerical-state replay. They do
not establish improved forecasting. Positive scaling is preserved by the raw
value path away from numerical floors, but the implementation makes no
unconditional numerical scale-equivariance claim. The normalized-value ablation
deliberately removes amplitude information.

### Proposition: affine nuisance invariance with arbitrary fixed gaps

The strongest structural statement is about the complete correction, including
its router, for any output width. Fix the observation mask and model parameters.
Let \(Z_-\) and \(Z_+\) contain the columns \((1,t)\) at the earlier and later
positions of a scale, and let \(Q_-\), \(Q_+\) be diagonal observation masks.
For a supported scale, define

\[
L=(Z_-^\top Q_-Z_-)^{-1}Z_-^\top Q_-,\qquad
E(X)=Q_+\bigl(X_+-Z_+LX_-\bigr).
\]

There must be at least two distinct observed earlier positions, so that the
two-column design has full rank. Unsupported scales are excluded and return
zero by definition. For any feature-specific intercept and slope matrix
\(B\in\mathbb R^{2\times F}\), adding the affine history \(ZB\) gives

\[
E(X+ZB)=Q_+\bigl(X_++Z_+B-Z_+(LX_-+B)\bigr)=E(X),
\]

because \(LZ_-=I_2\). This identity holds with gaps: missing positions retain
their session coordinates, and both sides use the same mask. The energy and
coverage router therefore receives identical inputs. Every value expert has
\(f_s(0)=0\), so the combined correction \(C\) satisfies

\[
C(X+ZB,Q)=C(X,Q),\qquad C(ZB,Q)=0.
\]

These equalities apply coordinatewise to every forecast horizon. For the full
forecast \(P(X)=W\,\mathrm{vec}(QX)+b+C(X,Q)\), they imply the more useful
controlled-response identity

\[
P(X+ZB)-P(X)=W\,\mathrm{vec}(QZB).
\]

Thus the linear anchor alone determines the response to an affine nuisance;
the nonlinear correction cannot introduce additional level/slope interactions.
Where the correction is differentiable, its directional derivative along every
feature-specific constant or linear-time perturbation is zero. This is a
constraint on already-preprocessed network inputs. It does not imply invariance
of a feature-engineering or clipping pipeline applied to raw prices.

The proof uses exact arithmetic and deterministic execution. With dropout,
pathwise equality requires the same dropout masks; evaluation mode removes that
qualification. Floating-point tests use tolerances and an active nonzero
correction on non-affine input, so a disconnected or zero branch cannot pass
merely by returning zero. Appropriate additional paper checks are the full
anchor-response identity and Jacobian directional tests; mathematical
invariance alone is not predictive evidence or a novelty claim.

One limitation follows from the same extrapolation construction. Under an
affine signal plus independent observation noise of variance \(\sigma^2\),
the later innovation at position \(j\) has variance

\[
\operatorname{Var}(e_j)=\sigma^2\left(1+\frac1m+
\frac{(j-\bar t)^2}{\sum_{i=0}^{m-1}(i-\bar t)^2}\right)
\]

for a fully observed earlier half of length \(m\). Averaged over the later half,
the multiplier is 10 for the four-position scale and 4.7 for the eight-position
scale. Consequently, raw innovation energy is not a scale-neutral noise measure.
The present learned gate may compensate, but this is not guaranteed. A future,
separately registered control could calibrate gate energies by the known
least-squares prediction-noise factor while preserving value amplitudes. The
frozen current architecture is unchanged.

## Closest prior art

| Primary source | Relevant existing idea | Distinction being tested here |
| --- | --- | --- |
| [N-BEATS, ICLR 2020](https://arxiv.org/abs/1905.10437) and [N-BEATS-MOE, 2025 preprint](https://arxiv.org/abs/2508.07490) | Learned polynomial trend/backcast residuals and dynamic weighting of residual-block forecasts | The candidate fits only an earlier subwindow and uses its later extrapolation errors, with an exact affine-null constraint on the entire correction. |
| [TimeMixer, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/a7ac8a21e5a27e7ab31a5f42a0117bdb-Abstract-Conference.html) | Decomposable multiscale mixing and multiple predictors | The correction has a local-affine null response before learned value processing. |
| [Pathformer, ICLR 2024](https://arxiv.org/abs/2402.05956) | Adaptive selection of multiscale pathways | Conditional routing alone is not a new contribution. Here its inputs describe extrapolation innovations. |
| [MoLE, AISTATS 2024](https://proceedings.mlr.press/v238/ni24a.html) | An adaptive mixture augments linear forecasting models | A linear base plus experts is established; the candidate restricts the correction to local-affine innovations. |
| [M²FMoE, AAAI 2026](https://arxiv.org/abs/2601.08631) | Shared frequency-band splitting across Fourier/wavelet views, multiresolution fusion and temporal gating | This candidate uses local extrapolation errors without spectral transforms or cross-view band alignment. |
| [LOAMD, 2026](https://doi.org/10.34133/icomputing.0363) | Lightweight adaptive linear experts, orthogonal expert weights and time-frequency loss | The constraint here concerns the experts' input response to affine history, rather than orthogonality of expert parameters. |
| [OLinear, NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/hash/571c7e164fb1ffbcf2f84a63784451ec-Abstract-Conference.html) | A learned orthogonal transform of temporal correlation structure | No training-covariance basis is estimated here; extrapolation uses only the current observed window. |
| [Dynamic TMoE, ICML 2026](https://proceedings.mlr.press/v306/zhu26ad.html) | Drift detection, expert growth/pruning and a temporal-memory router | This candidate has a fixed scale bank and a window-local innovation gate, without an evolving expert population. |
| [Deep Portfolio Optimization via Distributional Prediction of Residual Factors, AAAI 2021](https://arxiv.org/abs/2012.07245) | Residual factors and amplitude/time-scale inductive biases in financial forecasting | Amplitude-aware prediction itself predates this design. The proposed residual is a temporal extrapolation innovation, not a cross-sectional factor residual. |

Wavelet vanishing moments and local polynomial detrending are also established
ideas. This targeted search is not evidence that the complete literature contains
no equivalent construction. Any publication claim needs a broader review and
results showing that the specific constraint adds value beyond those ideas.
If the initial mechanism test succeeds, a fixed second-difference or wavelet
filter control is also needed before attributing gains specifically to the
earlier-half extrapolation construction: affine annihilation itself is not new.

## Decisive comparisons

Use the same data, labels, splits, preprocessing, seed roster and new tuning budget
for the full candidate and its controls. Keep the original paper's scoring rule
for each domain; do not compare a stock Rank IC to a reservoir forecasting error.

| Arm | Difference from the full candidate | Question |
| --- | --- | --- |
| Linear anchor only | Remove the entire correction branch | Does the extra mechanism improve on its own linear base? |
| Mean-only innovations | Fit a constant rather than an affine trend in the earlier half | Does removing predictable slope matter? |
| Static routing | Learn global scale logits instead of context-dependent logits | Does conditional scale selection matter? |
| Normalized values | Divide each expert's innovations by their RMS magnitude | Does retaining event amplitude matter? |

The existing MIRA Mixer and compact MoE are external reference arms. Actual
parameter counts and compute must be reported, because removing components changes
capacity. A restrained initial search can vary hidden width (16/32) and learning
rate with a fixed loss, optimizer, scale set and epoch budget shared by all arms.
Changing architecture and training recipe simultaneously cannot isolate a mechanism.

Report the registered validation score, variation over seeds and datasets, forecast
error on extremes using thresholds defined from training only, and the contribution
of the correction branch. A single favorable seed, an effectively inactive branch,
or no advantage over the direct ablations would leave the hypothesis unsupported.
Original-paper test periods should be evaluated only under the registered selection
and checkpoint rule, with no test-based architecture reselection.

## Implementation

- [Core and independent anchor](../src/financial_ts/architectures/innovation.py).
- [Scientific contract tests](../tests/test_innovation_architecture.py).
- ``InnovationResidual`` returns `[batch, output_dim]` corrections and exposes
  innovation energy, coverage, routing and expert contributions for inspection.
- ``InnovationRouterEncoder`` adds the direct linear anchor. Its scalar output
  matches the financial adapter; wider outputs can be reshaped by a domain adapter.
- A declared optional zero-based ``cutoff`` slices the input before any observed
  value is inspected. Future values and targets do not enter the correction.

This isolated module does not alter an archived model definition or frozen study.

### Capacity and short-window financial adaptation

With 157 features, 32 sessions, one expert hidden layer and one scalar output,
the direct anchor has 5,025 trainable parameters. The full dynamic router has
8,932 parameters at width 16 and 14,852 at width 32; the corresponding static
variants have 8,660 and 14,308. These counts describe instantiated models, not
the parameter budget of a published comparator.

The independent [paper-financial adapter](../src/financial_ts/architectures/paper_financial.py)
sets a common 221-channel input: the ordered Alpha158 factors followed by the
63 native market descriptors. Every arm receives the same eight calendar sessions.
The innovation bank therefore explicitly uses scales `(4, 8)`. The archived MIRA
Mixer and linear MoE keep their original `(1, 4, 16, 32)` definitions; their two
longer summaries both cover the eight available positions. This duplication is
reported rather than changing an archived model while comparing it.

The StockMamba-inspired arm uses an observed-stock mean to recover the 63
broadcast market channels at each session, a causal gap-aware SSD-style scan,
158 factor gates, temporal attention, and whole-date stock attention. A fully
missing session contributes no scan update but still occupies its calendar
position. It is an independent compact adaptation, not authentic StockMamba code.
All its stocks must remain in the same date batch. Every arm applies the same
masked window before prediction and can receive an explicit historical cutoff.

At width 16, one hidden layer, and no dropout, the instantiated short-window arms
have the following trainable parameter counts. The runtime column is a synthetic
CPU training-date profile, with 300 stocks, one Torch thread, five warmup steps,
then 20 measured AdamW/MSE steps. It is a budget estimate, not forecasting evidence.

| Arm | Parameters | Mean update time (ms) |
| --- | ---: | ---: |
| Direct linear anchor | 1,769 | 6.48 |
| Existing MIRA Mixer | 5,641 | 56.15 |
| Existing compact linear MoE | 2,818 | 64.98 |
| Innovation router | 6,002 | 14.77 |
| Mean-only innovations | 6,002 | 15.28 |
| Static routing | 5,858 | 16.73 |
| Normalized innovation values | 6,002 | 14.57 |
| Native-context StockMamba-inspired adapter | 15,651 | 56.12 |

The sum of mean update times across all eight arms is 0.24508 seconds per date.
For \(D\) training dates, ten epochs and five seeds would therefore require about
\(12.254D\) seconds of serial training, plus validation, data access and checkpoint
costs. Concurrent host activity can change the timing. Fix the actual finite
budget before looking at validation scores.
