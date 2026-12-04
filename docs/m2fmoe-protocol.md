# M²FMoE reservoir protocol and executable reconstruction

Audit date: 4 December 2026. This is the hydrology benchmark associated with the
AAAI 2026 M²FMoE paper. It is separate from MIRA's financial ranking experiments.
The same dates alone would not make a financial experiment comparable with this
reservoir benchmark.

## What is fixed, and what remains a reconstruction

The implemented `paper_reconstructed` profile uses the public reservoir archive,
the released July boundaries, released validation/test origin rules, released
training sampling algorithm, and the paper's reservoir-specific oversampling
percentages. It declares GMM seed 2025 because the public generator does not fix
that seed. The original paper's training roster has not been recovered.

The independent adapter is
[`hydrology_protocol.py`](../src/financial_ts/hydrology_protocol.py). It does not
vendor the authors' model implementation. The preparation CLI is
[`prepare_m2fmoe_protocol.py`](../scripts/prepare_m2fmoe_protocol.py).

Primary sources:

- [Paper, arXiv v1](https://arxiv.org/html/2601.08631v1) and
  [15-page PDF](https://arxiv.org/pdf/2601.08631v1): experimental settings on page 5,
  results in Table 1 on page 6, Appendix B on pages 10–11, Appendix C/Table 5 on
  page 11, additional benchmarks in Appendix J on pages 14–15.
- [Official M²FMoE source](https://github.com/Yaohui-Huang/M2FMoE/tree/f306df4f186594dfedd2f856b2d8a67ab8e678c8),
  commit `f306df4f186594dfedd2f856b2d8a67ab8e678c8`.
- [Released data generator](https://github.com/Yaohui-Huang/M2FMoE/blob/f306df4f186594dfedd2f856b2d8a67ab8e678c8/processed_datasets/data_processing.py),
  especially `read_train_dataset`, `get_val_data_index`, `get_train_data`, and
  `get_test_data_index`.
- [Original MCANN repository](https://github.com/davidanastasiu/mcann/tree/50968c348854d3a3c078dd47387cab91d77f5ebc),
  commit `50968c348854d3a3c078dd47387cab91d77f5ebc`; its README links the public
  data and its `models/{reservoir}.txt` files provide the predecessor settings.

## Exact temporal contract

All timestamps below are the UTC timestamps from the raw TSV header.

| Component | Exact released rule | Observed count |
|---|---|---:|
| Pool for training, validation, GMM and original scaler | `1991-07-01 23:30:00 <= t < 2018-06-30 23:30:00` | 236,664 hourly values |
| Validation | 60 Python random draws from this pool, seed 2007; origins are forecast target starts | 60 windows |
| Nominal test interval | `2018-07-01 00:30:00 <= t < 2019-07-01 00:30:00` | 8,760 hourly values |
| Test origin grid | First test timestamp plus `8*i` hours for `i in range((8760-72)//8)` | 1,086 windows |
| Model input | `[origin-360, origin)` | 360 hours, one sensor |
| Model output | `[origin, origin+72)` | 72 hours, same sensor |

The main paper text says **January 1991**; Appendix B says **July 1991**, and both
released loaders/configurations use July. The adapter follows the executable
July boundary and records the discrepancy. There is no contiguous validation
date block in this protocol.

The source sets `data_lens = input_len + output_len + 1 = 433`. For finite data,
validation is exactly:

```python
rng = random.Random(2007)
origins = [rng.randint(72, 236664 - 433 - 1) + 360 for _ in range(60)]
```

The draw order is preserved. Validation origins range from
`1991-10-28 12:30:00` to `2018-02-03 04:30:00`. The SHA256 of the little-endian
int64 origin array is
`77aa09f09d508c1939a76e50de42988be881bdbd58b1f86096db3886f61542b3`.

Test origins run from `2018-07-01 00:30:00` to `2019-06-27 16:30:00`; the last
target is `2019-06-30 15:30:00`. The source range omits one additional valid
origin at `2019-06-28 00:30:00`. The adapter preserves that omission. The test
origin-array SHA256 is
`f06ed8347814453df4cebe1c2d777de2e66142aec5390c566bda99f178d55b84`.

There is one hourly value between the exclusive training-pool endpoint and the
first test origin. That value can appear in the first test input as historical
context, but is outside the fitted scaler and GMM pool. The compact prepared
timeline contains 245,425 values through the exclusive test endpoint.

## Data access, integrity and licensing

The author-hosted
[MCANN-datasets.zip](https://clp.engr.scu.edu/static/datasets/MCANN-datasets.zip)
was available directly without credentials or a manual acceptance step. The
download is 7,821,090 bytes. Its SHA256 is:

```text
6a4a722e2084d93823f5e4a4eafb5036adb68c54b7bb332d821fef871d564048
```

| Reservoir | Target sensor | Archive TSV | File SHA256 |
|---|---|---|---|
| Almaden | 4001 | `reservoir_stor_4001_sof24.tsv` | `e811c3e0c87dfa294964179e1415684aeec6520a1eb96cf45d60a4ad688db68d` |
| Coyote | 4005 | `reservoir_stor_4005_sof24.tsv` | `828b7b50c16c173bab05991376c59ade95bce01e8d8ce1274daa394fb02a33b0` |
| Lexington | 4007 | `reservoir_stor_4007_sof24.tsv` | `64c0744b6f3d007c02f11a38e9cabaf743294ce6fdb3ba0e934eb44fb4bdd5f8` |
| Stevens Creek | 4009 | `reservoir_stor_4009_sof24.tsv` | `f91b7cf740b5a79fedf54d027a0b6f726c0053609b6b7428563884b7ec6585e5` |
| Vasona | 4011 | `reservoir_stor_4011_sof24.tsv` | `8461933b09fa9be61976a975de9d06fd3e1466b692991d84d9908ee550dd2a8f` |

All members are beneath `MCANN-datasets/`. The header is
`TSC_TSTAMP_UTC\tTSC_VALUE_F`. The actual archive spans 1973–2020, so using its
entire contents would change the benchmark. The adapter explicitly selects the
published periods, verifies all hashes, checks the hourly grid, and refuses
missing/nonfinite values. The inspected selected periods have no missing values
or hourly gaps. No interpolation or imputation was needed.

The MCANN code repository has an MIT license. The M²FMoE repository has no
LICENSE file at the pinned commit, and the downloaded data ZIP contains no
license statement. Public download availability is not an explicit data
redistribution license. The M²FMoE implementation is therefore kept as a
separate source snapshot for local execution, rather than copied into MIRA.

## Training roster reconstruction

The code fits a three-component Gaussian mixture to standardized first
differences of the entire pretest pool. The first difference is initialized to
1, as in the release. Thresholds are midpoints between the sorted component
means. Oversampling uses 18 shifted windows at a four-hour stride.

The release fixes Python sampling seed 1010, but leaves the preceding GMM fit
unseeded. This adapter explicitly supplies GMM seed 2025 and records the runtime
versions, learned thresholds, origin-array hashes, and actual counts. These are
reproducible reconstructed indices, not claimed recovered paper indices.

The following counts were obtained with Python 3.11, NumPy 1.26.4 and
scikit-learn 1.9.1. Every row uses exactly the same 60 validation origins and
1,086 test origins.

| Reservoir | Normal quota | Oversampling setting | Actual oversampled | Total training windows | Full-window overlaps with validation |
|---|---:|---:|---:|---:|---:|
| Almaden | 30,000 | 40% | 12,007 | 42,007 | 6,999 |
| Coyote | 40,000 | 40% | 16,011 | 56,011 | 9,437 |
| Lexington | 40,000 | 40% | 16,006 | 56,006 | 9,472 |
| Stevens Creek | 40,000 | 20% | 8,010 | 48,010 | 8,097 |
| Vasona | 40,000 | 40% | 16,013 | 56,013 | 9,459 |

The source checks the oversampling quota before each 18-window batch, so a
quota can be exceeded by up to 17. It also mutates the draw index inside that
loop and uses the resulting index for the following normal-sample check. Both
behaviors are retained.

Another material source detail is the random history-start range:
`[72*4, pool_length - 31*72*4 - 1]`, inclusive. Consequently, the reconstructed
training origins end in July 2017 even though the declared pool ends in June
2018. For the observed arrays, the last origin is `2017-07-08 18:30:00` for four
reservoirs and `2017-07-09 12:30:00` for Coyote. The latter can exceed the
initial draw bound because the normal branch inherits the mutated index. This
behavior has not been silently corrected.

The alternative `released_config_reconstructed` profile uses 40% oversampling
for Stevens Creek, following MCANN's predecessor config. It is a distinct
profile because the M²FMoE appendix specifies 20% for that reservoir.

## Overlap and scaling audit

The release excludes training origins within 71 hours of each validation
origin. Thus the reconstructed training **target intervals** do not overlap
validation target intervals. Their 360-hour histories can overlap, and the
full 432-hour input/target windows overlap at the counts shown above.

The 60 validation draws contain one pair with overlapping targets and five
pairs with overlapping full windows. There are no duplicated validation origins
in this particular seed, although the released selection rule permits them.

The original z-score mean and population standard deviation are fitted on the
entire 236,664-hour pretest pool before validation exclusion. This includes
values appearing in validation windows. Reproducing that protocol and making a
strong chronological generalization claim are different goals.

The optional `window_disjoint_sensitivity` output removes every training window
whose complete 432-hour interval intersects any validation interval and refits
the scaler excluding all validation input/target timestamps. It preserves the
same test origins. It retains 35,008 / 46,574 / 46,534 / 39,913 / 46,554 training
windows in the table's reservoir order.

This sensitivity is deliberately named narrowly: its GMM thresholds and
candidate origins are inherited from the source reconstruction, and validation
remains random in time. It is not claimed as a complete leakage-free selection
procedure. A separate chronological validation study would need its own
preregistered boundaries, train-only GMM/scaler fitting, and new training roster.

## Prepared-array interface and execution

Install the project runtime plus NumPy, pandas and scikit-learn. No PyTorch
dependency is needed to prepare the data.

```bash
PYTHONPATH=src python scripts/prepare_m2fmoe_protocol.py \
  --archive /path/to/MCANN-datasets.zip \
  --output-dir /path/to/prepared \
  --profile paper_reconstructed \
  --gmm-seed 2025 \
  --window-disjoint-sensitivity
```

The output directory must be empty. Each reservoir receives one compact NPZ
file and a JSON manifest entry with artifact/source hashes and audit metadata.
Sensitivity files have a separate `.window_disjoint.npz` suffix. No pickled
objects are required to read these files.

```python
from financial_ts.hydrology_protocol import load_prepared, rolling_metrics

data = load_prepared("/path/to/prepared/Almaden.npz",
                     expected_sha256=manifest_entry["artifact"]["sha256"])
x, y = data.windows("train", indices=[0, 1, 2])
# x: float32 (3, 360, 1); y: float32 (3, 72, 1)
# The arrays are standardized using the recorded pool mean/std.
original_prediction = data.inverse_transform(model_prediction)
_, original_target = data.windows("test", indices=test_indices, scaled=False)
metrics8 = rolling_metrics(original_prediction, original_target, hours=8)
metrics72 = rolling_metrics(original_prediction, original_target, hours=72)
```

The object exposes `values`, `timestamps`, `train_origins`, `valid_origins`,
`test_origins`, `train_is_oversampled`, `scaler_mean`, `scaler_std`, and
`target_sensor`. Origin indices are target-start positions in the common
timeline. Materializing minibatches avoids duplicating tens of thousands of
overlapping histories in memory.

## Authentic model import and evaluation

Use the pinned external source snapshot with:

```python
from model.M2FMoE import M2FMoE

model = M2FMoE(
    360, 1, 72, dec_in=1, dropout_rate=0.0,
    num_scales=16, expert_num=3, resolution_size=[12, 24],
    use_revin=False, hidden_dim=64, moe_hidden_dim=1, ts_ratio=0.1,
)
prediction, alignment, diversity, cwt_weights, fft_weights = model(x, power, frequencies)
```

The paper's Stevens Creek hidden dimension is 256; the other four use 64.
The core model imports PyTorch, NumPy and PyWavelets. Its utilities also require
pandas, SciPy, matplotlib, scikit-learn and tqdm.

The source CWT routine uses smoothing kernels `[1, 12, 24]`, first differences,
`cgau7`, and 16 logarithmically spaced scales from 10 to 180 at sampling
frequency 1. For a batch of size B, `power` has shape `(B, 1, 16, 360, 3)` and
`frequencies` has shape `(B, 16, 3)`. The model consumes the most recent 36 CWT
time positions but these must come from the transform of the complete
360-hour history. Transforming only 36 hours changes boundary effects/scales.

The [released experiment](https://github.com/Yaohui-Huang/M2FMoE/blob/f306df4f186594dfedd2f856b2d8a67ab8e678c8/experiments.py)
and [trainer](https://github.com/Yaohui-Huang/M2FMoE/blob/f306df4f186594dfedd2f856b2d8a67ab8e678c8/util/trainer.py)
fit **one 72-output model**. The two reported horizons use the first 8 and all
72 predicted values from each origin. They do not require two separate fits in
this released workflow. RMSE is in original value units. MAPE is a fraction
using `abs(prediction-target)/(target+1)`; multiply by 100 only when explicitly
labeling a percentage. At 72 hours, overlapping target timestamps are counted
once per forecast origin, as in the released rolling metric.

The released trainer uses Adam, batch size 48, `shuffle=False`, an initial
learning rate of 0.001 by default and a 0.98 exponential learning-rate schedule.
Its forecast loss is **MSE with reduction=sum**, plus weighted alignment and
diversity terms. Replacing sum by mean changes the relative regularization
strength. The validation predictions are clamped nonnegative after inverse
scaling, and checkpoint eligibility begins at zero-based epoch 20. The exported
test path does not visibly apply the same clamp, another detail any comparison
runner must explicitly register.

## Reproduction limits and a feasible experiment

### Released boundary-gradient discrepancy

The pinned [public core implementation](https://github.com/Yaohui-Huang/M2FMoE/blob/f306df4f186594dfedd2f856b2d8a67ab8e678c8/model/M2FMoE.py)
has SHA256
`8ca3ecce489bfd0c6faa8858436dc47d0b755fcb990f7f46bc71a1c9e790ff83`.
Its shared frequency-boundary parameters are passed through a sigmoid and sort,
then converted with `.long()` and `.item()` to construct hard frequency masks.
The returned forecasting, alignment and diversity objectives have no other
differentiable route to those boundary parameters. Thus this released graph
does not update those boundaries through ordinary backpropagation.

An independent [training-only gradient audit](../reports/m2f_mechanism_screen/20261204_almaden/source_gradient_audit.json)
used seed 0, one complete batch of 48 registered training windows, full CWT power
with shape `(48, 1, 16, 360, 3)`, and the released objective: summed MSE plus
0.05 times each auxiliary term. It performed one backward pass and no optimizer
update. `shared_boundaries.raw.grad` was `None`, although the boundary module
was called six times. This corroborates the discrete-index code path.

The same audit counted 137,025 distinct parameter elements, of which 44,440 had
no gradient on this batch. Five declared modules were not called: `testmap`,
`fusion_gate`, `attn`, `bn`, and `res_linear`. A middle CWT expert also had no
gradient because its two rounded band boundaries coincided for this seed.
The audit records parameter names, shapes, module calls, shared references and
counts; a missing graph path is distinguished from a numerically zero gradient.
In particular, the declared attention layer is unused in the inspected forward
method, so a batch-axis attention concern does not apply to that execution path.

The comparison preserves this public source unchanged. These observations
qualify the exact released implementation being executed; they do not establish
what an unreleased implementation did, invalidate the paper as a whole, or
justify silently repairing a baseline during a registered comparison.

Running the public `run.py` unmodified is not a verified five-reservoir
reproduction. The repository omits its referenced `records/mcann_configs`
directory; missing config files fall back to defaults. Its data-generation path
is relative to a different working directory. Default epochs are 60, while the
paper describes up to 100 and five independent runs. The exact paper seed list
is not released. The test helper invocation in `experiments.py` also does not
match `get_cwt_tensor`'s declared test argument. These issues should be reported,
not concealed by treating a successful import as a reproduced Table 1.

For local CPU feasibility, first profile training batches only, before reading
validation or test scores. The prepared main rosters contain 258,047 training
windows across five reservoirs, 5,378 batches per epoch at batch
size 48 after rounding separately per reservoir. CWT precomputation over all
full histories can consume several GB for one reservoir; cache only the
consumed CWT tail after the full-history transform, or process bounded batches.
Then register a common sample/update budget for authentic M²FMoE and MIRA,
including any deviations from the released training schedule.

A short matched-budget run is an architecture screen under a named
reconstruction. Publication-level claims still require the full seed campaign,
the complete evaluation roster, matched selection rules, stronger baselines,
and disclosed paper/code ambiguities. Published Table 1 values are external
reference numbers, not results reproduced by this data-preparation work.

Verification: seven focused tests cover the full validation origin hash, test
endpoint, forecast causality, normalization round trip, full-window sensitivity,
prefix metrics, and corrupted/out-of-range artifacts. All five public members
were also prepared successfully and their actual rosters/data hashes audited.
An additional source-parity audit executed the original generator's validation
method and training sampling control flow, removing only feature/label
materialization and recording origins instead. All five training and validation
rosters matched exactly when supplied the declared fitted GMM thresholds. This
validates the sampler reconstruction without claiming recovery of the original
unseeded GMM fit.

## Registered local mechanism screen

[`configs/m2f_mechanism_screen.json`](../configs/m2f_mechanism_screen.json)
registers a separate validation-only Almaden screen: authentic M²FMoE, MIRA's
affine-innovation candidate, and its linear anchor; model seeds 0, 1 and 2; five
epochs; all 42,007 fixed-order training origins; batch size 48; one CPU thread.
Each fit completes 4,380 optimizer updates. The original regularization weights
and summed MSE are retained for the official baseline. The candidate and anchor
use summed MSE without auxiliary losses.

[`run_m2f_comparison.py`](../scripts/run_m2f_comparison.py) first creates a
separate development artifact using its `prepare-development` command. The
training command can read only this pretest-pool file. Test observations and a
test-data accessor are absent; the test origin hash is retained as provenance.
The development artifact is copied into the run evidence archive for replay.

The five-epoch screen selects the best validation checkpoint starting at epoch
1, a registered departure from the public trainer's epoch-20 eligibility. Raw
and nonnegative-clamped validation predictions, targets, every epoch's history,
and selected/final checkpoints are saved. The 2018–2019 test remains unevaluated.

The independent CWT cache is checked numerically against the original helper
using training inputs only. The original full-power and cached-tail calls must
also match in forecast, alignment loss, diversity loss, and both routing-weight
outputs. Only after those checks can the runner store the last 36 power
positions, approximately 290 MB for Almaden instead of approximately 2.9 GB.
Five additional tests enforce development-only data access, source and origin
integrity, cache corruption rejection, and this actual source parity when the
separately downloaded original implementation is available.

Mean-detrending, static-routing and amplitude-normalized variants are registered
as optional mechanism ablations. They are excluded from the initial nine fits.
The screen's results support a comparison under this named limited budget;
they cannot establish test performance or superiority to published Table 1.
