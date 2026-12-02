# Inkling 2 Mini: compact financial looping Transformer

`inkling2_mini` is MIRA's current looping-Transformer choice. It is trained from
scratch on historical numeric features. The new module replaces GLM in the
default demo and general benchmark selection; `glm54_mini` remains available to
reconstruct its existing checkpoints and experiments.

## Source and scope

The loop follows Thinking Machines Lab's [Inkling 2 Mini release](https://thinkingmachines.ai/news/inkling-2-mini/)
and [model card](https://thinkingmachines.ai/model-card/inkling-2-mini/), checked
on 2 December 2026. We cross-checked the block readers and message gate against
the [Goodfire architecture appendix](https://www.goodfire.com/research/interpreting-inkling-2-mini/)
and [Transformers v5.25.0 implementation](https://github.com/huggingface/transformers/blob/v5.25.0/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py).
The reference implementation blob is `ba741cb5ca814937df133a75b813b6ab0377fd2d`.

The publisher uses four groups of six layers, repeats the middle two groups
three times, and uses learned attention over block outputs. MIRA keeps this
four-block organization and the cross-pass communication while scaling the
number of layers, width and experts for numeric forecasting. The implementation
is independently written from the disclosed mechanisms; no upstream weights
or source files are bundled.

## What a pass does

1. Project the feature window into embeddings and run a prelude block once.
2. Start each core pass with the same embedding/prelude residual bank.
3. Execute core block A, then core block B, with the same parameters on every
   pass. Each block accumulates only its own attention and expert outputs.
4. From pass two onward, let each core layer read both completed core block
   sums from the preceding pass through separate Q, K, V and feed-forward
   message readers and gates.
5. Run the coda once using the final pass's core sums. A final depth reader,
   normalization and return head produce one forecast.

The previous pass's core sums enter through the message path. They are not
appended to the next pass's ordinary residual bank. An empty current block
does not contribute an extra zero source before its first attention write.
Attention keys and values are recomputed on every pass, and gradients remain
connected across passes. All loop state is local to a forward call.

### Readers and gates

For available block sums, a learned query computes a softmax-weighted average
of RMS-normalized sources. Ordinary depth readers and cross-pass message
readers have separate parameters. A layer has distinct Q/K/V/FFN message paths.

The gate combines a current read `x` and a previous-pass read `m`:

```python
z = down(concat(rms(x), rms(m)))
mixed = (1 - tanh(forget(z))) * x + tanh(gain(z)) * m
```

`down` is randomly initialized; `forget` and `gain` start at zero. This gives
an identity update until the message path learns to contribute, following the
publisher's described stable introduction of looping. With dropout disabled,
one and three passes therefore agree at initialization. They can differ after
the gates train. The checked upstream initializer does not explicitly zero
these gate output projections, so this is an explicit MIRA initialization
choice rather than an assertion about its released checkpoint initialization.

## Financial configuration

The [shipped YAML](../../configs/inkling2_mini.yaml) uses these settings:

| Setting | Value |
| --- | ---: |
| Input factors / historical sessions | 157 / 32 |
| Hidden width / attention heads | 32 / 4 |
| Layers per residual block (`num_layers`) | 1 |
| Stored Transformer layers | 4 |
| Trainable parameters | 80,705 |
| Shared middle layers | 2 |
| Core passes (`loop_steps`) | 3 |
| Layer applications per forecast | 8 |
| Routed experts / active experts per token | 4 / 2 |
| Message-gate rank | 8 |
| Dropout / router auxiliary weight | 0.1 / 0.01 |
| Optimizer / learning rate / weight decay | AdamW / 0.001 / 0.0001 |
| Epoch ceiling / early stopping patience | 12 / 4 |

`num_layers=n` means **n layers in each of four residual blocks**. Stored depth
is `4*n`; executed depth is `2*n + 2*n*loop_steps`. Increasing pass count adds
compute without adding parameters. Equal numerical `num_layers` values across
MIRA architectures do not imply equal parameter counts or compute. The generic
benchmark uses two layers per block and the constructor's gate rank of 16;
its budget is larger than this compact YAML preset.

Setting `num_layers=6` gives the original 24-stored/48-executed layer layout
at three passes, while retaining MIRA's compact width and financial components.

MIRA uses full causal attention across its short historical window, sinusoidal
positions and compact SwiGLU experts without a shared expert. The original's
local/global attention schedule, grouped-query layout, short convolutions,
learned position biases, large expert pool, image encoder, vocabulary head and
low-bit training are outside this adaptation. No language-model capability or
financial performance transfers from the original model's results.

## Run and compare

Exercise the complete synthetic Qlib workflow:

```bash
fts demo --model inkling2_mini --epochs 1 --device cpu --output runs/inkling-check
```

For imported data, use `fts train --config configs/inkling2_mini.yaml` and the
appropriate provider/universe settings. For the existing verified CSI300
snapshot, the separate bounded search preset keeps the **26 November 2026**
release and supplies the financial data contract:

```bash
fts hpo --provider .data/cn --config configs/hpo_inkling2_cpu.json \
  --output runs/inkling2-hpo
```

This preset registers up to 12 screening trials and confirms up to two
challengers with a retrained Transformer control across two folds and five
seeds. Conditional search includes pass counts 1/2/3, gate ranks 8/16 and
compact expert counts. Each loop depth is a separately trained candidate;
changing the inference depth of a checkpoint is not an evaluated upgrade.
Selection remains validation-based. This preset is a runnable experiment,
not a completed result or a claim of better Rank IC or returns.

## Compatibility and verification

`inkling2_mini` has a distinct checkpoint identity. Historical GLM weights,
result labels, published searches and the registered eight-model CSI300
protocol retain their original definitions. TimesFM's pretrained loop and the
Part 4 looped Mixer are separate experiments.

Behavioral tests check sharing, reset/message isolation, the gate equation,
causal and padding invariance, cross-pass gradients, learnability and strict
state reload. The parameterized Qlib workflow test also trains, exports and
replays the new architecture with its fitted preprocessing. Implementation
verification and synthetic learning checks do not establish a market edge.
