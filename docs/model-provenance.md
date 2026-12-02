# MIRA model provenance and primary references

**MIRA — Multiscale Investment Research Architecture** combines published ideas
with local financial forecasting designs. A citation identifies where a
mechanism comes from. It does not transfer the source paper's benchmark results
to MIRA or make a compact adaptation an exact reproduction.

The [unified results table](results-overview.md#unified-one-day-results) reports
MIRA's own saved experiments. Model names, training budgets, forecast targets
and data must be considered together when comparing those results.

## Catalog models

| MIRA model | Primary source | Relationship to the source |
| --- | --- | --- |
| `lightgbm` | Ke et al. (2017), [LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html), NeurIPS | Uses the LightGBM library on the current-day financial factors. The paper supplies the algorithm; the financial data and experiment are local. |
| `transformer` | Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762), NeurIPS | A small temporal self-attention encoder with numeric feature projection and a return head. The original translation encoder–decoder, tokenizer and training task are not reproduced. |
| `deepseek_v41_mini` | DeepSeek-AI (2026), [DeepSeek-V4.1-Flash-1017 official model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) and [V4.1 technical report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf) | A randomly initialized, compact adaptation of compressed retrieval, KV reuse, hyper-connections and expert routing. See the [retained and omitted components](architectures/deepseek.md). It does not load DeepSeek weights or inherit language-model performance. |
| `inkling2_mini` | Thinking Machines Lab (2026), [Introducing Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) and [model card](https://thinkingmachines.ai/model-card/inkling-2-mini/); [Goodfire architecture appendix](https://www.goodfire.com/research/interpreting-inkling-2-mini/); [Transformers v5.25.0 reference](https://github.com/huggingface/transformers/blob/v5.25.0/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py) | Current looping-Transformer adaptation: prelude, two shared middle blocks, coda, attention residuals, and separate gated messages from the preceding pass. Uses smaller numeric projections, causal full-window attention, sinusoidal positions and compact routed experts. Independently implemented, randomly initialized; no upstream weights or claimed reproduction of language-model capability. See [equations and adaptation boundary](architectures/inkling.md). |
| `glm54_mini` (historical) | Z.ai (2026), [GLM-5.4: Toward Generalized Coding with Our First Loop Transformer](https://z.ai/blog/glm-5.4?lang=en), official technical release | Earlier shared-block adaptation, retained under its original identity for checkpoints, registered studies and explicit comparisons. The official release is a technical source, not a peer-reviewed paper. See the [original loop and attention implementation](architectures/glm_qwen.md#glm-54-adaptation-a-loop-transformer). |
| `qwen4_mini` | Qwen Team (2026), [Qwen4-Max: Your New Teammate Has Arrived](https://qwen.ai/blog?id=qwen4-max), official technical release | Adapts gated-delta mixing, sparse attention, gated residual updates and experts. The [architecture notes](architectures/glm_qwen.md#qwen4-adaptation) explain the released-code corroboration and local simplifications. No Qwen checkpoint is used. |
| `timesfm3_mini` | Jain and Sen, Google Research (2026), [TimesFM-3: A zero-shot foundation model for multivariate forecasting](https://www.research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/) and [official implementation](https://github.com/google-research/timesfm/tree/918df02c9d366b2145bc5876135fa2131d3ed2a6/src/timesfm3/torch) | A from-scratch adaptation of patching, temporal/variate interaction and refinement. It is distinct from the separately configured official pretrained model. See [TimesFM adapters](architectures/timesfm.md). |
| `multiscale_residual_mixer` | Chen et al. (2023), [TSMixer](https://arxiv.org/abs/2303.06053); Wang et al. (2024), [TimeMixer](https://proceedings.iclr.cc/paper_files/paper/2024/hash/a7ac8a21e5a27e7ab31a5f42a0117bdb-Abstract-Conference.html); Zeng et al. (2023), [LTSF-Linear](https://arxiv.org/abs/2205.13504) | A local MIRA design combining trailing feature summaries, a linear path, causal convolution/MLP residual blocks and learned gains. These papers motivate restrained linear/mixing capacity; this model is neither official TSMixer nor official TimeMixer. |
| `regime_linear_moe` | Jacobs et al. (1991), [Adaptive Mixtures of Local Experts](https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf), Neural Computation | A local MIRA design using linear experts and a softmax gate on historical factor descriptors. The original paper supplies the mixture-of-experts principle. A learned gate does not establish that named economic regimes have been recovered. |

`timesfm3_pretrained` is the exception to the randomly initialized neural
models: it loads an official checkpoint through an explicit local adapter.
Its pretrained data, inputs, weights and license differ from the scratch
models. The [checkpoint and license guide](architectures/timesfm.md#timesfm3_pretrained)
records those boundaries.

The optional cross-stock research models also cite Li et al. (2024),
[MASTER: Market-Guided Stock Transformer for Stock Price Forecasting](https://arxiv.org/abs/2312.15235),
AAAI. MIRA borrows market-conditioned and stock-interaction ideas; the
[cross-sectional architecture notes](architectures/cross-sectional.md) explain
why its data, masking, market representation and training recipe constitute
local adaptations.

## MIRA Mixer and MoE designs

The exact financial backbone is specified in
[Small financial forecasting candidates](architectures/financial.md). TSMixer
is an all-MLP forecasting architecture, and TimeMixer studies decomposable
multiscale mixing. MIRA instead uses trailing means at several scales, causal
convolution/feature mixing and an explicit linear return path. These differences
matter when attributing results: a MIRA Mixer result is a result for this local
architecture under the recorded protocol.

The nine [Part 4 variants](part4-neural-research.md#nine-fixed-variants) are local
controlled changes to that backbone:

| Variant family | Mechanism and source attribution | Local scope |
| --- | --- | --- |
| Mixer–MoE hybrid | Mixture-of-experts principle from [Jacobs et al. (1991)](https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf) | Combines MIRA's multiscale linear and temporal residual expert forecasts using a historical-feature/hidden-state gate. It does not reproduce the 1991 architecture or a later flagship MoE. |
| Looped Mixer | Recurrent shared depth has precedent in [Universal Transformers](https://arxiv.org/abs/1807.03819), Dehghani et al. (ICLR 2019), and the cited GLM-5.4 release | Repeats the exact same Mixer block objects. It uses neither Universal Transformer's attention architecture nor adaptive halting. Increasing passes increases computation without increasing the repeated block's parameter count. |
| Huber plus ranking | Pairwise logistic ordering loss is related to [RankNet](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/), Burges et al. (ICML 2005) | Adds a same-date, nontied-stock-pair logistic term to Huber regression. The loss is an ordering surrogate, not a differentiable implementation of Spearman correlation or a portfolio-return objective. |
| Multi-horizon Mixer | Shared representation with separate supervised output heads; local experiment design | Predicts delayed 1-, 5- and 10-session returns with observed-label masks. No particular published multi-horizon model is claimed as the implementation source. |
| Combined variant | Local composition of the preceding mechanisms | Combines shared loops, expert routing, ranking and horizon heads. It must be evaluated as its own model; component citations do not establish a gain from combining them. |

The parameter counts and optimizer ownership in the saved receipts are
authoritative. The local matched AdamW/Muon experiment is the evidence for an
optimizer comparison; comparing unrelated selected models across searches
does not isolate an optimizer effect.

## 2026 research hybrids

The new search adapts mechanisms from recent time-series papers to MIRA's
157-factor, delayed-return task. The papers are primary sources for the ideas;
their published domains and benchmarks differ from this CSI300 experiment.
The names below identify local hybrids, not official implementations or an
established financial state of the art.

| Local candidate | Verified 2026 primary source | Mechanisms being adapted and scope |
| --- | --- | --- |
| `spectral_regime_moe` | Huang, Zou, Wang, Aslam and Dong (2026), [M²FMoE: Multi-Resolution Multi-View Frequency Mixture-of-Experts for Extreme-Adaptive Time Series Forecasting](https://arxiv.org/abs/2601.08631), AAAI 2026 | Uses fixed Fourier bands of centered, observed projected history and causal dyadic mean contrasts inspired by Haar wavelets. Spectral/temporal descriptors route nonlinear residual experts beside MIRA's linear summary shortcut. It omits the paper's learned shared band splitter, continuous wavelet transform and multiresolution fusion losses. The source evaluates hydrological forecasting, not this stock universe. |
| `progressive_patch_mixer` | Zhang, Wang, Wang and Wang (2026), [SEMixer: Semantics Enhanced MLP-Mixer for Multiscale Mixing and Long-term Time Series Forecasting](https://arxiv.org/abs/2602.16220v3), WWW 2026 | Uses right-aligned learned pooling at patch scales P/2P/4P, random causal patch interaction during training, normalized full causal interaction at evaluation and adjacent-scale progression. There is no query–key attention or Monte Carlo inference. These choices adapt the paper's random-interaction and progressive-mixing ideas to a causal financial encoder. |
| `spectral_patch_moe` | [M²FMoE, Huang et al. (2026)](https://arxiv.org/abs/2601.08631) and [SEMixer, Zhang et al. (2026)](https://arxiv.org/abs/2602.16220v3) | A local composition: the progressive patch representation joins Fourier and Haar-inspired views as inputs to MIRA's residual experts. It is a distinct candidate, not an official model from either paper. |

The optional direct-expert loss is inspired by El Mahtout and Ziel,
[Fast Training of Mixture-of-Experts for Time Series Forecasting via Expert Loss Integration](https://arxiv.org/abs/2605.10330v4)
(EliMoE; 2026 preprint, version 4 revised 20 November 2026). MIRA implements
direct expert Huber supervision weighted by `architecture_kwargs.expert_loss_weight`,
so experts can learn beyond their current routing weights. It does not implement
the paper's temporal specialist masks or online learning. The registered search
space and selected configuration determine whether this term is active in a
given run; a zero weight disables it.

The [result report](results-overview.md) includes a new candidate only after
its study has completed and the saved evidence passes verification. Recent
publication dates and source-paper performance claims do not replace the local
validation, retrained references or historical portfolio evaluation.

## Optimizer sources

| Method | Primary citation | MIRA use |
| --- | --- | --- |
| AdamW | Loshchilov and Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101), ICLR 2019 | Uses PyTorch's AdamW implementation; the actual weight decay and learning rate are recorded per trial. Zero configured decay does not become regularization merely because the optimizer is named AdamW. |
| Muon | Keller Jordan, [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/) (2024), and [PyTorch Muon documentation](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html) | Applies Muon to eligible hidden matrix parameters and AdamW to the remaining groups. Saved receipts specify the exact groups, rates, momentum and implementation. No source-model training-speed claim is transferred to MIRA. |

## Bibliographic details for the core papers

- **Vaswani et al. (2017).** *Attention Is All You Need.* NeurIPS. [Primary paper](https://arxiv.org/abs/1706.03762).
- **Chen, Li, Yoder, Arik and Pfister (2023).** *TSMixer: An All-MLP Architecture for Time Series Forecasting.* Transactions on Machine Learning Research. [Primary paper](https://arxiv.org/abs/2303.06053).
- **Wang et al. (2024).** *TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting.* ICLR. [Conference paper](https://proceedings.iclr.cc/paper_files/paper/2024/hash/a7ac8a21e5a27e7ab31a5f42a0117bdb-Abstract-Conference.html).
- **Zeng, Chen, Zhang and Xu (2023).** *Are Transformers Effective for Time Series Forecasting?* AAAI; preprint first posted in 2022. [Primary paper](https://arxiv.org/abs/2205.13504).
- **Jacobs, Jordan, Nowlan and Hinton (1991).** *Adaptive Mixtures of Local Experts.* Neural Computation. [Author-hosted paper](https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf).
- **Dehghani, Gouws, Vinyals, Uszkoreit and Kaiser (2019).** *Universal Transformers.* ICLR; preprint first posted in 2018. [Primary paper](https://arxiv.org/abs/1807.03819).

Sources checked on **1 December 2026**. Official model releases and library
documentation are explicitly distinguished from peer-reviewed papers and
preprints. Links above provide credit and implementation context; measured
MIRA performance comes from the linked experiment evidence.
