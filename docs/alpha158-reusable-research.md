# Reusable research environment and Alpha158 benchmark plan

Independent historical research only. No alteration of the registered shadow pilot or any previous experiment. The pilot is suspended; missing sessions remain missing. The new Linux amd64 image is not claimed to match the original pilot's kernel/platform fingerprint. No live orders.

## Reuse

Build once from the repository root: `docker compose -f compose.research.yml build`. Run `docker compose -f compose.research.yml run --rm research python -VV`. The named volumes retain data and runs across containers; do not use `down -v`. Back up volumes independently. If downloading the verified pinned archive is necessary, use `docker compose -f compose.research.yml run --rm research fts download-chenditc --provider /data/cn --release 2026-11-26`. Reuse the existing provider instead of downloading again. No daily refresh.

The constraints are derived from the published H3 environment receipt; this is a new installation, not an attestation that the whole historical runtime was recreated. CI records the actual installed versions, base image identity, Python and image ID and saves the built image and checksum for 90 days. Download the image artifact before expiry; verify using sha256sum -c, then `gzip -dc mira-research-image.tar.gz | docker load`. The floating Python 3.12 base tag is not a rebuild guarantee; the saved image is the reusable binary artifact. Persist it privately on the NAS or workstation; this PR does not provision either device.

## External reference results (different protocols)

Qlib CSI300 static Alpha158 benchmark: [official table](https://github.com/microsoft/qlib/tree/main/examples/benchmarks). TRA 0.0440 IC / 0.0540 RankIC; DoubleEnsemble 0.0521 / 0.0502; XGBoost 0.0498 / 0.0505; LightGBM 0.0448 / 0.0469. TRA is the highest RankIC in that table; DoubleEnsemble leads IC and reported annualized return (11.58%). Qlib's dynamic DDG-DA result uses a 20-day label and is not directly comparable.

Academic comparators: [TRA, KDD 2021](https://arxiv.org/abs/2106.12950); [DoubleAdapt, KDD 2023](https://doi.org/10.1145/3580305.3599315) uses Qlib crowd data and supports Alpha158; [WaveDSTN, Entropy 2026, Table 2](https://doi.org/10.3390/e28050548) reports CSI300 RankIC 0.057 ± 0.0023 (2019–2020); [StockMamba, Mathematics 2026, Table 3](https://doi.org/10.3390/math14111859) reports CSI300 IC 0.065 ± 0.002, RankIC 0.069 ± 0.002 (2020Q3–2022Q4; 158 stock plus 63 market features). These are author-reported reference values, not reproduced results or an exhaustive SOTA ranking.

MIRA H2 MoE: 0.045572 IC, 0.056088 RankIC, 10,850 parameters. H3 selected Mixer: 0.019233 IC, 0.033131 RankIC. Different periods, inputs (157 factors), seed aggregation and selection budgets prevent superiority claims. Use separate rows for published and matched results.

## Execution plan

The new runner fits LightGBM and ridge using Qlib's MIRA feature handler, the verified H2 provider, the final H2 fold and the exact H2 test endpoint/label roster. LightGBM uses validation L2 early stopping; ridge chooses alpha on validation RankIC. It records aligned daily forecasts and a paired date-block difference (MIRA minus control according to the underlying helper's signature; inspect its output). It is a local matched-data control, not a reproduction of the upstream Qlib full Alpha158 workflow. Next reproduce TRA, DoubleEnsemble, XGBoost and official MASTER under a frozen common feature contract including VWAP, and audit feature differences. Paper-specific extra market features and online adaptation need separate input/label contracts. Run the same costed Qlib portfolio engine across all candidates.

The longer-history HPO keeps test and validation dates fixed, expands training to 240 sessions, and compares the H1 Mixer/H2 MoE exact recipes as fixed reference candidates with new search trials. 16 screening trials, 6 epochs, 2 folds and 5 seeds for up to 5 confirmed candidates. This is not an equal-update comparison with the 120-session studies. No claim until execution artifacts are audited. Primary selection remains validation-only.
