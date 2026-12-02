# Research recovery status — 2026-12-02

[Original workflow](https://github.com/BenjiKCF/MIRA/actions/runs/46643405097) completed on December 1 at 17:28 UTC with a failed overall conclusion, despite successful longer-history HPO training and in-run audit. The original failed job and both uploaded artifacts remain intact.

| Stage | Actual outcome | Recovery |
| --- | --- | --- |
| Reusable CPU environment | Built and uploaded | [1.51 GB archive](https://github.com/BenjiKCF/MIRA/actions/runs/46643405097/artifacts/15487805438), GitHub-reported ZIP digest `d83f23f5acb455008f86bc1cb55abb38e7ff223863e81dacbaf956a1472c91b8`; not independently downloaded or physically deployed |
| Alpha158/index coverage | Completed and independently recovered | Coverage only; exact published descriptors and VWAP provenance remain unqualified |
| Matched controls | `KeyError: 'feature'` on DK_L | SharedTSDatasetH intentionally discards learning factors; fetch DK_I factors and align to DK_L label endpoints; real Qlib equivalence regression |
| Five-day panel | All fits/forecasts retained; strict JSON failed on nonfinite correlation | Existing independent audit preserved; normalize undefined correlations to null, recover result/manifest without training |
| Longer-history HPO | Training completed and in-run audit reported 272 files | Final artifact upload failed with EACCES on evidence directory; no independently retrievable HPO evidence |

[Retained panel audit](panel-five-day-recovered.md) remains the verified numeric result. [Log-only HPO receipt](../reports/hyperparameter_search/longer_history_20261201-log-only.json) records the actual completed runner summary and best recipe for provenance, not independently verified research results. Do not promote it to the main metrics tables or claim generalization. The temporary runner has ended; the HPO evidence ZIP was never published. A separate, explicitly registered HPO replay would be necessary to recover comparable independently auditable evidence; no replay is launched by this recovery. The full research workflow is now manual-dispatch only to avoid duplicating completed runs; its upload permissions are repaired for future runs. The new targeted workflow runs only the missing matched controls and finalizes the retained panel artifacts. No change to scientific recipes, dataset or test scope.


## Targeted recovery checkpoint (2 December 2026)

[Run 46717689394](https://github.com/BenjiKCF/MIRA/actions/runs/46717689394) successfully passed 20 focused tests, authenticated the original archive, and restored the complete five-day result and manifest **without retraining**. Its [retained artifact](https://github.com/BenjiKCF/MIRA/actions/runs/46717689394/artifacts/15524897319) was independently downloaded: ZIP SHA-256 `dc2eb161d1a93937821a5b956253c01f3cc454592bb4427ce71072d898287ef2`, 192 ZIP members with all CRCs valid, all 190 panel manifest entries matched, 42/42 finite numerical checkpoints and best-epoch selections verified, all validation rosters and Rank ICs reproduced, and all seven test rosters, RMSE, Rank IC and paired bootstrap intervals reproduced. Constant-zero undefined correlations are now JSON null, not numerical zero. The original failure remains recorded; the recovered summary is complete.

The matched-control retry successfully extracted the real shared dataset and trained LightGBM, but failed at validation scoring because Qlib names the raw target `LABEL0` while the shared HPO score function expects `label`. Normalize the target name at the supervised control boundary and exercise both actual LightGBM and Ridge fits through the scoring function in a focused regression. No change to model recipes, factor values, labels or endpoint selection. Retry only the targeted workflow; no new panel or longer-history HPO fits.


## Targeted recovery completed (2 December 2026)

[Run 46731189252](https://github.com/BenjiKCF/MIRA/actions/runs/46731189252) passed every step, including the focused regression tests, retained panel authentication and recovery, missing matched one-day controls and artifact upload. [Independent audit and metrics](matched-controls-verified.md) verify the downloaded ZIP, all 211 CRCs, 209 manifest entries, all 42 panel fits and all seven test forecast sets, both controls' common roster and validation selection, daily metrics and paired intervals. The original failed runs are preserved; no panel or HPO replay occurred. Native input qualification has been retained separately. The initial research recovery is closed with the 240-session HPO remaining log-only due to the unrecoverable evidence upload failure, not independently verified. No merge, dataset change, orders or physical deployment.
