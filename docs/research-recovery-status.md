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
