# Direct official Qlib baseline

`workflow_config_lightgbm_Alpha158.yaml` is an unchanged copy of Microsoft's
[official workflow at Qlib v0.9.7](https://github.com/microsoft/qlib/blob/da920b7f954f48ab1bb64117c976710de198373e/examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml).
The file has the same Git blob at inspected main commit
`54355232463878d2eebb91fe0ee5fa7fa1f5976c`. Qlib is MIT licensed.
`provenance.json` pins the file and 11 essential released implementation files.

The runner uses the project's **official released `pyqlib==0.9.7`**, verifies
those source files, and calls `qlib.model.trainer.task_train` directly. Its task
uses `LGBModel`, the full `Alpha158` handler, `SignalRecord`, `SigAnaRecord` and
`PortAnaRecord` with `TopkDropoutStrategy(topk=50, n_drop=5)`. No MIRA feature
handler, model wrapper, score transformation, timestamp shift or execution
strategy replaces these classes.

```bash
python scripts/run_official_qlib_baseline.py \
  --provider .data/cn \
  --output reports/official_qlib/canonical_20261204 \
  --kernels 1 --threads 2
```

The default dates remain train 2008–2014, validation 2015–2016 and test
2017-01-01 through 2020-08-01. The provider must cover those dates and the two
trading sessions needed to evaluate the final target. Qlib's official label is
`Ref($close,-2)/Ref($close,-1)-1`; its strategy handles the one-session signal
lag internally. Canonical boundaries are retained even where label maturity
reaches the next segment, and that fact is recorded in `protocol.json`.

Only provider/artifact paths, worker settings and the LightGBM thread count
are overridden in a canonical run. These changes are explicitly recorded.
Single-worker feature extraction and two LightGBM threads limit concurrent
memory use; the default 8 GiB process-tree RSS guard ends a run with a visible
failure record if it exceeds that budget. Peak observed RSS is retained.

For a separately labelled matched comparison, pass `--segments path.json`.
The file can contain a `segments` mapping or just the train/valid/test mapping.
Explicit matched dates must be chronological, within the provider calendar,
and leave two trading sessions for labels to mature before the next segment.
The same official model/handler/strategy hyperparameters remain in use.

Every run saves the original/effective YAML, full provider content fingerprint
before and after execution, package versions, source hashes, official recorder
ID, original prediction/label/portfolio pickles, CSV predictions, signal metrics,
daily returns/costs/turnover, holdings, exposure, official risk analysis and an
artifact checksum manifest. Pickles in `official_artifacts` were created locally
by the verified Qlib implementation; do not replace them with untrusted pickles.

This is a direct run of the official recipe **on the identified frozen provider**.
It does not assert identical data or results to Microsoft's published benchmark.
Comparison with MIRA also requires matching the evaluation dates, universe,
target and trading assumptions; the canonical run alone does not establish
that comparison. The full 158-factor baseline is explicitly distinct from the
older project controls that removed VWAP0.
