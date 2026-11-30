"""Render a comparison from verified Part 4 evidence, keeping selection explicit."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from financial_ts.part4 import verify_part4_evidence

LABELS = {
    "mixer_muon": "Mixer + Muon (control)",
    "mixer_adamw_matched": "Mixer + matched AdamW",
    "transformer": "Transformer",
    "mixer_moe": "Mixer + MoE",
    "looped_mixer": "Looped Mixer",
    "mixer_rank_01": "Mixer + ranking (0.1)",
    "mixer_rank_03": "Mixer + ranking (0.3)",
    "mixer_multihorizon": "Mixer + 1/5/10-day heads",
    "combined": "Combined hybrid",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Figure prefix without extension")
    parser.add_argument("--sharded", action="store_true", help="Use the preserved-shard evidence format")
    args = parser.parse_args()
    if args.sharded:
        from financial_ts.part4_shards import verify_part4_shards
        audit = verify_part4_shards(args.evidence)
    else:
        audit = verify_part4_evidence(args.evidence)
    result = json.loads((args.evidence / "result.json").read_text())
    protocol = json.loads((args.evidence / "protocol.json").read_text())
    cfg = protocol["config"]
    rows = result["validation_ranking"]
    positions = np.arange(len(rows))
    valid = [row["mean_validation_rank_ic"] for row in rows]
    test = [result["test"][row["arm"]]["rank_ic"] for row in rows]
    fig, ax = plt.subplots(figsize=(12, 7.2), facecolor="#f8fafc")
    ax.set_facecolor("#f8fafc")
    ax.barh(positions - 0.18, valid, height=0.31, color="#64748b", label="Validation (selection)")
    ax.barh(positions + 0.18, test, height=0.31, color="#0d9488", label="Historical test (evaluation)")
    ax.set_yticks(positions, [LABELS[row["arm"]] + ("  ★" if row["arm"] == result["selected"] else "")
                             for row in rows], fontsize=10)
    ax.invert_yaxis()
    ax.axvline(0, color="#94a3b8", linewidth=0.8)
    ax.grid(axis="x", color="#cbd5e1", alpha=0.6, linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    span = max(max(valid + test) - min(valid + test), 0.03)
    for series, offset in ((valid, -0.18), (test, 0.18)):
        for y, value in enumerate(series):
            ax.text(value + (span * .016 if value >= 0 else -span * .016), y + offset,
                    f"{value:.4f}", ha="left" if value >= 0 else "right", va="center",
                    fontsize=9, color="#334155")
    ax.set_xlim(min(0, min(valid + test)) - span * .15,
                max(0, max(valid + test)) + span * .16)
    ax.set_xlabel("Mean daily 1-day Spearman Rank IC", fontsize=11, color="#334155")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    small = cfg["epochs"] <= 2 and len(cfg["seeds"]) == 1
    title = "Part 4 · Real-data execution check" if small else "Part 4 · Matched neural comparison"
    fig.suptitle(title, x=0.025, y=.98, ha="left", fontsize=19, weight="bold", color="#0f172a")
    subtitle = (f"9 fixed variants · {cfg['validation_folds']} fold(s) · {len(cfg['seeds'])} seed(s) · "
                f"{cfg['epochs']} epochs · frozen 26 Nov 2026 provider")
    fig.text(.025, .926, subtitle, ha="left", fontsize=10.5, color="#475569")
    note = ("★ Selected using validation only. Test: " + " to ".join(result["test_period"]) + ". "
            "All variants retrained on the same dates.")
    fig.text(.025, .047, note, fontsize=9, color="#475569")
    fig.text(.025, .02,
             "Execution check only; not evidence to promote a model." if small else
             "Exploratory historical evidence; forecast correlation does not establish portfolio profitability.",
             fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, .075, 1, .91))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("svg", "png"):
        fig.savefig(args.output.with_suffix("." + extension), dpi=170, facecolor=fig.get_facecolor())
    metadata = {
        "audit": audit, "result_sha256": hashlib.sha256((args.evidence / "result.json").read_bytes()).hexdigest(),
        "selected": result["selected"], "order": [row["arm"] for row in rows],
        "validation_rank_ic": valid, "test_rank_ic": test,
        "interpretation": "Validation order is preserved; test is not used to select or sort models.",
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"status": "rendered", "selected": result["selected"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
