#!/usr/bin/env python3
"""Verify the public reservoir archive and prepare auditable origin arrays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from financial_ts.hydrology_protocol import (
    PROTOCOL_VERSION,
    RESERVOIRS,
    prepare_reservoir,
    save_prepared,
    verify_archive,
    window_disjoint_sensitivity,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reservoirs", nargs="+", choices=list(RESERVOIRS), default=list(RESERVOIRS))
    parser.add_argument("--gmm-seed", type=int, default=2025)
    parser.add_argument("--profile", choices=["paper_reconstructed", "released_config_reconstructed"],
                        default="paper_reconstructed")
    parser.add_argument("--window-disjoint-sensitivity", action="store_true")
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Output directory must be empty so separate protocols cannot be mixed")
    source = verify_archive(args.archive)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"protocol_version": PROTOCOL_VERSION, "source": source,
                "profile": args.profile, "gmm_seed": args.gmm_seed, "reservoirs": {}}
    for name in args.reservoirs:
        prepared = prepare_reservoir(args.archive, name, gmm_seed=args.gmm_seed,
                                     profile=args.profile)
        artifact = save_prepared(prepared, args.output_dir / f"{name}.npz")
        manifest["reservoirs"][name] = {"artifact": artifact, "metadata": prepared.metadata}
        if args.window_disjoint_sensitivity:
            sensitivity = window_disjoint_sensitivity(prepared)
            sensitivity_artifact = save_prepared(
                sensitivity, args.output_dir / f"{name}.window_disjoint.npz")
            manifest["reservoirs"][name]["window_disjoint_sensitivity"] = {
                "artifact": sensitivity_artifact, "metadata": sensitivity.metadata,
            }
        # Preserve a completed per-reservoir checkpoint if a later reservoir fails.
        (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps({"reservoir": name, "artifact": artifact["path"],
                          "counts": {split: len(prepared.origins(split))
                                     for split in ("train", "valid", "test")},
                          "sampling": prepared.metadata["sampling"]}), flush=True)


if __name__ == "__main__":
    main()
