#!/usr/bin/env python3
"""Prepare a development-only view or run the registered reservoir mechanism screen."""

import argparse
import json
from pathlib import Path

from financial_ts.m2f_experiment import prepare_development_artifact, run_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare-development")
    prepare.add_argument("--config", type=Path, required=True)
    prepare.add_argument("--source", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--development", type=Path, required=True)
    run.add_argument("--official-source", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--cache-dir", type=Path, required=True)
    run.add_argument("--seeds", type=int, nargs="+")
    run.add_argument("--models", nargs="+")
    args = parser.parse_args()
    if args.command == "prepare-development":
        config = json.loads(args.config.read_text())
        result = prepare_development_artifact(args.source, args.output, config["source_prepared_sha256"])
    else:
        result = run_comparison(args.config, args.development, args.official_source,
                                args.output_dir, args.cache_dir, models=args.models, seeds=args.seeds)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
