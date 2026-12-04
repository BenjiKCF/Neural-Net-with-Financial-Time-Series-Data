#!/usr/bin/env python3
"""Verify and safely replay every registered reservoir validation checkpoint."""

import argparse
import json
from pathlib import Path

from financial_ts.m2f_verification import verify_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--official-source", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify_comparison(args.output_dir, args.official_source, args.cache_dir), indent=2))


if __name__ == "__main__":
    main()
