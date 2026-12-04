#!/usr/bin/env python3
"""Prepare the source-backed Alpha158+63 paper-period cache without model fitting."""

from __future__ import annotations

import argparse
from pathlib import Path

from financial_ts.paper_financial_data import prepare_paper_financial_data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", type=Path, default=Path(".data/cn"))
    parser.add_argument("--output", type=Path, default=Path("runs/paper-financial-cache"))
    parser.add_argument(
        "--field-audit", type=Path,
        default=Path("runs/paper-protocol-input-audit/field-audit.json"),
    )
    parser.add_argument("--kernels", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    prepare_paper_financial_data(
        args.provider, args.output, field_audit=args.field_audit, kernels=args.kernels,
    )


if __name__ == "__main__":
    main()
