"""Package or independently recompute the complete Part 4 evidence bundle."""

import argparse
import json
from pathlib import Path

from financial_ts.part4 import package_part4, verify_part4_evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        if args.study or args.output:
            parser.error("--verify is separate from --study/--output")
        result = verify_part4_evidence(args.verify)
    else:
        if not args.study or not args.output:
            parser.error("Use --study and --output, or --verify")
        result = package_part4(args.study, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
