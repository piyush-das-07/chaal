"""Validate explicit manual holdouts and write a new calibration sidecar."""

import argparse
from pathlib import Path

from src.calibration.promotion import materialize

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--match", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(materialize(args.pack, args.review, args.match, args.method, args.output))
