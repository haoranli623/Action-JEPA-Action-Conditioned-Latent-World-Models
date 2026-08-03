#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from action_jepa.data import ShardedTrajectoryDataset, fit_normalization


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--fit-normalization", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.dataset_root / "manifest.json").read_text())
    counts = {}
    for split in manifest["splits"]:
        dataset = ShardedTrajectoryDataset(args.dataset_root, split)
        for record in dataset:
            record.validate()
        counts[split] = len(dataset)
    if args.fit_normalization:
        fit_normalization(ShardedTrajectoryDataset(args.dataset_root, "train_in_distribution")).save(args.fit_normalization)
    print(json.dumps({"valid": True, "trajectory_counts": counts}, sort_keys=True))


if __name__ == "__main__":
    main()
