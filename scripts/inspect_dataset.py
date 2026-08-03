#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from action_jepa.config import load_json_config
from action_jepa.data import ShardedTrajectoryDataset, pipeline_config_from_dict, summarize_dataset, write_summary
from action_jepa.data.dataset import SequenceWindowDataset
from action_jepa.visualization import save_comparison


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = pipeline_config_from_dict(load_json_config(args.config))
    dataset = ShardedTrajectoryDataset(args.dataset_root or config.dataset_root, config.split)
    summary = summarize_dataset(dataset, [config.window])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_summary(summary, args.output_dir / "summary.json", args.output_dir / "summary.md")
    windows = SequenceWindowDataset(dataset, config.window)
    visualized = bool(len(windows)) and save_comparison(windows, args.output_dir / "augmentation.png")
    print(f"wrote diagnostics to {args.output_dir}; visualization={'written' if visualized else 'unavailable'}")


if __name__ == "__main__":
    main()
