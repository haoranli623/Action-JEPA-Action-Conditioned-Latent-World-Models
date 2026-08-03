#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from action_jepa.config import load_json_config
from action_jepa.data import ShardedTrajectoryDataset, make_dataloader, pipeline_config_from_dict
from action_jepa.data.dataset import LoaderConfig, SequenceWindowDataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--workers", type=int, nargs="+", default=[0, 2])
    parser.add_argument("--max-batches", type=int, default=20)
    args = parser.parse_args()
    config = pipeline_config_from_dict(load_json_config(args.config))
    trajectories = ShardedTrajectoryDataset(args.dataset_root or config.dataset_root, config.split)
    dataset = SequenceWindowDataset(trajectories, config.window)
    reports = []
    for workers in args.workers:
        loader_config = LoaderConfig(**{**config.loader.__dict__, "num_workers": workers, "persistent_workers": workers > 0})
        loader = make_dataloader(dataset, loader_config)
        checksum = hashlib.sha256(); samples = batches = 0; start = time.perf_counter()
        for batch in loader:
            checksum.update(batch["states"].numpy().tobytes())
            samples += batch["states"].shape[0]; batches += 1
            if batches >= args.max_batches:
                break
        elapsed = time.perf_counter() - start
        reports.append({"num_workers": workers, "samples_per_second": samples / elapsed, "batches_per_second": batches / elapsed, "batches": batches, "checksum": checksum.hexdigest(), "main_process_shard_open_count": trajectories.shard_open_count, "memory_rss_bytes": None})
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
