#!/usr/bin/env python3
"""Generate deterministic Action-JEPA trajectory shards from a JSON config."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from action_jepa.config import load_json_config
from action_jepa.data import dataset_config_from_dict, generate_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = dataset_config_from_dict(load_json_config(args.config))
    manifest = generate_dataset(config, args.output_dir)
    print(json.dumps({"name": manifest["name"], "splits": manifest["splits"], "manifest_sha256": manifest["manifest_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
