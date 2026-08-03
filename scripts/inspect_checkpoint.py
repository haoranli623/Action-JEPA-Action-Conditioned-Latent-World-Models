#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch

parser = argparse.ArgumentParser(); parser.add_argument("checkpoint", type=Path); args = parser.parse_args()
payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
required = {"schema_version", "online_encoder", "target_encoder", "dynamics", "optimizer", "ema", "trainer_state", "rng", "resolved_config"}
missing = required - payload.keys()
if missing: raise ValueError(f"checkpoint missing fields: {sorted(missing)}")
trainer_state = payload["trainer_state"].copy()
if trainer_state.get("best_validation_loss") == float("inf"): trainer_state["best_validation_loss"] = None
resolved = payload["resolved_config"]
config_name = resolved.get("name") or resolved.get("experiment", {}).get("name")
print(json.dumps({"schema_version": payload["schema_version"], "trainer_state": trainer_state,
                  "ema": payload["ema"], "git_commit": payload.get("git_commit"),
                  "config_name": config_name}, indent=2, sort_keys=True))
