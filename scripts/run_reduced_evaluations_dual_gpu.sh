#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/check_gpu_host.sh
PYTHONPATH=src:scripts python scripts/run_reduced_evaluations.py \
  --manifest reports/baseline_execution/reduced_core_manifest.json --resume
