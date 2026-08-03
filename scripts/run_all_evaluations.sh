#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/check_gpu_host.sh
PYTHONPATH=src python scripts/run_completed_evaluations.py --manifests reports/baseline_execution/core_manifest.json reports/baseline_execution/ablations_manifest.json --resume
