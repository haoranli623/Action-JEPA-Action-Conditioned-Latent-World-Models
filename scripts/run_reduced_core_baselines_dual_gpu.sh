#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/check_gpu_host.sh
test -s reports/baseline_execution/selected_learning_rates.json || { echo "Run development trials first" >&2; exit 1; }
PYTHONPATH=src python scripts/prepare_baseline_execution.py --stage reduced_core --selected-learning-rates reports/baseline_execution/selected_learning_rates.json
PYTHONPATH=src python scripts/run_external_jobs.py --manifest reports/baseline_execution/reduced_core_manifest.json --resume
