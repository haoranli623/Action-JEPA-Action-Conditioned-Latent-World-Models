#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/check_gpu_host.sh
PYTHONPATH=src python scripts/prepare_baseline_execution.py --stage ablations --selected-learning-rates reports/baseline_execution/selected_learning_rates.json
PYTHONPATH=src python scripts/run_external_jobs.py --manifest reports/baseline_execution/ablations_manifest.json --resume
