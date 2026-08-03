#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/check_gpu_host.sh
PYTHONPATH=src python scripts/prepare_baseline_execution.py --stage dev
queue_rc=0
PYTHONPATH=src python scripts/run_external_jobs.py --manifest reports/baseline_execution/dev_trials_manifest.json --resume || queue_rc=$?
selection_rc=0
PYTHONPATH=src python scripts/select_dev_learning_rates.py \
  --manifest reports/baseline_execution/dev_trials_manifest.json \
  --output reports/baseline_execution/selected_learning_rates.json \
  --summary reports/baseline_execution/dev_trial_summary.md || selection_rc=$?
if (( queue_rc != 0 || selection_rc != 0 )); then
  echo "Development LR stage incomplete: queue_rc=${queue_rc} selection_rc=${selection_rc}" >&2
  exit 1
fi
